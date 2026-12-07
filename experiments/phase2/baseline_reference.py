"""Phase 1: single-GPU LLM workload characterization. Python 3.11, HF 4.57.1."""
import argparse
import csv
import gc
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import psutil
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
LENGTHS = (512, 2048, 8192)
BATCHES = (1, 2, 4)
OUTPUT_TOKENS = 32
REPEATS = 5
WARMUPS = 1
SEED = 20261202
DEVICE = 'cuda:0'
MIB = 1024 ** 2

FIELDS = ['input_tokens','batch_size','trial','kind','status','error',
          'output_tokens_per_sequence','ttft_ms','decode_ms','tpot_ms',
          'total_ms','decode_tokens_per_s','end_to_end_output_tokens_per_s',
          'base_allocated_bytes','base_reserved_bytes','gpu_free_before_bytes',
          'prefill_peak_allocated_bytes','prefill_peak_reserved_bytes',
          'prefill_end_allocated_bytes','decode_peak_allocated_bytes',
          'decode_peak_reserved_bytes','peak_allocated_bytes','peak_reserved_bytes',
          'end_allocated_bytes','cache_prefill_bytes','cache_prefill_expected_bytes',
          'cache_final_bytes','cache_final_expected_bytes','cache_prefill_length',
          'cache_final_length','rss_before_bytes','rss_after_bytes',
          'output_token_sha256','generated_token_ids']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def nvidia_snapshot(path):
    try:
        p = subprocess.run(['nvidia-smi'], capture_output=True, text=True,
                           errors='replace', timeout=15)
        path.write_text(p.stdout + '\n' + p.stderr, encoding='utf-8')
    except Exception as exc:
        path.write_text(str(exc), encoding='utf-8')


def cache_bytes(cache):
    # Logical tensor payload, not allocator reservation or physical DRAM traffic.
    return sum(t.numel() * t.element_size() for layer in cache.layers
               for t in (layer.keys, layer.values) if isinstance(t, torch.Tensor))


def clear_cuda():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def build_inputs(tokenizer, length, batch):
    # Controlled synthetic token workload; no chat template, padding or dataset claims.
    texts = [
        'Memory systems provide storage and data movement for numerical computation. '
        'A researcher measures latency, capacity and throughput under controlled conditions. ',
        'A library organizes information into documents, paragraphs and sentences. '
        'A retrieval system selects relevant passages before a model generates a response. ',
        'A processor executes instructions and reads data from a hierarchy of storage. '
        'Performance depends on workload structure, parallelism and the implementation. ',
        'A scientific experiment records its input, output, conditions and uncertainty. '
        'Repeated measurements help identify trends and compare alternative methods. ',
    ]
    rows = []
    for text in texts[:batch]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert ids
        rows.append((ids * ((length + len(ids) - 1)//len(ids)))[:length])
    return torch.tensor(rows, dtype=torch.long, device=DEVICE)


@torch.inference_mode()
def run_trial(model, inputs, nout, bytes_per_token, mode='dynamic'):
    # Inputs/masks are prepared outside the measured interval. Explicit cache positions
    # keep the same forward loop available for later offloading comparisons.
    b, s = inputs.shape
    assert nout >= 2
    cache = DynamicCache(config=model.config, offloading=(mode == 'offloaded'))
    mask = torch.ones((b, s+nout), dtype=torch.long, device=DEVICE)
    positions = torch.arange(s+nout, dtype=torch.long, device=DEVICE)
    process = psutil.Process()
    rss_before = process.memory_info().rss
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    free, _ = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = model(input_ids=inputs, attention_mask=mask[:, :s],
                cache_position=positions[:s], past_key_values=cache,
                use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del out
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    pre_peak = torch.cuda.max_memory_allocated()
    pre_reserved = torch.cuda.max_memory_reserved()
    pre_end = torch.cuda.memory_allocated()
    pre_cache = cache_bytes(cache)
    pre_len = cache.get_seq_length()
    tokens = [token]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    for i in range(nout-1):
        pos = s+i
        out = model(input_ids=token, attention_mask=mask[:, :pos+1],
                    cache_position=positions[pos:pos+1], past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del out
        tokens.append(token)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    dec_peak = torch.cuda.max_memory_allocated()
    dec_reserved = torch.cuda.max_memory_reserved()
    end_alloc = torch.cuda.memory_allocated()
    final_cache = cache_bytes(cache)
    final_len = cache.get_seq_length()
    rss_after = process.memory_info().rss
    # Copy only the tiny generated sequence, after timing. First output is generated
    # by prefill; last output has not itself been fed back into the cache.
    output = torch.cat(tokens, dim=1).cpu().tolist()
    output_json = json.dumps(output, separators=(',', ':'))
    ttft, decode = (t1-t0)*1000, (t3-t2)*1000
    total = ttft+decode
    expected_pre = b*s*bytes_per_token
    expected_final = b*(s+nout-1)*bytes_per_token
    if (pre_len, final_len) != (s, s+nout-1):
        raise RuntimeError(f'Unexpected cache lengths {pre_len}, {final_len}')
    return dict(output_tokens_per_sequence=nout, ttft_ms=ttft, decode_ms=decode,
                tpot_ms=decode/(nout-1), total_ms=total,
                decode_tokens_per_s=b*(nout-1)*1000/decode,
                end_to_end_output_tokens_per_s=b*nout*1000/total,
                base_allocated_bytes=base, base_reserved_bytes=reserved,
                gpu_free_before_bytes=free, prefill_peak_allocated_bytes=pre_peak,
                prefill_peak_reserved_bytes=pre_reserved, prefill_end_allocated_bytes=pre_end,
                decode_peak_allocated_bytes=dec_peak, decode_peak_reserved_bytes=dec_reserved,
                peak_allocated_bytes=max(pre_peak,dec_peak), peak_reserved_bytes=max(pre_reserved,dec_reserved),
                end_allocated_bytes=end_alloc, cache_prefill_bytes=pre_cache,
                cache_prefill_expected_bytes=expected_pre, cache_final_bytes=final_cache,
                cache_final_expected_bytes=expected_final, cache_prefill_length=pre_len,
                cache_final_length=final_len, rss_before_bytes=rss_before, rss_after_bytes=rss_after,
                output_token_sha256=hashlib.sha256(output_json.encode()).hexdigest(),
                generated_token_ids=output_json)


def write_summary(path, rows):
    metrics = ['ttft_ms','tpot_ms','total_ms','decode_tokens_per_s',
               'end_to_end_output_tokens_per_s','peak_allocated_bytes','peak_reserved_bytes',
               'prefill_peak_allocated_bytes','decode_peak_allocated_bytes',
               'base_allocated_bytes','cache_prefill_bytes','cache_prefill_expected_bytes',
               'cache_final_bytes','cache_final_expected_bytes','gpu_free_before_bytes']
    fields = ['input_tokens','batch_size','measured_success','measured_attempted','warmup_success','oom_count','other_error_count']
    fields += [f'{m}_{stat}' for m in metrics for stat in ('median','min','max')]
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for s in LENGTHS:
            for b in BATCHES:
                group = [r for r in rows if (r['input_tokens'],r['batch_size'])==(s,b)]
                if not group: continue
                good = [r for r in group if r['kind']=='measure' and r['status']=='ok']
                d = dict(input_tokens=s,batch_size=b,measured_success=len(good),
                         measured_attempted=sum(r['kind']=='measure' for r in group),
                         warmup_success=sum(r['kind']=='warmup' and r['status']=='ok' for r in group),
                         oom_count=sum(r['status']=='oom' for r in group),
                         other_error_count=sum(r['status']=='error' for r in group))
                if good:
                    for m in metrics:
                        values=[r[m] for r in good]
                        d.update({f'{m}_median':statistics.median(values), f'{m}_min':min(values), f'{m}_max':max(values)})
                w.writerow(d)


def main(run_dir):
    run_dir.mkdir(parents=True,exist_ok=True)
    print('Phase 1 started:', now(), flush=True)
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert torch.__version__ == '2.8.0+cu128', torch.__version__
    assert transformers.__version__ == '4.57.1', transformers.__version__
    torch.manual_seed(SEED)
    nvidia_snapshot(run_dir/'nvidia_smi_before.txt')
    print('Loading cached model (offline, no downloads)...',flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION,local_files_only=True,trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=REVISION,
               local_files_only=True,trust_remote_code=False,dtype=torch.float16,
               device_map={'':DEVICE},attn_implementation='sdpa').eval()
    cfg = model.config
    layers = cfg.num_hidden_layers
    heads = cfg.num_key_value_heads
    head_dim = getattr(cfg,'head_dim',None) or cfg.hidden_size//cfg.num_attention_heads
    bytes_per_token = 2*layers*heads*head_dim*2
    assert all(p.device.type=='cuda' and p.dtype==torch.float16 for p in model.parameters())
    assert (layers,heads,head_dim)==(36,2,128), (layers,heads,head_dim)
    assert not getattr(cfg,'use_sliding_window',False), 'Full-context assumption failed'
    assert getattr(cfg,'max_position_embeddings',0) >= max(LENGTHS)+OUTPUT_TOKENS
    parameter_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
    meta = dict(started=now(),model_id=MODEL_ID,revision_requested=REVISION,
                revision_loaded=getattr(cfg,'_commit_hash',None),python=sys.version,
                torch=torch.__version__,transformers=transformers.__version__,cuda_runtime=torch.version.cuda,
                platform=platform.platform(),gpu=torch.cuda.get_device_name(),
                gpu_capability=torch.cuda.get_device_capability(),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                ram_total_bytes=psutil.virtual_memory().total,dtype='float16',attention='sdpa (backend automatically selected)',
                cache='DynamicCache',layers=layers,kv_heads=heads,head_dim=head_dim,
                theoretical_kv_bytes_per_token_per_sequence=bytes_per_token,parameter_bytes=parameter_bytes,
                input_lengths=LENGTHS,batch_sizes=BATCHES,output_tokens_per_sequence=OUTPUT_TOKENS,
                warmups_per_condition=WARMUPS,repeats_per_condition=REPEATS,seed=SEED,
                timing='perf_counter with CUDA synchronization at phase boundaries; input prep, cache inspection and output copy excluded',
                data='synthetic repeated tokenized text; equal sequence lengths; no padding; greedy fixed length; no quality claims',
                status='running')
    write_json(run_dir/'metadata.json',meta)
    print(f'KV theoretical slope: {bytes_per_token} bytes/token/sequence; model parameters: {parameter_bytes/MIB:.1f} MiB',flush=True)
    # Check manual loop against built-in greedy generation on a short identical input.
    with torch.inference_mode():
        x = build_inputs(tokenizer,32,1)
        manual = run_trial(model,x,8,bytes_per_token)
        expected = model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                    max_new_tokens=8,eos_token_id=None,do_sample=False,use_cache=True,
                    cache_implementation='dynamic',pad_token_id=tokenizer.eos_token_id)
        # Fixed-length greedy reference; fail on discrepancy rather than silently
        # accepting a potentially incorrect forward loop.
        ref = expected[:,x.shape[1]:].cpu().tolist()
        match = json.loads(manual['generated_token_ids'])==ref
        cache_match = manual['cache_prefill_bytes']==manual['cache_prefill_expected_bytes'] and manual['cache_final_bytes']==manual['cache_final_expected_bytes']
        write_json(run_dir/'preflight.json',dict(manual=json.loads(manual['generated_token_ids']),generate=ref,exact_match=match,cache_size_match=cache_match))
        if not match or not cache_match:
            raise RuntimeError('Manual loop equivalence/cache preflight failed; inspect preflight.json')
        del x,expected,manual
    clear_cuda()
    print('Preflight PASS (greedy tokens and theoretical cache payload)',flush=True)
    rows=[]
    # Small to large for safe first pass; fixed order recorded (thermal drift a limitation).
    conditions=[(s,b) for s in LENGTHS for b in BATCHES]
    raw_path=run_dir/'raw_trials.csv'
    other_error=False
    with raw_path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); f.flush()
        for idx,(s,b) in enumerate(conditions,1):
            print(f'\n[{idx}/{len(conditions)}] length={s} batch={b}',flush=True)
            for k in range(WARMUPS+REPEATS):
                kind='warmup' if k<WARMUPS else 'measure'
                trial=k+1 if kind=='warmup' else k-WARMUPS+1
                row=dict(input_tokens=s,batch_size=b,trial=trial,kind=kind,status='ok',error='')
                x=None
                try:
                    clear_cuda()
                    x=build_inputs(tokenizer,s,b)
                    row.update(run_trial(model,x,OUTPUT_TOKENS,bytes_per_token))
                    print(f'  {kind} {trial}: TTFT={row["ttft_ms"]:.1f} ms, TPOT={row["tpot_ms"]:.1f} ms, peak={row["peak_allocated_bytes"]/MIB:.1f} MiB, KV={row["cache_prefill_bytes"]/MIB:.1f} MiB',flush=True)
                except torch.cuda.OutOfMemoryError as exc:
                    row.update(status='oom',error=str(exc)); print('  OOM:',str(exc),flush=True)
                except Exception as exc:
                    row.update(status='error',error=repr(exc)); traceback.print_exc(); other_error=True
                finally:
                    del x
                rows.append(row);writer.writerow(row);f.flush()
                write_summary(run_dir/'summary.csv',rows)
                # No repeated OOMs or repeated unexpected failures for this condition.
                if row['status']!='ok': break
            if other_error:
                print('Unexpected failure: stopping to preserve partial results.',flush=True)
                break
    nvidia_snapshot(run_dir/'nvidia_smi_after.txt')
    meta.update(finished=now(),status='error' if other_error else 'complete',conditions=conditions,
                successful_measurements=sum(r['kind']=='measure' and r['status']=='ok' for r in rows),
                attempted_measurements=sum(r['kind']=='measure' for r in rows),
                oom_count=sum(r['status']=='oom' for r in rows))
    write_json(run_dir/'metadata.json',meta)
    print('Phase 1 finished:',meta['status'], 'measured:',meta['successful_measurements'],'OOM:',meta['oom_count'],flush=True)
    return 1 if other_error or not meta['successful_measurements'] else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True);args=parser.parse_args()
    try:
        sys.exit(main(args.run_dir))
    except Exception:
        traceback.print_exc();sys.exit(1)
