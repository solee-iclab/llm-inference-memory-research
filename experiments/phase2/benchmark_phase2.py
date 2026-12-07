"""Phase 2: controlled prefill backend ablation and KV cache offloading.
Controller launches one fresh process per condition; no installs or model downloads.
"""
import argparse
import contextlib
import csv
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

NOUT = 32
REPEATS = 3
CASES = [
    dict(name='resident_s8192_b1', length=8192, batch=1, chunk=1024, backend='auto', offload=False),
    dict(name='math_s8192_b1', length=8192, batch=1, chunk=1024, backend='MATH', offload=False),
    dict(name='offloaded_s8192_b1', length=8192, batch=1, chunk=1024, backend='auto', offload=True),
    dict(name='resident_s16384_b2', length=16384, batch=2, chunk=1024, backend='auto', offload=False),
    dict(name='offloaded_s16384_b2', length=16384, batch=2, chunk=1024, backend='auto', offload=True),
    dict(name='resident_s16384_b4', length=16384, batch=4, chunk=1024, backend='auto', offload=False),
    dict(name='offloaded_s16384_b4', length=16384, batch=4, chunk=1024, backend='auto', offload=True),
]
GIB = 1024**3
MIB = 1024**2
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def dump(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def append_jsonl(p, data):
    with p.open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False) + '\n')
        f.flush()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_jsonl(p):
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding='utf-8-sig', errors='replace').splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # interrupted final line; other samples remain valid
    return rows


def worker(case, outdir):
    import psutil
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from baseline_reference import (MODEL_ID, REVISION, DEVICE, SEED,
                                    build_inputs, cache_bytes, clear_cuda, run_trial)
    events = outdir/'events.jsonl'
    raw = outdir/'trials.jsonl'
    print('Worker:', case, 'PID:', os.getpid(), flush=True)
    def mark(stage, **kw):
        append_jsonl(events, dict(epoch_s=time.time(), pid=os.getpid(), stage=stage, **kw))
    def backend_context(backend):
        return contextlib.nullcontext() if backend == 'auto' else sdpa_kernel(getattr(SDPBackend, backend))
    assert torch.cuda.is_available()
    assert torch.__version__ == '2.8.0+cu128', torch.__version__
    assert transformers.__version__ == '4.57.1', transformers.__version__
    torch.manual_seed(SEED)
    mark('load_start')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION,
                                               local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION,
             local_files_only=True, trust_remote_code=False, dtype=torch.float16,
             device_map={'': DEVICE}, attn_implementation='sdpa').eval()
    cfg = model.config
    assert getattr(cfg, '_commit_hash', None) == REVISION
    assert all(p.device.type == 'cuda' and p.dtype == torch.float16 for p in model.parameters())
    assert not getattr(cfg, 'use_sliding_window', False)
    assert getattr(cfg,'max_position_embeddings',0) >= case['length'] + NOUT
    head_dim = getattr(cfg,'head_dim',None) or cfg.hidden_size//cfg.num_attention_heads
    bytes_per_token = 2*cfg.num_hidden_layers*cfg.num_key_value_heads*head_dim*2
    assert bytes_per_token == 36864
    meta = dict(case=case, pid=os.getpid(), model_id=MODEL_ID, revision=REVISION,
                torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, python=sys.version, platform=platform.platform(),
                device=torch.cuda.get_device_name(), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                ram_total_bytes=psutil.virtual_memory().total, dtype='float16',
                layers=cfg.num_hidden_layers, attention_heads=cfg.num_attention_heads,
                kv_heads=cfg.num_key_value_heads, head_dim=head_dim,
                parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                bytes_per_token=bytes_per_token, output_tokens=NOUT,
                enabled_sdpa=dict(math=torch.backends.cuda.math_sdp_enabled(),
                                  flash=torch.backends.cuda.flash_sdp_enabled(),
                                  efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                                  cudnn=torch.backends.cuda.cudnn_sdp_enabled()),
                timings='perf_counter; CUDA synchronized phase boundaries; no profiler for measured trials; backend override prefill only',
                cache_strategy='offloaded_dynamic' if case['offload'] else 'resident_dynamic')
    dump(outdir/'metadata.json', meta)
    mark('load_end')

    def cache_locations(cache):
        result = {'cpu': 0, 'cuda': 0, 'other': 0}
        for layer in cache.layers:
            for t in (layer.keys, layer.values):
                if isinstance(t, torch.Tensor):
                    device = t.device.type if t.device.type in ('cpu', 'cuda') else 'other'
                    result[device] += t.numel() * t.element_size()
        return result

    @torch.inference_mode()
    def trial(x, nout, chunk, backend, tag, profile_prefill=False):
        b,s = x.shape
        chunk = chunk or s
        cache = DynamicCache(config=cfg, offloading=case['offload'])
        mask = torch.ones((b,s+nout), dtype=torch.long, device=DEVICE)
        positions = torch.arange(s+nout,dtype=torch.long,device=DEVICE)
        rss0=psutil.Process().memory_info().rss
        torch.cuda.synchronize()
        base=torch.cuda.memory_allocated(); reserved=torch.cuda.memory_reserved()
        free,_=torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        profiler_keys=[]
        def prefill():
            nonlocal cache
            for a in range(0,s,chunk):
                end=min(a+chunk,s)
                o=model(input_ids=x[:,a:end], attention_mask=mask[:,:end],
                        cache_position=positions[a:end], past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
                cache=o.past_key_values
                if end==s:
                    token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True)
                del o
            torch.cuda.synchronize()
            return token
        with backend_context(backend):
            mark('prefill_start', trial=tag, profiled=profile_prefill)
            t0=time.perf_counter()
            if profile_prefill:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    token=prefill()
                profiler_keys=[dict(op=k.key,count=k.count) for k in prof.key_averages()
                               if 'scaled_dot_product' in k.key.lower() or 'flash_attention' in k.key.lower()]
                del prof
            else:
                token=prefill()
        t1=time.perf_counter()
        mark('prefill_end', trial=tag)
        pre_peak=torch.cuda.max_memory_allocated(); pre_reserved=torch.cuda.max_memory_reserved()
        pre_end=torch.cuda.memory_allocated(); pre_cache=cache_bytes(cache)
        pre_location=cache_locations(cache)
        pre_rss=psutil.Process().memory_info().rss
        pre_len=int(cache.get_seq_length())
        tokens=[token]
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        mark('decode_start', trial=tag)
        t2=time.perf_counter()
        for i in range(nout-1):
            pos=s+i
            o=model(input_ids=token,attention_mask=mask[:,:pos+1],
                    cache_position=positions[pos:pos+1],past_key_values=cache,
                    use_cache=True,logits_to_keep=1)
            cache=o.past_key_values
            token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True)
            del o
            tokens.append(token)
        torch.cuda.synchronize()
        t3=time.perf_counter()
        mark('decode_end', trial=tag)
        dec_peak=torch.cuda.max_memory_allocated(); dec_reserved=torch.cuda.max_memory_reserved()
        final_cache=cache_bytes(cache); final_len=int(cache.get_seq_length())
        final_location=cache_locations(cache)
        assert sum(pre_location.values()) == pre_cache
        assert sum(final_location.values()) == final_cache
        end_alloc=torch.cuda.memory_allocated()
        expected_pre=b*s*bytes_per_token; expected_final=b*(s+nout-1)*bytes_per_token
        assert (pre_len,final_len)==(s,s+nout-1), (pre_len,final_len)
        assert (pre_cache,final_cache)==(expected_pre,expected_final), (pre_cache,final_cache)
        output=torch.cat(tokens,dim=1).cpu().tolist()
        ttft=(t1-t0)*1000; decode=(t3-t2)*1000
        return dict(ttft_ms=ttft,decode_ms=decode,tpot_ms=decode/(nout-1),total_ms=ttft+decode,
                    decode_tokens_per_s=b*(nout-1)*1000/decode,
                    e2e_output_tokens_per_s=b*nout*1000/(ttft+decode),
                    base_allocated_bytes=base,base_reserved_bytes=reserved,gpu_free_before_bytes=free,
                    prefill_peak_allocated_bytes=pre_peak,prefill_peak_reserved_bytes=pre_reserved,
                    prefill_end_allocated_bytes=pre_end,decode_peak_allocated_bytes=dec_peak,
                    decode_peak_reserved_bytes=dec_reserved,peak_allocated_bytes=max(pre_peak,dec_peak),
                    peak_reserved_bytes=max(pre_reserved,dec_reserved),end_allocated_bytes=end_alloc,
                    cache_prefill_bytes=pre_cache,cache_final_bytes=final_cache,
                    expected_cache_prefill_bytes=expected_pre,expected_cache_final_bytes=expected_final,
                    cache_prefill_length=pre_len,cache_final_length=final_len,
                    cache_prefill_cuda_bytes=pre_location['cuda'],cache_prefill_cpu_bytes=pre_location['cpu'],
                    cache_final_cuda_bytes=final_location['cuda'],cache_final_cpu_bytes=final_location['cpu'],
                    process_rss_prefill_end_bytes=pre_rss,
                    process_rss_before_bytes=rss0,process_rss_after_bytes=psutil.Process().memory_info().rss,
                    generated_token_ids=output,output_token_sha256=hashlib.sha256(json.dumps(output,separators=(',',':')).encode()).hexdigest(),
                    prefill_sdpa_profiler_ops=profiler_keys)

    backend=case['backend']
    # Verify the manual loop and chunk positions with identical short synthetic input.
    x=build_inputs(tokenizer,256,1)
    clear_cuda()
    ref=run_trial(model,x,8,bytes_per_token)
    clear_cuda()
    short=trial(x,8,64,'auto','preflight_chunk')
    full=trial(x,8,0,'auto','preflight_full')
    reference=json.loads(ref['generated_token_ids'])
    preflight=dict(full_matches_original=full['generated_token_ids']==reference,
                   chunk_matches_original=short['generated_token_ids']==reference,
                   original=reference,full=full['generated_token_ids'],chunk=short['generated_token_ids'])
    dump(outdir/'preflight.json',preflight)
    del x,ref,short,full
    if not preflight['full_matches_original']:
        print('WARNING: full preflight greedy output differs from original; preserve evidence.', flush=True)
    if not preflight['chunk_matches_original']:
        print('WARNING: chunked greedy short-input tokens differ; inspect numerical equivalence before claiming quality.',flush=True)
    meta['selected_backend']=backend;dump(outdir/'metadata.json',meta)
    print('Backend:',backend,flush=True)
    x=build_inputs(tokenizer,case['length'],case['batch'])
    for i in range(REPEATS+1):
        kind='warmup' if i==0 else 'measure'; tag=f'{kind}_{i}'
        row=dict(case=case['name'],length=case['length'],batch=case['batch'],chunk=case['chunk'],backend=backend,
                 kind=kind,trial=i,status='ok',profiled=(i==0),offload=case['offload'])
        try:
            clear_cuda()
            try:
                row.update(trial(x,NOUT,case['chunk'],backend,tag,profile_prefill=(i==0)))
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:
                # Profiler may be unavailable on Windows; retry warmup without it only.
                if i!=0: raise
                print('Profiled warmup failed; retrying unprofiled:',repr(e),flush=True)
                append_jsonl(outdir/'profiler_errors.jsonl',dict(error=repr(e)))
                # Leave exception context before cleanup to release traceback-held tensors.
                row['profiled']=False
            if 'ttft_ms' not in row:
                clear_cuda();row.update(trial(x,NOUT,case['chunk'],backend,tag+'_retry'))
            print(f'{kind} {i}: TTFT={row["ttft_ms"]:.1f} ms TPOT={row["tpot_ms"]:.1f} ms peak={row["peak_allocated_bytes"]/GIB:.3f} GiB',flush=True)
            if i==0: print('SDPA profiler:',row['prefill_sdpa_profiler_ops'],flush=True)
        except torch.cuda.OutOfMemoryError as e:
            row.update(status='oom',error=str(e));print('OOM:',str(e),flush=True)
        except Exception as e:
            row.update(status='error',error=repr(e));traceback.print_exc()
        finally:
            append_jsonl(raw,row)
            mark('trial_end',trial=tag,status=row['status'])
        if row['status']!='ok':break
    mark('worker_end')
    return 0


def monitor_sample(proc, case, path):
    import psutil
    data=dict(epoch_s=time.time(),pid=proc.pid,case=case)
    try:
        p=psutil.Process(proc.pid); m=p.memory_info();v=psutil.virtual_memory()
        data.update(process_rss_bytes=m.rss, system_ram_used_bytes=v.used,
                    system_ram_available_bytes=v.available, system_ram_percent=v.percent)
    except (psutil.Error,OSError) as e:
        data['psutil_error']=str(e)
    try:
        smi=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,temperature.gpu','--format=csv,noheader,nounits'],
               capture_output=True,text=True,errors='replace',timeout=4,creationflags=FLAGS)
        data['nvidia_smi']=smi.stdout.strip();data['nvidia_smi_rc']=smi.returncode
        if smi.stderr.strip():data['nvidia_smi_stderr']=smi.stderr.strip()
        for line in smi.stdout.splitlines():
            vals=[x.strip() for x in line.split(',')]
            if len(vals)==8 and 'RTX 3060' in vals[1]:
                for name,value in zip(['gpu_index','gpu_name','gpu_memory_used_mib','gpu_memory_free_mib','gpu_util_pct','gpu_memory_util_pct','gpu_power_w','gpu_temp_c'],vals):
                    try:data[name]=float(value)
                    except ValueError:data[name]=value
                break
    except Exception as e:
        data['nvidia_smi_error']=repr(e)
    data['completed_epoch_s']=time.time()
    append_jsonl(path,data)


def summarize(outdir):
    rows=[];summaries=[]
    metrics=['ttft_ms','tpot_ms','total_ms','decode_tokens_per_s','e2e_output_tokens_per_s','peak_allocated_bytes','peak_reserved_bytes','prefill_peak_allocated_bytes','decode_peak_allocated_bytes','cache_prefill_bytes','cache_final_bytes','cache_prefill_cuda_bytes','cache_prefill_cpu_bytes','cache_final_cuda_bytes','cache_final_cpu_bytes','process_rss_prefill_end_bytes','process_rss_before_bytes','process_rss_after_bytes']
    for c in CASES:
        d=outdir/c['name']; rs=read_jsonl(d/'trials.jsonl');rows.extend(rs)
        good=[r for r in rs if r.get('kind')=='measure' and r.get('status')=='ok']
        warm=next((r for r in rs if r.get('kind')=='warmup' and r.get('status')=='ok'),{})
        summary=dict(**c, selected_backend=next((r.get('backend') for r in rs if r.get('backend')),None),
                     measured_success=len(good), statuses=';'.join(f'{r.get("kind")}:{r.get("status")}' for r in rs),
                     sdpa_prefill_ops=json.dumps(warm.get('prefill_sdpa_profiler_ops',[])))
        for metric in metrics:
            if good:
                vals=[r[metric] for r in good];summary[metric+'_median']=statistics.median(vals)
                summary[metric+'_min']=min(vals);summary[metric+'_max']=max(vals)
        sm=read_jsonl(d/'samples.jsonl'); wm=read_jsonl(d/'windows_gpu_memory.jsonl')
        summary['gpu_samples']=len(sm);summary['wddm_samples']=sum(bool(x.get('instances')) for x in wm)
        # Samples are per condition, including load and warmup. Stage intervals preserved separately.
        for field in ['gpu_memory_used_mib','gpu_util_pct','system_ram_used_bytes','process_rss_bytes']:
            vals=[x[field] for x in sm if isinstance(x.get(field),(int,float))]
            if vals:summary[field+'_sample_max']=max(vals)
        # Match sample start/end to unprofiled measured prefill intervals; no sample is imputed.
        ev=read_jsonl(d/'events.jsonl')
        begins={e['trial']:e['epoch_s'] for e in ev if e.get('stage')=='prefill_start' and e.get('trial','').startswith('measure_')}
        ends={e['trial']:e['epoch_s'] for e in ev if e.get('stage')=='prefill_end' and e.get('trial','').startswith('measure_')}
        intervals=[(a,ends[t]) for t,a in begins.items() if t in ends]
        for samples,fields,prefix in [(sm,['gpu_memory_used_mib','gpu_util_pct','system_ram_used_bytes','process_rss_bytes'],'device_'),(wm,['dedicated_bytes','shared_bytes'],'wddm_process_all_adapters_')]:
            matched=[x for x in samples if any(a<=x.get('epoch_s',-1)<=x.get('completed_epoch_s',x.get('epoch_s',-1))<=z for a,z in intervals)]
            summary[prefix+'measured_prefill_samples']=len(matched)
            for field in fields:
                vals=[x[field] for x in matched if isinstance(x.get(field),(int,float))]
                if vals:summary[prefix+field+'_measured_prefill_sample_max']=max(vals)
        for field in ['dedicated_bytes','shared_bytes']:
            vals=[x[field] for x in wm if isinstance(x.get(field),(int,float))]
            if vals:summary['wddm_process_all_adapters_'+field+'_sample_max']=max(vals)
        summaries.append(summary)
    for summary in summaries:
        if not summary['measured_success']:
            continue
        base=[r for r in rows if r.get('case')==f"resident_s{summary['length']}_b{summary['batch']}" and r.get('kind')=='measure' and r.get('status')=='ok']
        group=[r for r in rows if r.get('case')==summary['name'] and r.get('kind')=='measure' and r.get('status')=='ok']
        if not base:
            continue
        summary['reference_case']=base[0]['case']
        for metric in ['ttft_ms','tpot_ms','total_ms','peak_allocated_bytes','prefill_peak_allocated_bytes','decode_peak_allocated_bytes','cache_prefill_cuda_bytes','cache_final_cuda_bytes']:
            v=statistics.median(r[metric] for r in base)
            if v:
                summary[metric+'_reduction_pct_vs_resident']=100*(1-summary[metric+'_median']/v)
        reference=base[0]['generated_token_ids']
        summary['exact_greedy_matches_to_resident_first_measure']=sum(r['generated_token_ids']==reference for r in group)
        summary['compared_greedy_trials']=len(group)
        summary['reference_repeated_output_matches']=sum(r['generated_token_ids']==reference for r in base)
        summary['reference_measured_trials']=len(base)
    write_csv(outdir/'raw_trials.csv',rows);write_csv(outdir/'summary.csv',summaries)
    return summaries


def controller(outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    dump(outdir/'protocol.json',dict(cases=CASES,repeats=REPEATS,warmup=1,output_tokens=NOUT,
        sampling='nvidia-smi device snapshot + psutil ~1s; Windows process GPU counters ~1s best effort; timestamps epoch seconds',
        note='per-condition fresh model process; first warmup profiler only; prefill-only math ablation; output equivalence not general quality; logical cache tensor device does not prove physical residency'))
    statuses=[]
    for i,case in enumerate(CASES,1):
        d=outdir/case['name'];d.mkdir(exist_ok=True)
        print(f'\n[{i}/{len(CASES)}] {case["name"]}',flush=True)
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',json.dumps(case),'--run-dir',str(d)])
        monitor=None
        monitor_status={'started':False}
        try:
            with (d/'windows_monitor.log').open('w',encoding='utf-8') as monlog:
                try:
                    monitor=subprocess.Popen(['powershell.exe','-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',str(Path(__file__).with_name('monitor_wddm.ps1')),
                        '-TargetProcess',str(p.pid),'-OutputFile',str(d/'windows_gpu_memory.jsonl')],stdout=monlog,stderr=subprocess.STDOUT,creationflags=FLAGS)
                    monitor_status.update(started=True, monitor_pid=monitor.pid)
                except OSError as e:
                    monitor_status['error']=repr(e)
                    monlog.write(repr(e));monlog.flush()
                start=time.monotonic()
                try:
                    while p.poll() is None:
                        tick=time.monotonic()
                        monitor_sample(p,case['name'],d/'samples.jsonl')
                        if time.monotonic()-start>900:
                            print('Condition timeout; terminating benchmark child only.',flush=True);p.terminate();break
                        time.sleep(max(0,1-(time.monotonic()-tick)))
                finally:
                    if p.poll() is None:
                        p.terminate()
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    if monitor is not None:
                        try:monitor.wait(timeout=4)
                        except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=5)
        finally:
            if monitor is not None:
                monitor_status['return_code']=monitor.returncode
            monitor_status['counter_file_exists']=(d/'windows_gpu_memory.jsonl').exists()
            dump(d/'wddm_monitor_status.json',monitor_status)
            statuses.append(dict(case=case['name'],child_return_code=p.returncode))
            dump(outdir/'worker_status.json',statuses)
            summarize(outdir)
        print('Child return code:',p.returncode,flush=True)
        # Allow process teardown and memory residency release.
        time.sleep(2)
    s=summarize(outdir)
    print('Phase 2 finished. Measured successes:',sum(x['measured_success'] for x in s),flush=True)
    return 0 if any(x['measured_success'] for x in s) else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--worker')
    args=parser.parse_args();args.run_dir.mkdir(parents=True,exist_ok=True)
    try:sys.exit(worker(json.loads(args.worker),args.run_dir) if args.worker else controller(args.run_dir))
    except KeyboardInterrupt:sys.exit(130)
    except Exception:traceback.print_exc();sys.exit(1)
