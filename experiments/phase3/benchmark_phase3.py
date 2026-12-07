"""Phase 3: exact shared-prefix reuse, sequential synthetic requests; offline."""
import argparse
import copy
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
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DEVICE = "cuda:0"
PREFIX_LENGTHS = (2048, 8192)
SUFFIX_LENGTH = 128
CHUNK = 1024
NOUT = 32
REQUESTS = 4
REPEATS = 3
MIB = 1024**2
GIB = 1024**3
BYTES_PER_TOKEN = 36864
PREFIX_TEXT = ("Memory systems provide storage and data movement for numerical computation. "
               "A researcher measures latency, capacity and throughput under controlled conditions. ")
SUFFIX_TEXTS = [
    "Summarize the document and identify the main research objectives. ",
    "Identify the performance measurements and explain their significance. ",
    "Find the limitations and suggest a follow-up controlled experiment. ",
    "Explain the relationship between memory capacity and processing speed. ",
]

def dump(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def append(p, data):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")

def write_csv(p, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

def fixed_ids(tokenizer, text, n):
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids
    return (ids * ((n + len(ids)-1)//len(ids)))[:n]

def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for l in cache.layers
               for t in (l.keys, l.values) if isinstance(t, torch.Tensor))

def clean():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

def snapshot(p):
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace", timeout=15)
        p.write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    except Exception as e:
        p.write_text(repr(e), encoding="utf-8")

def median(vals):
    return statistics.median(vals)

def main(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    snapshot(outdir/"nvidia_smi_before.txt")
    assert torch.cuda.is_available()
    assert torch.__version__ == "2.8.0+cu128", torch.__version__
    assert transformers.__version__ == "4.57.1", transformers.__version__
    torch.manual_seed(20261203)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        trust_remote_code=False, dtype=torch.float16, device_map={"":DEVICE}, attn_implementation="sdpa").eval()
    cfg = model.config
    assert getattr(cfg, "_commit_hash", None) == REVISION
    assert all(p.device.type == "cuda" and p.dtype == torch.float16 for p in model.parameters())
    assert not getattr(cfg, "use_sliding_window", False)
    assert cfg.max_position_embeddings >= max(PREFIX_LENGTHS)+SUFFIX_LENGTH+NOUT
    hdim = getattr(cfg, "head_dim", None) or cfg.hidden_size//cfg.num_attention_heads
    assert 2*cfg.num_hidden_layers*cfg.num_key_value_heads*hdim*2 == BYTES_PER_TOKEN
    dump(outdir/"metadata.json", dict(model=MODEL, revision=REVISION, torch=torch.__version__,
        transformers=transformers.__version__, python=sys.version, platform=platform.platform(),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        dtype="float16", attention="sdpa auto", chunk=CHUNK, prefix_lengths=PREFIX_LENGTHS,
        suffix_length=SUFFIX_LENGTH, requests=REQUESTS, repeats=REPEATS, output_tokens=NOUT,
        bytes_per_token=BYTES_PER_TOKEN, parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
        workload="sequential requests, exact token-identical common prefix; deterministic synthetic inputs; batch=1",
        timing="CUDA synchronize at phase boundaries; excludes model loading and input construction; warm reuse TTFT includes deep copy; group totals include cache build",
        order="one warmup per mode per length, 3 measured paired groups; alternate baseline/reuse order",
        quality="greedy exact token match on identical input only, not general accuracy"))
    raw_requests, raw_groups = [], []

    def forward_part(x, start, end, cache, mask, positions):
        # x stores the entire input; positions and masks are absolute.
        o = model(input_ids=x[:,start:end], attention_mask=mask[:,:end],
                  cache_position=positions[start:end], past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
        cache = o.past_key_values
        return cache, o

    def run_prefix(x, plen, cache, mask, positions):
        for a in range(0, plen, CHUNK):
            cache, o = forward_part(x, a, min(a+CHUNK, plen), cache, mask, positions)
            del o
        return cache

    @torch.inference_mode()
    def run_group(plen, prompts, mode, kind, trial):
        clean()
        s=plen+SUFFIX_LENGTH
        mask=torch.ones((1,s+NOUT), dtype=torch.long, device=DEVICE)
        positions=torch.arange(s+NOUT, dtype=torch.long, device=DEVICE)
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        template=None
        build_ms=0.0
        build_peak=base
        build_reserved=torch.cuda.memory_reserved()
        persistent_bytes=0
        template_ptrs=[]
        if mode=="reuse":
            torch.cuda.synchronize()
            t0=time.perf_counter()
            template=DynamicCache(config=cfg)
            template=run_prefix(prompts[0],plen,template,mask,positions)
            torch.cuda.synchronize()
            build_ms=(time.perf_counter()-t0)*1000
            build_peak=torch.cuda.max_memory_allocated()
            build_reserved=torch.cuda.max_memory_reserved()
            persistent_bytes=cache_bytes(template)
            assert int(template.get_seq_length())==plen and persistent_bytes==plen*BYTES_PER_TOKEN
            template_ptrs=[(l.keys.data_ptr(),l.values.data_ptr()) for l in template.layers]
        rows=[]
        for j,x in enumerate(prompts):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated_before=torch.cuda.memory_allocated()
            t0=time.perf_counter()
            if mode=="reuse":
                cache=copy.deepcopy(template)
                torch.cuda.synchronize()
                copy_ms=(time.perf_counter()-t0)*1000
                # Confirm independent storage; the original template must not grow with requests.
                assert int(cache.get_seq_length())==plen and cache_bytes(cache)==persistent_bytes
                assert all(l.keys.data_ptr()!=kp and l.values.data_ptr()!=vp
                           for l,(kp,vp) in zip(cache.layers,template_ptrs))
            else:
                cache=DynamicCache(config=cfg)
                copy_ms=0.0
                cache=run_prefix(x,plen,cache,mask,positions)
            cache,o=forward_part(x,plen,s,cache,mask,positions)
            token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True)
            del o
            torch.cuda.synchronize()
            ttft_ms=(time.perf_counter()-t0)*1000
            pre_peak=torch.cuda.max_memory_allocated()
            pre_reserved=torch.cuda.max_memory_reserved()
            assert int(cache.get_seq_length())==s and cache_bytes(cache)==s*BYTES_PER_TOKEN
            tokens=[token]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t2=time.perf_counter()
            for i in range(NOUT-1):
                pos=s+i
                o=model(input_ids=token, attention_mask=mask[:,:pos+1],
                        cache_position=positions[pos:pos+1], past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
                cache=o.past_key_values
                token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True)
                del o
                tokens.append(token)
            torch.cuda.synchronize()
            decode_ms=(time.perf_counter()-t2)*1000
            dec_peak=torch.cuda.max_memory_allocated()
            dec_reserved=torch.cuda.max_memory_reserved()
            assert int(cache.get_seq_length())==s+NOUT-1
            assert cache_bytes(cache)==(s+NOUT-1)*BYTES_PER_TOKEN
            ids=torch.cat(tokens,dim=1).cpu().tolist()[0]
            if template is not None:
                assert int(template.get_seq_length())==plen and cache_bytes(template)==persistent_bytes
                assert [(l.keys.data_ptr(),l.values.data_ptr()) for l in template.layers]==template_ptrs
            row=dict(prefix_tokens=plen, suffix_tokens=SUFFIX_LENGTH, mode=mode, kind=kind,
                trial=trial, request=j+1, status="ok", prefix_build_ms=build_ms,
                cached_prefix_bytes=persistent_bytes, request_copy_ms=copy_ms,
                ttft_ms=ttft_ms, decode_ms=decode_ms, tpot_ms=decode_ms/(NOUT-1),
                total_ms=ttft_ms+decode_ms, allocated_before_bytes=allocated_before,
                prefill_peak_allocated_bytes=pre_peak, decode_peak_allocated_bytes=dec_peak,
                peak_allocated_bytes=max(pre_peak,dec_peak), peak_reserved_bytes=max(pre_reserved,dec_reserved),
                request_input_sha256=hash_ids(x.cpu().tolist()[0]), generated_token_sha256=hash_ids(ids),
                generated_token_ids=json.dumps(ids), output_tokens=NOUT,
                reused_prefix_tokens=plen if mode=="reuse" else 0,
                processed_input_tokens=SUFFIX_LENGTH if mode=="reuse" else s)
            append(outdir/"requests.jsonl",row)
            raw_requests.append(row)
            rows.append(row)
            print(f"{kind} {trial} | P={plen} {mode} req {j+1}/{len(prompts)} | TTFT={ttft_ms:.2f} ms TPOT={row['tpot_ms']:.2f} ms peak={row['peak_allocated_bytes']/GIB:.3f} GiB",flush=True)
            del cache, token, tokens
        n=len(rows)
        group=dict(prefix_tokens=plen, suffix_tokens=SUFFIX_LENGTH, mode=mode, kind=kind, trial=trial,
            status="ok", request_count=n, prefix_build_ms=build_ms, prefix_cache_bytes=persistent_bytes,
            prefix_build_peak_allocated_bytes=build_peak, peak_allocated_bytes=max(build_peak,max(r["peak_allocated_bytes"] for r in rows)),
            peak_reserved_bytes=max(build_reserved,max(r["peak_reserved_bytes"] for r in rows)),
            request_ttft_median_ms=median([r["ttft_ms"] for r in rows]),
            request_tpot_median_ms=median([r["tpot_ms"] for r in rows]),
            copy_median_ms=median([r["request_copy_ms"] for r in rows]),
            cold_first_ttft_ms=build_ms+rows[0]["ttft_ms"],
            sum_ttft_including_build_ms=build_ms+sum(r["ttft_ms"] for r in rows),
            total_including_build_ms=build_ms+sum(r["total_ms"] for r in rows),
            total_warm_requests_ms=sum(r["total_ms"] for r in rows),
            processed_input_tokens_including_build=(plen if mode=="reuse" else 0)+sum(r["processed_input_tokens"] for r in rows),
            logical_input_tokens=n*s)
        group["output_throughput_including_build_tokens_s"]=n*NOUT*1000/group["total_including_build_ms"]
        for nreq in range(1,n+1):
            group[f"cumulative_{nreq}_request_ttft_ms"]=build_ms+sum(r["ttft_ms"] for r in rows[:nreq])
            group[f"cumulative_{nreq}_request_total_ms"]=build_ms+sum(r["total_ms"] for r in rows[:nreq])
        del template
        return group

    def execute(plen, prompts, mode, kind, trial):
        try:
            g=run_group(plen,prompts,mode,kind,trial)
        except Exception as e:
            traceback.print_exc()
            g=dict(prefix_tokens=plen,mode=mode,kind=kind,trial=trial,status="oom" if isinstance(e,torch.cuda.OutOfMemoryError) else "error",error=repr(e))
        append(outdir/"groups.jsonl",g)
        raw_groups.append(g)
        # Save progress after each group, even if a later condition fails.
        write_csv(outdir/"raw_requests.csv",raw_requests)
        write_csv(outdir/"raw_groups.csv",raw_groups)
        clean()

    manifest=[]
    for plen in PREFIX_LENGTHS:
        pids=fixed_ids(tokenizer,PREFIX_TEXT,plen)
        suffixes=[fixed_ids(tokenizer,t,SUFFIX_LENGTH) for t in SUFFIX_TEXTS]
        assert len({tuple(t) for t in suffixes})==REQUESTS
        prompts=[torch.tensor([pids+suffix],dtype=torch.long,device=DEVICE) for suffix in suffixes]
        manifest.append(dict(prefix_tokens=plen,prefix_sha256=hash_ids(pids),
            prefix_token_ids=pids,suffix_token_ids=suffixes))
        dump(outdir/"input_manifest.json",manifest)
        for mode in ("baseline","reuse"):
            execute(plen,prompts,mode,"warmup",0)
        for trial in range(1,REPEATS+1):
            order=("baseline","reuse") if trial%2==1 else ("reuse","baseline")
            for mode in order:
                execute(plen,prompts,mode,"measure",trial)
        del prompts
    summaries=[]
    paired=[]
    for plen in PREFIX_LENGTHS:
        for trial in range(1,REPEATS+1):
            b={r["request"]:r for r in raw_requests if r["prefix_tokens"]==plen and r["trial"]==trial and r["kind"]=="measure" and r["mode"]=="baseline"}
            c={r["request"]:r for r in raw_requests if r["prefix_tokens"]==plen and r["trial"]==trial and r["kind"]=="measure" and r["mode"]=="reuse"}
            for j in sorted(b.keys() & c.keys()):
                same_input=b[j]["request_input_sha256"]==c[j]["request_input_sha256"]
                a_ids=json.loads(b[j]["generated_token_ids"])
                c_ids=json.loads(c[j]["generated_token_ids"])
                paired.append(dict(prefix_tokens=plen,trial=trial,request=j,same_input=same_input,
                    exact_match=same_input and a_ids==c_ids,
                    matching_token_positions=sum(a==c for a,c in zip(a_ids,c_ids)), compared_positions=len(a_ids),
                    baseline_ttft_ms=b[j]["ttft_ms"],reuse_ttft_ms=c[j]["ttft_ms"]))
        for mode in ("baseline","reuse"):
            gs=[g for g in raw_groups if g["prefix_tokens"]==plen and g["kind"]=="measure" and g["mode"]==mode and g["status"]=="ok"]
            good_trials={g["trial"] for g in gs}
            rs=[r for r in raw_requests if r["prefix_tokens"]==plen and r["kind"]=="measure" and r["mode"]==mode and r["trial"] in good_trials]
            row=dict(prefix_tokens=plen,mode=mode,successful_groups=len(gs),successful_requests=len(rs))
            if gs:
                for k in ("prefix_build_ms","prefix_cache_bytes","peak_allocated_bytes","peak_reserved_bytes",
                    "cold_first_ttft_ms","sum_ttft_including_build_ms","total_including_build_ms",
                    "output_throughput_including_build_tokens_s","processed_input_tokens_including_build","logical_input_tokens",
                    *[f"cumulative_{j}_request_total_ms" for j in range(1,REQUESTS+1)]):
                    vals=[g[k] for g in gs]
                    for stat,fn in (("median",median),("min",min),("max",max)):
                        row[f"{k}_{stat}"]=fn(vals)
                for k in ("ttft_ms","tpot_ms","request_copy_ms"):
                    vals=[r[k] for r in rs]
                    for stat,fn in (("median",median),("min",min),("max",max)):
                        row[f"request_{k}_{stat}"]=fn(vals)
            ps=[p for p in paired if p["prefix_tokens"]==plen]
            row["compared_requests"]=len(ps)
            row["exact_match_requests"]=sum(p["exact_match"] for p in ps)
            summaries.append(row)
    write_csv(outdir/"paired_outputs.csv",paired)
    write_csv(outdir/"summary.csv",summaries)
    snapshot(outdir/"nvidia_smi_after.txt")
    dump(outdir/"status.json",dict(successful_measured_groups=sum(g["kind"]=="measure" and g["status"]=="ok" for g in raw_groups),
        expected_measured_groups=2*len(PREFIX_LENGTHS)*REPEATS,
        exact_match_requests=sum(p["exact_match"] for p in paired),compared_requests=len(paired)))
    print("PHASE3_COMPLETE: inspect status.json, summary.csv and paired_outputs.csv",flush=True)
    return 0 if all(g["status"]=="ok" for g in raw_groups) else 2

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir",type=Path,required=True)
    args=ap.parse_args()
    try:
        raise SystemExit(main(args.run_dir))
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
