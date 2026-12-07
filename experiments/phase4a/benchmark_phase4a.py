"""Matched natural vs repeated context experiment; isolated CUDA subprocesses."""
import argparse, collections, csv, gc, hashlib, json, os, platform, re, statistics, string, subprocess, sys, time, traceback
from pathlib import Path

MODEL='Qwen/Qwen2.5-3B-Instruct'
REV='aa8e72537993ba99e69dfaafa59ed015b17504d1'
MANIFEST_SHA='5dae2a1f70fc72186488e6eecf118d222647a539dda068748f3029616cae93e3'
SEED_TEXT='Memory systems provide storage and data movement for numerical computation. A researcher measures latency, capacity and throughput under controlled conditions. '
CHUNK=1024
NOUT=32
REPEATS=3
MIB=1024**2
GIB=1024**3


def sha_ids(ids): return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
def sha_text(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def append(p,x):
    with p.open('a',encoding='utf-8') as f: f.write(json.dumps(x,ensure_ascii=False)+'\n'); f.flush()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def read_rows(p):
    if not p.exists(): return []
    out=[]
    for s in p.read_text(encoding='utf-8',errors='replace').splitlines():
        try: out.append(json.loads(s))
        except ValueError: pass
    return out
def csvout(p,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def norm(s):
    s=''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def score(pred,refs):
    a=norm(pred).split(); best=0.; em=0
    for ref in refs:
        b=norm(ref).split(); n=sum((collections.Counter(a)&collections.Counter(b)).values())
        best=max(best,2*n/(len(a)+len(b)) if a and b else float(a==b))
        em=max(em,int(a==b))
    return best,em

def prepare(manifest,out):
    from transformers import AutoTokenizer
    raw=manifest.read_bytes(); assert hashlib.sha256(raw).hexdigest()==MANIFEST_SHA, 'Unexpected selection manifest; do not silently substitute dataset'
    docs=json.loads(raw); assert len(docs)==9 and sum(len(d['questions']) for d in docs)==27
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,trust_remote_code=False,use_fast=True)
    seed=tok.encode(SEED_TEXT,add_special_tokens=False); assert seed
    selected=[d for d in docs if d['target_context_tokens']==8192]; assert len(selected)==3
    plan=[]; records=[]
    for i,d in enumerate(selected):
        q=d['questions'][0]; rendered=q['rendered_prompt']; context=d['context']; ids=q['input_ids']
        assert sha_ids(ids)==q['input_ids_sha256'] and sha_text(context)==d['context_sha256']
        assert tok.apply_chat_template(q['messages'],tokenize=False,add_generation_prompt=True)==rendered
        enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
        assert enc['input_ids']==ids
        start=rendered.index('Document:\n')+len('Document:\n'); end=start+len(context)
        assert rendered[start:end]==context
        # Keep tokens crossing a document boundary untouched. Replace only tokens completely inside the document.
        span=[j for j,(a,b) in enumerate(enc['offset_mapping']) if start<=a<b<=end]
        assert span and span==list(range(span[0],span[-1]+1))
        lo,hi=span[0],span[-1]+1; n=hi-lo
        rep=(seed*((n+len(seed)-1)//len(seed)))[:n]
        syn=ids[:lo]+rep+ids[hi:]
        assert len(syn)==len(ids) and syn[:lo]==ids[:lo] and syn[hi:]==ids[hi:] and syn!=ids
        record=dict(doc_index=i,dataset=d['dataset'],document_id=d['id'],title=d['title'],question_id=q['question_id'],question=q['question'],references=q['references'],original_annotations=q.get('original_annotations'),prompt_tokens=len(ids),context_tokens=d['context_tokens'],replacement_start=lo,replacement_end=hi,replaced_tokens=n,real_sha256=sha_ids(ids),repeated_sha256=sha_ids(syn),real_input_ids=ids,repeated_input_ids=syn)
        records.append(record)
        # Predetermined order across documents; alternate input/mode order to reduce systematic drift.
        orders=[('real','full'),('repeated','chunk'),('repeated','full'),('real','chunk')]
        if i%2: orders=list(reversed(orders))
        for typ,mode in orders: plan.append(dict(case_id=f'd{i+1}_{typ}_{mode}',doc_index=i,input_type=typ,mode=mode))
    dump(out/'inputs.json',records); dump(out/'case_plan.json',plan)
    csvout(out/'input_checks.csv',[{k:v for k,v in r.items() if k not in ('real_input_ids','repeated_input_ids','references','original_annotations')} for r in records])
    return plan

def worker(out,case):
    import torch, transformers, psutil
    from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
    assert torch.cuda.is_available() and torch.__version__=='2.8.0+cu128' and transformers.__version__=='4.57.1'
    d=load(out/'inputs.json')[case['doc_index']]; typ=case['input_type']; mode=case['mode']; wd=out/'cases'/case['case_id']; wd.mkdir(parents=True,exist_ok=True)
    ids=d[typ+'_input_ids']; assert sha_ids(ids)==d[typ+'_sha256']
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,trust_remote_code=False,dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    cfg=model.config; assert getattr(cfg,'_commit_hash',None)==REV and all(p.device.type=='cuda' and p.dtype==torch.float16 for p in model.parameters())
    assert not getattr(cfg,'use_sliding_window',False)
    eos=model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,list) else [eos]); assert None not in eos
    assert len(ids)+128<=cfg.max_position_embeddings
    dump(wd/'metadata.json',dict(case=case,document_id=d['document_id'],input_sha256=sha_ids(ids),input_tokens=len(ids),gpu=torch.cuda.get_device_name(),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,revision=REV,python=sys.version,platform=platform.platform(),eos_ids=sorted(eos),attention='SDPA auto',dtype='float16',max_output=128))
    torch.manual_seed(20261203); device='cuda:0'; x=torch.tensor([ids],dtype=torch.long,device=device); s=x.shape[1]; chunk=s if mode=='full' else CHUNK
    proc=psutil.Process()
    def clear():
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    def snap():
        try:
            r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            return r.stdout.strip()
        except Exception as e: return repr(e)
    @torch.inference_mode()
    def trial(nout,stop_eos=False,profile=False):
        cache=DynamicCache(config=cfg); mask=torch.ones((1,s+nout),dtype=torch.long,device=device); pos=torch.arange(s+nout,dtype=torch.long,device=device)
        torch.cuda.synchronize(); base=torch.cuda.memory_allocated(); rss0=proc.memory_info().rss; torch.cuda.reset_peak_memory_stats()
        def prefill():
            nonlocal cache
            for a in range(0,s,chunk):
                b=min(a+chunk,s); o=model(input_ids=x[:,a:b],attention_mask=mask[:,:b],cache_position=pos[a:b],past_key_values=cache,use_cache=True,logits_to_keep=1); cache=o.past_key_values
                if b==s: token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True)
                del o
            torch.cuda.synchronize(); return token
        t0=time.perf_counter(); ops=[]
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof: token=prefill()
            ops=[dict(op=k.key,count=k.count) for k in prof.key_averages() if 'scaled_dot_product' in k.key.lower() or 'flash_attention' in k.key.lower()]; del prof
        else: token=prefill()
        ttft=(time.perf_counter()-t0)*1000; pre_peak=torch.cuda.max_memory_allocated(); pre_res=torch.cuda.max_memory_reserved(); rss_pre=proc.memory_info().rss
        kv=sum(t.numel()*t.element_size() for l in cache.layers for t in (l.keys,l.values) if isinstance(t,torch.Tensor)); assert kv==s*36864 and int(cache.get_seq_length())==s
        tokens=[token]; torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1=time.perf_counter()
        for i in range(nout-1):
            if stop_eos and token.item() in eos: break
            p=s+i; o=model(input_ids=token,attention_mask=mask[:,:p+1],cache_position=pos[p:p+1],past_key_values=cache,use_cache=True,logits_to_keep=1); cache=o.past_key_values; token=o.logits[:,-1,:].argmax(dim=-1,keepdim=True); del o; tokens.append(token)
        torch.cuda.synchronize(); dec=(time.perf_counter()-t1)*1000; peak=max(pre_peak,torch.cuda.max_memory_allocated()); reserved=max(pre_res,torch.cuda.max_memory_reserved()); output=torch.cat(tokens,dim=1).cpu().tolist()[0]; assert int(cache.get_seq_length())==s+len(output)-1
        return dict(ttft_ms=ttft,decode_ms=dec,tpot_ms=dec/(len(output)-1) if len(output)>1 else None,total_ms=ttft+dec,output_tokens=len(output),output_tokens_s=len(output)*1000/(ttft+dec),base_allocated_bytes=base,prefill_peak_allocated_bytes=pre_peak,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,kv_prefill_bytes=kv,rss_before_bytes=rss0,rss_prefill_end_bytes=rss_pre,generated_token_ids=output,output_sha256=sha_ids(output),answer=tok.decode(output,skip_special_tokens=True),stop_reason='eos' if stop_eos and output[-1] in eos else ('length_limit' if stop_eos else 'fixed_length'),prefill_sdpa_ops=ops)
    def run(kind,i,n,stop=False,profile=False):
        row=dict(**case,document_id=d['document_id'],question_id=d['question_id'],input_tokens=s,input_sha256=sha_ids(ids),kind=kind,trial=i)
        try:
            clear(); row['nvidia_smi_before']=snap(); row.update(trial(n,stop,profile)); row['status']='ok'; row['nvidia_smi_after']=snap()
            if kind=='quality': row['f1'],row['exact_match']=score(row['answer'],d['references'])
        except Exception as e:
            row.update(status='oom' if isinstance(e,torch.cuda.OutOfMemoryError) else 'error',error=repr(e)); traceback.print_exc()
        append(wd/'trials.jsonl',row)
        print(case['case_id'],kind,i,row['status'],f"TTFT={row.get('ttft_ms',0):.2f}ms peak={row.get('peak_allocated_bytes',0)/GIB:.3f}GiB",flush=True)
        return row['status']=='ok'
    # Profiling only on a separate warm-up, excluded from all timing summaries.
    warmed=run('warmup_profile',0,8,profile=True)
    if not warmed:
        print('Profiled warm-up failed; retry once without profiling.',flush=True); warmed=run('warmup_plain',0,8)
    if not warmed: return 2
    for i in range(1,REPEATS+1):
        if not run('measure',i,NOUT): return 2
    if typ=='real' and not run('quality',1,128,stop=True): return 2
    return 0

def summarize(out,plan):
    rows=[]
    for c in plan: rows.extend(read_rows(out/'cases'/c['case_id']/'trials.jsonl'))
    csvout(out/'raw_trials.csv',rows); summaries=[]; pairs=[]; quality=[]
    for c in plan:
        rs=[r for r in rows if r['case_id']==c['case_id'] and r['kind']=='measure' and r['status']=='ok']; sm={**c,'successful_trials':len(rs),'expected_trials':REPEATS}
        if rs:
            for k in ('ttft_ms','tpot_ms','total_ms','output_tokens_s','peak_allocated_bytes','prefill_peak_allocated_bytes','peak_reserved_bytes','kv_prefill_bytes','rss_prefill_end_bytes'):
                a=[r[k] for r in rs]; sm.update({k+'_median':statistics.median(a),k+'_min':min(a),k+'_max':max(a)})
        summaries.append(sm)
    by={(r['doc_index'],r['input_type'],r['mode']):r for r in summaries}
    for i in range(3):
        for typ in ('real','repeated'):
            a=by[i,typ,'full']; b=by[i,typ,'chunk']; row=dict(doc_index=i,input_type=typ,full_success=a['successful_trials'],chunk_success=b['successful_trials'])
            if a['successful_trials']==REPEATS and b['successful_trials']==REPEATS:
                for k in ('ttft_ms','peak_allocated_bytes','total_ms','tpot_ms'):
                    x=a[k+'_median']; y=b[k+'_median']; row[k+'_full']=x; row[k+'_chunk']=y; row[k+'_reduction_pct']=100*(x-y)/x
            pairs.append(row)
        qa={r['mode']:r for r in rows if r['doc_index']==i and r['kind']=='quality' and r['status']=='ok'}
        if len(qa)==2:
            a,b=qa['full'],qa['chunk']; quality.append(dict(doc_index=i,question_id=a['question_id'],full_answer=a['answer'],chunk_answer=b['answer'],full_f1=a['f1'],chunk_f1=b['f1'],full_em=a['exact_match'],chunk_em=b['exact_match'],full_stop=a['stop_reason'],chunk_stop=b['stop_reason'],token_ids_match=a['generated_token_ids']==b['generated_token_ids']))
    csvout(out/'summary.csv',summaries); csvout(out/'paired_reductions.csv',pairs); csvout(out/'quality_pairs.csv',quality)
    dump(out/'status.json',dict(successful_measures=sum(r['successful_trials'] for r in summaries),expected_measures=len(plan)*REPEATS,quality_pairs=len(quality),expected_quality_pairs=3))

def main(out,manifest):
    out.mkdir(parents=True,exist_ok=True); plan=prepare(manifest,out)
    dump(out/'protocol.json',dict(manifest_sha256=MANIFEST_SHA,model=MODEL,revision=REV,document_selection='All three previously selected 8K-bin documents, first stored question; no outcome-driven selection',input_control='Exact equal input length and identical outside-document token IDs; replace only tokens completely inside document with repeated synthetic seed',chunk=CHUNK,batch=1,output_fixed=NOUT,repeats=REPEATS,warmup='profiled, excluded; retry plain on failure',quality='separate greedy EOS-stopped max 128, real inputs only; max normalized whitespace-token F1 and EM over golds, not official benchmark score',timeout_per_case_seconds=900,measurement='CUDA sync at phase boundaries, model load/input setup excluded; allocated bytes not dedicated VRAM; full vs chunk may choose different kernels'))
    statuses=[]
    for c in plan:
        print('CASE',c['case_id'],flush=True); wd=out/'cases'/c['case_id']; wd.mkdir(parents=True,exist_ok=True)
        try:
            with (wd/'worker.log').open('w',encoding='utf-8') as f:
                # Child stdout also included in case log; parent records completion and status.
                p=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--run-dir',str(out),'--case-id',c['case_id']],stdout=f,stderr=subprocess.STDOUT,timeout=900)
            rc=p.returncode; statuses.append(dict(case_id=c['case_id'],returncode=rc))
        except subprocess.TimeoutExpired: statuses.append(dict(case_id=c['case_id'],returncode=124,error='900s case timeout'))
        except Exception as e: statuses.append(dict(case_id=c['case_id'],returncode=1,error=repr(e)))
        print('DONE',statuses[-1],flush=True); dump(out/'case_status.json',statuses); summarize(out,plan)
    return 0 if all(s['returncode']==0 for s in statuses) else 2

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--manifest',type=Path); p.add_argument('--case-id'); a=p.parse_args()
    try:
        if a.case_id:
            case=next(c for c in load(a.run_dir/'case_plan.json') if c['case_id']==a.case_id); sys.exit(worker(a.run_dir,case))
        if not a.manifest: p.error('--manifest is required')
        sys.exit(main(a.run_dir,a.manifest))
    except Exception: traceback.print_exc(); sys.exit(1)
