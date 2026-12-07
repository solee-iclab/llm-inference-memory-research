"""Real-document QA, sequential exact-prefix reuse, and KV-cache offloading.
Uses pinned local model and exact previously selected manifest, without downloads.
"""
import argparse, collections, copy, csv, gc, hashlib, json, platform, re, statistics, string, subprocess, sys, time, traceback
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-3B-Instruct'
REV = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
MANIFEST_SHA = '5dae2a1f70fc72186488e6eecf118d222647a539dda068748f3029616cae93e3'
CHUNK = 1024
NOUT = 32
REPEATS = 3
QA_MAX = 128
BYTES_PER_TOKEN = 36864
GIB = 1024**3
TIMEOUT = 1800


def sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def append(p, obj):
    with p.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')
        f.flush()


def rows(p):
    if not p.exists():
        return []
    result = []
    for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            pass  # A killed worker may leave a partial final line.
    return result


def csvout(p, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def normalize(s):
    s = ''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def score(pred, refs):
    a = normalize(pred).split()
    best, em = 0., 0
    for ref in refs:
        b = normalize(ref).split()
        common = sum((collections.Counter(a) & collections.Counter(b)).values())
        best = max(best, 2 * common / (len(a) + len(b)) if a and b else float(a == b))
        em = max(em, int(a == b))
    return best, em


def common_prefix(sequences):
    return next((i for i, vals in enumerate(zip(*sequences)) if len(set(vals)) != 1), min(map(len, sequences)))


def prepare(manifest, out, verify_tokenizer=True):
    raw = manifest.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'Unexpected manifest; use the exact Phase4 data result.'
    docs = json.loads(raw)
    assert len(docs) == 9 and sum(len(d['questions']) for d in docs) == 27
    tok = None
    if verify_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True, trust_remote_code=False)
    records, plan = [], []
    for i, d in enumerate(docs):
        assert hashlib.sha256(d['context'].encode('utf-8')).hexdigest() == d['context_sha256']
        qs = []
        for j, q in enumerate(d['questions']):
            ids = q['input_ids']
            assert len(ids) == q['input_tokens'] and sha_ids(ids) == q['input_ids_sha256']
            assert q['references'] and all(isinstance(s, str) for s in q['references'])
            if tok is not None:
                rendered = tok.apply_chat_template(q['messages'], tokenize=False, add_generation_prompt=True)
                assert rendered == q['rendered_prompt']
                assert tok.encode(rendered, add_special_tokens=False) == ids
            qs.append(dict(question_index=j, question_id=q['question_id'], question=q['question'],
                           references=q['references'], input_tokens=len(ids), input_sha256=sha_ids(ids), input_ids=ids))
        if d['dataset'] == 'qasper' and d['target_context_tokens'] == 8192:
            study = 'prefix'
            plen = common_prefix([q['input_ids'] for q in qs])
            assert len(qs) == 4 and plen == d['common_prefix_tokens'] and 0 < plen < min(q['input_tokens'] for q in qs)
            modes = ['baseline', 'reuse']
        elif d['target_context_tokens'] == 16384:
            study, plen, modes = 'offload', 0, ['resident', 'offloaded']
        else:
            study, plen, modes = 'quality_only', 0, ['resident']
        case = dict(case_id=f'd{i+1:02d}', doc_index=i, study=study, modes=modes,
                    document_id=d['id'], title=d['title'], dataset=d['dataset'], context_tokens=d['context_tokens'],
                    prefix_tokens=plen, question_count=len(qs), perf_question_indices=list(range(len(qs))) if study == 'prefix' else ([0] if study == 'offload' else []))
        plan.append(case)
        records.append(dict(**case, questions=qs))
    assert sum(c['study'] == 'prefix' for c in plan) == 2 and sum(c['study'] == 'offload' for c in plan) == 3
    dump(out/'inputs.json', records)
    dump(out/'case_plan.json', plan)
    csvout(out/'input_checks.csv', [{**{k: v for k, v in c.items() if k != 'questions'}, **{k: v for k, v in q.items() if k != 'input_ids'}} for c in records for q in c['questions']])
    return plan


def worker(out, case):
    import torch, transformers, psutil
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    assert torch.cuda.is_available() and torch.__version__ == '2.8.0+cu128' and transformers.__version__ == '4.57.1'
    device = 'cuda:0'
    data = load(out/'inputs.json')[case['doc_index']]
    assert data['case_id'] == case['case_id']
    wd = out/'cases'/case['case_id']
    wd.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True,
                trust_remote_code=False, dtype=torch.float16, device_map={'':device}, attn_implementation='sdpa').eval()
    cfg = model.config
    assert getattr(cfg, '_commit_hash', None) == REV
    assert all(p.device.type == 'cuda' and p.dtype == torch.float16 for p in model.parameters())
    assert not getattr(cfg, 'use_sliding_window', False)
    hdim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    assert 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * hdim * 2 == BYTES_PER_TOKEN
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]); assert None not in eos
    torch.manual_seed(20261203)
    qlist = data['questions']
    for q in qlist:
        assert sha_ids(q['input_ids']) == q['input_sha256']
        assert len(q['input_ids']) + QA_MAX <= cfg.max_position_embeddings
    xs = [torch.tensor([q['input_ids']], dtype=torch.long, device=device) for q in qlist]
    plen = case['prefix_tokens']
    if plen:
        assert all(q['input_ids'][:plen] == qlist[0]['input_ids'][:plen] for q in qlist)
    proc = psutil.Process()
    dump(wd/'metadata.json', dict(case=case, model=MODEL, revision=REV, torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory, python=sys.version, platform=platform.platform(), eos_ids=sorted(eos), dtype='float16', attention='SDPA auto', batch=1, chunk=CHUNK, bytes_per_token=BYTES_PER_TOKEN))

    def clear():
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.synchronize()

    def locations(cache):
        sizes = {'cuda': 0, 'cpu': 0}
        for layer in cache.layers:
            for t in (layer.keys, layer.values):
                if isinstance(t, torch.Tensor):
                    sizes[t.device.type] += t.numel() * t.element_size()
        return sizes

    def check_cache(cache, length):
        sizes = locations(cache)
        assert sum(sizes.values()) == length * BYTES_PER_TOKEN, (sizes, length)
        assert int(cache.get_seq_length()) == length
        return sizes

    def part(x, start, end, cache, mask, pos):
        o = model(input_ids=x[:, start:end], attention_mask=mask[:, :end], cache_position=pos[start:end],
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
        return o.past_key_values, o

    def fill_range(x, start, end, cache, mask, pos, want_token=False):
        token = None
        for a in range(start, end, CHUNK):
            b = min(a + CHUNK, end)
            cache, o = part(x, a, b, cache, mask, pos)
            if b == end and want_token:
                token = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del o
        return cache, token

    @torch.inference_mode()
    def request(j, mode, kind, trial, nout, template, template_ptrs, build_ms):
        x = xs[j]; q = qlist[j]; s = x.shape[1]
        mask = torch.ones((1, s + nout), dtype=torch.long, device=device)
        pos = torch.arange(s + nout, dtype=torch.long, device=device)
        torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); rss0 = proc.memory_info().rss
        torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter(); copy_ms = 0.
        if mode == 'reuse':
            assert template is not None
            cache = copy.deepcopy(template)
            torch.cuda.synchronize(); copy_ms = (time.perf_counter() - t0) * 1000
            assert int(cache.get_seq_length()) == plen
            assert all(l.keys.data_ptr() != kp and l.values.data_ptr() != vp for l,(kp,vp) in zip(cache.layers, template_ptrs))
            cache, token = fill_range(x, plen, s, cache, mask, pos, True)
        else:
            cache = DynamicCache(config=cfg, offloading=mode == 'offloaded')
            if case['study'] == 'prefix':
                # Baseline uses the exact same boundary as reuse, so only reuse differs.
                cache, _ = fill_range(x, 0, plen, cache, mask, pos)
                cache, token = fill_range(x, plen, s, cache, mask, pos, True)
            else:
                cache, token = fill_range(x, 0, s, cache, mask, pos, True)
        torch.cuda.synchronize(); ttft = (time.perf_counter() - t0) * 1000
        pre_peak = torch.cuda.max_memory_allocated(); pre_reserved = torch.cuda.max_memory_reserved()
        pre = check_cache(cache, s); rss_pre = proc.memory_info().rss
        tokens = [token]
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1 = time.perf_counter()
        for i in range(nout - 1):
            if kind == 'quality' and token.item() in eos:
                break
            p = s + i
            o = model(input_ids=token, attention_mask=mask[:, :p+1], cache_position=pos[p:p+1],
                      past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values; token = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del o; tokens.append(token)
        torch.cuda.synchronize(); dec = (time.perf_counter() - t1) * 1000
        peak = max(pre_peak, torch.cuda.max_memory_allocated()); reserved = max(pre_reserved, torch.cuda.max_memory_reserved())
        output = torch.cat(tokens, dim=1).cpu().tolist()[0]
        final = check_cache(cache, s + len(output) - 1)
        if template is not None:
            assert int(template.get_seq_length()) == plen
            assert [(l.keys.data_ptr(), l.values.data_ptr()) for l in template.layers] == template_ptrs
        answer = tok.decode(output, skip_special_tokens=True)
        r = dict(case_id=case['case_id'], doc_index=case['doc_index'], study=case['study'], mode=mode, kind=kind, trial=trial,
                 question_index=j, question_id=q['question_id'], question=q['question'], input_tokens=s, input_sha256=q['input_sha256'],
                 prefix_tokens=plen, processed_input_tokens=s-plen if mode == 'reuse' else s,
                 copy_ms=copy_ms, prefix_build_ms=build_ms, ttft_ms=ttft, decode_ms=dec,
                 tpot_ms=dec/(len(output)-1) if len(output)>1 else None, total_ms=ttft+dec,
                 output_tokens=len(output), output_tokens_s=len(output)*1000/(ttft+dec),
                 base_allocated_bytes=base, prefill_peak_allocated_bytes=pre_peak, peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                 kv_prefill_cuda_bytes=pre['cuda'], kv_prefill_cpu_bytes=pre['cpu'], kv_prefill_bytes=sum(pre.values()),
                 kv_final_cuda_bytes=final['cuda'], kv_final_cpu_bytes=final['cpu'], rss_before_bytes=rss0, rss_prefill_end_bytes=rss_pre,
                 generated_token_ids=output, output_sha256=sha_ids(output), answer=answer,
                 stop_reason='eos' if kind=='quality' and output[-1] in eos else ('length_limit' if kind=='quality' else 'fixed_length'), status='ok')
        if kind == 'quality':
            r['references'] = q['references']; r['f1'], r['exact_match'] = score(answer, q['references'])
        return r

    @torch.inference_mode()
    def group(mode, kind, trial, indices):
        clear(); nout = QA_MAX if kind == 'quality' else (8 if kind == 'warmup' else NOUT)
        template = None; ptrs = []; build_ms = 0.; cache_bytes = 0
        build_peak = torch.cuda.memory_allocated(); build_reserved = torch.cuda.memory_reserved()
        if mode == 'reuse':
            x = xs[indices[0]]; mask = torch.ones((1, plen), dtype=torch.long, device=device); pos = torch.arange(plen, dtype=torch.long, device=device)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
            template = DynamicCache(config=cfg)
            template, _ = fill_range(x, 0, plen, template, mask, pos)
            torch.cuda.synchronize(); build_ms = (time.perf_counter() - t0) * 1000
            build_peak = torch.cuda.max_memory_allocated(); build_reserved = torch.cuda.max_memory_reserved()
            cache_bytes = sum(check_cache(template, plen).values())
            ptrs = [(l.keys.data_ptr(), l.values.data_ptr()) for l in template.layers]
            del mask, pos
        rs = []
        for j in indices:
            r = request(j, mode, kind, trial, nout, template, ptrs, build_ms)
            append(wd/'requests.jsonl', r); rs.append(r)
            print(f"{case['case_id']} {mode} {kind} {trial} q{j+1} TTFT={r['ttft_ms']:.1f}ms peak={r['peak_allocated_bytes']/GIB:.3f}GiB", flush=True)
        g = dict(case_id=case['case_id'], study=case['study'], mode=mode, kind=kind, trial=trial,
                 request_count=len(rs), expected_requests=len(indices), prefix_build_ms=build_ms, prefix_cache_bytes=cache_bytes,
                 peak_allocated_bytes=max(build_peak, max(r['peak_allocated_bytes'] for r in rs)),
                 peak_reserved_bytes=max(build_reserved, max(r['peak_reserved_bytes'] for r in rs)),
                 rss_prefill_end_bytes=max(r['rss_prefill_end_bytes'] for r in rs),
                 request_ttft_median_ms=statistics.median(r['ttft_ms'] for r in rs),
                 request_tpot_median_ms=statistics.median([r['tpot_ms'] for r in rs if r['tpot_ms'] is not None]) if any(r['tpot_ms'] is not None for r in rs) else None,
                 cold_first_ttft_ms=build_ms+rs[0]['ttft_ms'],
                 total_including_build_ms=build_ms+sum(r['total_ms'] for r in rs),
                 processed_input_tokens=(plen if mode=='reuse' else 0)+sum(r['processed_input_tokens'] for r in rs),
                 logical_input_tokens=sum(r['input_tokens'] for r in rs), output_tokens=sum(r['output_tokens'] for r in rs), status='ok')
        g['output_tokens_s_including_build'] = g['output_tokens'] * 1000 / g['total_including_build_ms']
        for n in range(1,len(rs)+1):
            g[f'cumulative_{n}_request_total_ms'] = build_ms + sum(r['total_ms'] for r in rs[:n])
        return g

    def execute(mode, kind, trial, indices):
        try:
            g = group(mode, kind, trial, indices)
        except Exception as e:
            traceback.print_exc()
            g = dict(case_id=case['case_id'], study=case['study'], mode=mode, kind=kind, trial=trial,
                     expected_requests=len(indices), status='oom' if isinstance(e, torch.cuda.OutOfMemoryError) else 'error', error=repr(e))
        append(wd/'groups.jsonl', g)
        print('GROUP', g['mode'], g['kind'], g['trial'], g['status'], flush=True)
        return g['status'] == 'ok'

    modes = case['modes']; indices = case['perf_question_indices']
    success = True
    warmed = {}
    for mode in modes:
        warmed[mode] = execute(mode, 'warmup', 0, [0]); success = warmed[mode] and success
    if indices:
        for trial in range(1, REPEATS+1):
            order = modes if (trial + case['doc_index']) % 2 else list(reversed(modes))
            for mode in order:
                if warmed[mode]:
                    success = execute(mode, 'measure', trial, indices) and success
    for mode in modes:
        if warmed[mode]:
            success = execute(mode, 'quality', 1, list(range(len(qlist)))) and success
    return 0 if success else 2


def summarize(out, plan):
    rr, gg = [], []
    for c in plan:
        wd = out/'cases'/c['case_id']; rr.extend(rows(wd/'requests.jsonl')); gg.extend(rows(wd/'groups.jsonl'))
    csvout(out/'raw_requests.csv', rr); csvout(out/'raw_groups.csv', gg)
    good_groups = {(g['case_id'],g['mode'],g['kind'],g['trial']) for g in gg if g['status']=='ok'}
    good_rows = [r for r in rr if r['status']=='ok' and (r['case_id'],r['mode'],r['kind'],r['trial']) in good_groups]
    metrics_group = ['prefix_build_ms','prefix_cache_bytes','peak_allocated_bytes','peak_reserved_bytes','rss_prefill_end_bytes','cold_first_ttft_ms','total_including_build_ms','processed_input_tokens','logical_input_tokens','output_tokens_s_including_build']
    metrics_req = ['ttft_ms','tpot_ms','copy_ms','kv_prefill_cuda_bytes','kv_prefill_cpu_bytes','kv_prefill_bytes','output_tokens_s']
    summaries, pairs, qa, paired_qa, fixed_pairs = [], [], [], [], []
    for c in plan:
        cid = c['case_id']; modes = c['modes']; sm = {}
        for mode in modes:
            gs = [g for g in gg if g['case_id']==cid and g['mode']==mode and g['kind']=='measure' and g['status']=='ok']
            rs = [r for r in good_rows if r['case_id']==cid and r['mode']==mode and r['kind']=='measure']
            qs = [r for r in good_rows if r['case_id']==cid and r['mode']==mode and r['kind']=='quality']
            row = dict(case_id=cid, document_id=c['document_id'], dataset=c['dataset'], study=c['study'], mode=mode, prefix_tokens=c['prefix_tokens'], successful_groups=len(gs), successful_requests=len(rs), expected_groups=REPEATS if c['perf_question_indices'] else 0, quality_questions=len(qs), expected_quality=c['question_count'])
            for data, keys, prefix in [(gs, metrics_group, 'group_'),(rs,metrics_req,'request_')]:
                for k in keys:
                    vals = [r[k] for r in data if r.get(k) is not None]
                    if vals:
                        row.update({prefix+k+'_median':statistics.median(vals),prefix+k+'_min':min(vals),prefix+k+'_max':max(vals)})
            if qs:
                row.update(mean_f1=statistics.mean(r['f1'] for r in qs), mean_em=statistics.mean(r['exact_match'] for r in qs))
            summaries.append(row); sm[mode] = row
            qa.extend(qs)
        if len(modes)!=2: continue
        m0,m1 = modes; a,b=sm[m0],sm[m1]
        pair=dict(case_id=cid,document_id=c['document_id'],study=c['study'],baseline=m0,optimized=m1,baseline_groups=a['successful_groups'],optimized_groups=b['successful_groups'])
        if a['successful_groups']==b['successful_groups']==REPEATS:
            for k in ['group_'+x+'_median' for x in metrics_group]+['request_'+x+'_median' for x in metrics_req]:
                if k not in a or k not in b: continue
                x,y=a[k],b[k]; pair[k+'_baseline']=x; pair[k+'_optimized']=y
                if x: pair[k+'_change_pct']=100*(y-x)/x
        pairs.append(pair)
        for kind,dest in [('quality',paired_qa),('measure',fixed_pairs)]:
            x={(r['trial'],r['question_index']):r for r in good_rows if r['case_id']==cid and r['mode']==m0 and r['kind']==kind}
            y={(r['trial'],r['question_index']):r for r in good_rows if r['case_id']==cid and r['mode']==m1 and r['kind']==kind}
            for key in sorted(x.keys() & y.keys()):
                r,s=x[key],y[key]; same=r['input_sha256']==s['input_sha256']; assert same
                p=dict(case_id=cid,study=c['study'],trial=key[0],question_index=key[1],question_id=r['question_id'],question=r['question'],input_sha256=r['input_sha256'],baseline=m0,optimized=m1,token_ids_match=r['generated_token_ids']==s['generated_token_ids'],baseline_answer=r['answer'],optimized_answer=s['answer'],baseline_stop=r['stop_reason'],optimized_stop=s['stop_reason'],baseline_output_tokens=r['output_tokens'],optimized_output_tokens=s['output_tokens'])
                if kind=='quality': p.update(references=r['references'],baseline_f1=r['f1'],optimized_f1=s['f1'],baseline_em=r['exact_match'],optimized_em=s['exact_match'])
                dest.append(p)
    csvout(out/'summary.csv', summaries); csvout(out/'paired_performance.csv',pairs)
    csvout(out/'quality_results.csv',qa); csvout(out/'paired_quality.csv',paired_qa); csvout(out/'paired_fixed_outputs.csv',fixed_pairs)
    baseline_qa=[r for r in qa if r['mode'] in ('resident','baseline')]
    expected_groups=sum(len(c['modes'])*REPEATS for c in plan if c['perf_question_indices'])
    expected_requests=sum(len(c['modes'])*REPEATS*len(c['perf_question_indices']) for c in plan)
    expected_quality=sum(c['question_count']*len(c['modes']) for c in plan)
    expected_pairs=sum(c['question_count'] for c in plan if len(c['modes'])==2)
    status=dict(successful_measured_groups=sum(g['status']=='ok' and g['kind']=='measure' for g in gg),expected_measured_groups=expected_groups,
                successful_measured_requests=sum(r['kind']=='measure' for r in good_rows),expected_measured_requests=expected_requests,
                successful_quality_requests=len(qa),expected_quality_requests=expected_quality,
                baseline_quality_questions=len(baseline_qa),expected_baseline_quality_questions=27,
                quality_pairs=len(paired_qa),expected_quality_pairs=expected_pairs,
                quality_token_match=sum(p['token_ids_match'] for p in paired_qa),fixed_output_pairs=len(fixed_pairs),fixed_output_token_match=sum(p['token_ids_match'] for p in fixed_pairs))
    if len(baseline_qa)==27:
        status.update(baseline_subset_mean_f1=statistics.mean(r['f1'] for r in baseline_qa),baseline_subset_mean_em=statistics.mean(r['exact_match'] for r in baseline_qa))
    dump(out/'status.json',status)
    return status


def main(out, manifest):
    out.mkdir(parents=True, exist_ok=True); plan=prepare(manifest,out)
    dump(out/'protocol.json',dict(model=MODEL,revision=REV,manifest_sha256=MANIFEST_SHA,chunk=CHUNK,batch=1,fixed_output=NOUT,quality_max_output=QA_MAX,repeats=REPEATS,
         selection='All nine previously selected documents and all 27 questions for baseline QA. Prefix: both 8K Qasper docs, all 4 questions per group. Offload: all three 16K-bin docs, first question for performance and all questions for quality. Other docs quality-only.',
         prefix='Exact longest common input-token prefix, same explicit prefix boundary in both arms; deep-copy template per sequential request; cold build included in group totals. No physical cache block sharing.',
         offloading='DynamicCache(config=cfg, offloading=True); compare resident with same chunk, prompt and generation settings.',
         timing='Synchronized model-side phases; model loading, input tensors and post-measurement QA scoring excluded. Fixed output ignores EOS; separate greedy EOS QA. Allocator metrics not physical VRAM. No measured bus bandwidth.',
         quality='Max normalized whitespace-token F1 and EM over provided references; same as Phase4A; selected subset not official full benchmark. QA-only baseline scores do not test optimized modes.',timeout_per_doc_seconds=TIMEOUT))
    statuses=[]
    for c in plan:
        wd=out/'cases'/c['case_id']; wd.mkdir(parents=True,exist_ok=True)
        print('CASE',c['case_id'],c['study'],flush=True)
        try:
            with (wd/'worker.log').open('w',encoding='utf-8') as f:
                p=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--run-dir',str(out),'--case-id',c['case_id']],stdout=f,stderr=subprocess.STDOUT,timeout=TIMEOUT)
            st=dict(case_id=c['case_id'],returncode=p.returncode)
        except subprocess.TimeoutExpired: st=dict(case_id=c['case_id'],returncode=124,error='case timeout')
        except Exception as e: st=dict(case_id=c['case_id'],returncode=1,error=repr(e))
        statuses.append(st); dump(out/'case_status.json',statuses); print('DONE',st,flush=True); summarize(out,plan)
    status=summarize(out,plan); print('FINAL',status,flush=True)
    return 0 if all(s['returncode']==0 for s in statuses) and status['successful_measured_requests']==status['expected_measured_requests'] and status['successful_quality_requests']==status['expected_quality_requests'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--manifest',type=Path); p.add_argument('--case-id'); a=p.parse_args()
    try:
        if a.case_id:
            c=next(c for c in load(a.run_dir/'case_plan.json') if c['case_id']==a.case_id); sys.exit(worker(a.run_dir,c))
        if not a.manifest: p.error('--manifest is required')
        sys.exit(main(a.run_dir,a.manifest))
    except Exception:
        traceback.print_exc(); sys.exit(1)
