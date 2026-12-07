"""Download official benchmark files, inventory and select fixed documents before inference.
No model weights loaded, no GPU inference, no dependency installation.
"""
import argparse, csv, hashlib, json, os, platform, shutil, tarfile, time, traceback, zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from transformers import AutoTokenizer, __version__ as transformers_version

PROJECT = Path(r'C:\proj\AI_Memory_Research')
MODEL = 'Qwen/Qwen2.5-3B-Instruct'
REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
SOURCES = {
    'qasper': ('https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz', 'qasper-test-and-evaluator-v0.3.tgz', '72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72'),
    'multifieldqa_en': ('https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip', 'longbench-data.zip', None),
}
TARGETS = (2048,8192,16384)
SYS = 'You are a document question-answering assistant. Answer using only the provided document. Give a concise answer. If the document does not contain the answer, respond "unanswerable".'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def textsha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def download(key, folder):
    url, name, expected = SOURCES[key]; p = folder / name
    if not p.exists():
        part = p.with_suffix(p.suffix+'.part')
        for attempt in range(3):
            try:
                print('Downloading', key, 'attempt', attempt+1, url, flush=True)
                with urlopen(Request(url, headers={'User-Agent':'AI-Memory-Research/1.0'}), timeout=90) as response, part.open('wb') as f:
                    done=0; next_print=0; total=response.headers.get('Content-Length','unknown')
                    while True:
                        block=response.read(1024*1024)
                        if not block: break
                        f.write(block); done+=len(block)
                        if done>=next_print:
                            print(f'{key}: {done:,} / {total} bytes', flush=True); next_print=done+10*1024*1024
                    if total.isdigit() and done!=int(total): raise IOError(f'Incomplete download: {done}/{total}')
                digest=sha(part)
                if expected and digest!=expected: raise IOError('Official archive SHA256 mismatch: '+digest)
                part.replace(p); break
            except Exception:
                traceback.print_exc()
                if attempt==2: raise
                time.sleep(3)
    digest=sha(p)
    if expected and digest!=expected: raise IOError(f'Existing archive SHA256 mismatch: {p}. Remove this cache file and retry.')
    print('Archive ready:',p,'SHA256:',digest,flush=True)
    return p, {'dataset':key,'url':url,'archive':name,'bytes':p.stat().st_size,'sha256':digest,'official_sha256':expected}

def read_qasper(p):
    with tarfile.open(p,'r:gz') as tf:
        matches=[m for m in tf.getmembers() if m.isfile() and Path(m.name).name=='qasper-test-v0.3.json']
        if len(matches)!=1: raise ValueError('Expected exactly one official test JSON, found '+str([m.name for m in matches]))
        data=json.load(tf.extractfile(matches[0]))
    if not isinstance(data,dict) or len(data)!=416: raise ValueError(f'Unexpected Qasper test paper count: {len(data)}')
    docs=[]
    for docid, paper in sorted(data.items()):
        title=paper.get('title') or ''; abstract=paper.get('abstract') or ''
        sections=[]
        for s in paper['full_text']:
            heading=s.get('section_name') or ''; paras=s.get('paragraphs') or []
            sections.append((heading+'\n' if heading else '')+'\n\n'.join(str(x) for x in paras))
        context='Title: '+title+'\n\nAbstract:\n'+abstract+'\n\n'+'\n\n'.join(sections)
        questions=[]; seen=set()
        for q in paper['qas']:
            question=q.get('question') or ''; raw_answers=q.get('answers') or []; answers=[]
            if not question.strip() or question.strip() in seen: continue
            for a in raw_answers:
                v=a.get('answer',{}); ans=None
                if v.get('unanswerable'): ans='unanswerable'
                elif v.get('extractive_spans'): ans=', '.join(v['extractive_spans'])
                elif v.get('free_form_answer'): ans=v['free_form_answer']
                elif v.get('yes_no') is not None: ans='yes' if v['yes_no'] else 'no'
                if ans is not None: answers.append(ans)
            if not answers: continue
            seen.add(question.strip())
            questions.append({'question_id':str(q.get('question_id','')),'question':question,'references':answers,'original_annotations':raw_answers})
        docs.append({'dataset':'qasper','id':str(docid),'title':title,'context':context,'questions':questions})
    return docs

def read_longbench(p):
    with zipfile.ZipFile(p) as z:
        matches=[n for n in z.namelist() if n.rstrip('/').split('/')[-1]=='multifieldqa_en.jsonl']
        if len(matches)!=1: raise ValueError('Unexpected MultiFieldQA file names: '+str(matches))
        records=[json.loads(line) for line in z.read(matches[0]).decode('utf-8').splitlines() if line.strip()]
    if len(records)!=150: raise ValueError(f'Unexpected MultiFieldQA-en sample count: {len(records)}')
    return [{'dataset':'multifieldqa_en','id':str(r['_id']),'title':'', 'context':r['context'],'questions':[{'question_id':str(r['_id']),'question':r['input'],'references':r['answers']}], 'source_length':r.get('length')} for r in records]

def render(tok, context, question):
    messages=[{'role':'system','content':SYS},{'role':'user','content':'Document:\n'+context+'\n\nQuestion: '+question+'\nAnswer:'}]
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    ids=tok.encode(rendered,add_special_tokens=False)
    return messages, rendered, ids

def common_prefix(rows):
    if not rows: return 0
    return next((i for i, t in enumerate(zip(*rows)) if len(set(t))!=1), min(map(len,rows)))

def select(docs, tok, out):
    inventory=[]; selected=[]; used_context=set(); selection_log=[]
    for d in docs:
        ids=tok.encode(d['context'],add_special_tokens=False)
        d['context_tokens']=len(ids); d['context_sha256']=textsha(d['context'])
        inventory.append({'dataset':d['dataset'],'id':d['id'],'title':d['title'],'context_tokens':len(ids),'question_count':len(d['questions']),'context_sha256':d['context_sha256']})
    for ds in ('qasper','multifieldqa_en'):
        for target in TARGETS:
            limit=2 if ds=='qasper' else 1
            eligible=[d for d in docs if d['dataset']==ds and target*.75<=d['context_tokens']<=target*1.25 and len(d['questions'])>=(2 if ds=='qasper' else 1)]
            # Prefer >=4 unique questions for shared-prefix groups; otherwise >=2. Rank by distance then ID.
            eligible.sort(key=lambda d:(0 if ds!='qasper' or len(d['questions'])>=4 else 1,abs(d['context_tokens']-target),d['id']))
            chosen=[]
            for d in eligible:
                if d['context_sha256'] in used_context: continue
                qs=[]; tokens=[]
                for q in d['questions'][:(4 if ds=='qasper' else 1)]:
                    msgs, prompt, ids=render(tok,d['context'],q['question']); tokens.append(ids)
                    qs.append({**q,'messages':msgs,'rendered_prompt':prompt,'input_tokens':len(ids),'input_ids_sha256':textsha(json.dumps(ids,separators=(',',':'))),'input_ids':ids})
                if any(len(x)+128>32768 for x in tokens): continue
                cp=common_prefix(tokens) if len(tokens)>1 else None
                row={**d,'questions':qs,'target_context_tokens':target,'common_prefix_tokens':cp,'selection_rank':len(chosen)+1}
                chosen.append(row); selected.append(row); used_context.add(d['context_sha256'])
                if len(chosen)>=limit: break
            selection_log.append({'dataset':ds,'target_context_tokens':target,'window':[int(target*.75),int(target*1.25)],'eligible_documents':len(eligible),'selected_documents':len(chosen),'target_documents':limit})
    with (out/'document_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','id','title','context_tokens','question_count','context_sha256']); w.writeheader(); w.writerows(inventory)
    dump(out/'selection_log.json',selection_log)
    dump(out/'selected_documents.json',selected)
    rows=[]; prompts=out/'selected_inputs'; prompts.mkdir(exist_ok=True)
    for i,d in enumerate(selected,1):
        tag=f'{i:02d}_{d["dataset"]}_{d["target_context_tokens"]}'
        (prompts/f'{tag}_document.txt').write_text(d['context'],encoding='utf-8')
        for j,q in enumerate(d['questions'],1):
            (prompts/f'{tag}_q{j}_prompt.txt').write_text(q['rendered_prompt'],encoding='utf-8')
            rows.append({'dataset':d['dataset'],'document_id':d['id'],'title':d['title'],'target':d['target_context_tokens'],'context_tokens':d['context_tokens'],'common_prefix_tokens':d['common_prefix_tokens'],'question_id':q['question_id'],'question':q['question'],'references_json':json.dumps(q['references'],ensure_ascii=False),'prompt_tokens':q['input_tokens'],'prompt_file':f'{tag}_q{j}_prompt.txt'})
    fields=['dataset','document_id','title','target','context_tokens','common_prefix_tokens','question_id','question','references_json','prompt_tokens','prompt_file']
    with (out/'selected_questions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    report=['# Phase 4 dataset selection (before inference)','',f'Inventory: {len(inventory)} documents/samples; selected: {len(selected)}; questions: {len(rows)}.','', 'No model inference was performed. Document length is measured on the reconstructed text; final prompt length includes chat formatting.','']
    for i,d in enumerate(selected,1):
        report.extend([f'## {i}. {d["dataset"]} / {d["id"]}',f'Title: {d["title"] or "Not provided"}',f'Context: {d["context_tokens"]} tokens; target: {d["target_context_tokens"]}; common prompt prefix: {d["common_prefix_tokens"]}',f'Excerpt (first 350 characters): {d["context"][:350]}',''])
        for q in d['questions']:
            report.extend([f'- Question ({q["input_tokens"]} prompt tokens): {q["question"]}',f'  - Gold: {json.dumps(q["references"],ensure_ascii=False)}'])
        report.append('')
    (out/'selection_preview.md').write_text('\n'.join(report),encoding='utf-8')
    print('Selected documents:',len(selected),'questions:',len(rows),flush=True)
    for r in selection_log: print(r,flush=True)
    return len(selected),len(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',type=Path,required=True); ap.add_argument('--project',type=Path,default=PROJECT); args=ap.parse_args()
    out=args.run_dir; out.mkdir(parents=True,exist_ok=True); cache=args.project/'datasets'/'phase4'; cache.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HOME']=str(args.project/'hf_cache')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True,trust_remote_code=False)
    print('Local tokenizer loaded:', MODEL, REVISION, flush=True)
    meta={'model':MODEL,'revision':REVISION,'transformers':transformers_version,'python':platform.python_version(),'sources':[],'errors':{},'selection_rule':{'targets':TARGETS,'window_relative':.25,'qasper_per_target':2,'longbench_per_target':1,'qasper_min_questions':2,'qasper_prefer_questions':4,'max_questions':4,'rank':'question-count tier, absolute context length distance, id','truncation':False,'generation_room_tokens':128},'system_prompt':SYS}
    docs=[]
    for key, reader in [('qasper',read_qasper),('multifieldqa_en',read_longbench)]:
        try:
            p, source=download(key,cache); dataset=reader(p); docs.extend(dataset); meta['sources'].append({**source,'record_count':len(dataset)})
            print('Parsed',key,len(dataset),flush=True)
        except Exception as exc:
            meta['errors'][key]=str(exc); traceback.print_exc()
        dump(out/'metadata.json',meta)
    if not docs: raise RuntimeError('No dataset could be read; see metadata.json')
    n,q=select(docs,tok,out); meta.update(selected_documents=n,selected_questions=q); dump(out/'metadata.json',meta)
    return 1 if meta['errors'] or not n else 0

if __name__=='__main__': raise SystemExit(main())
