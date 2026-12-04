"""Run the frozen CS329H format/readout diagnostic with atomic chunk recovery."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.elicitation.readout_diagnostic import (atomic_json,build_rows,causal_target_mask,digest,file_digest,
                                               is_refusal,load_chunk,parse_choice,save_chunk,summarize)


def run(inputs:Path,model_path:Path,out:Path,smoke=False):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from src.steering.directions import steer
    bank=json.loads((inputs/'bank.json').read_text())
    assert file_digest(inputs/'directions.pt')==bank['directions_sha256']
    for name,expected in bank['model_files'].items():
        if file_digest(model_path/name)!=expected:
            raise ValueError(f'model file mismatch: {name}')
    if not torch.cuda.is_available():
        raise RuntimeError('Gemma9B inference requires CUDA; no large local fallback')
    torch.manual_seed(3292026)
    np.random.seed(3292026)
    torch.backends.cuda.matmul.allow_tf32=False
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    labels={}
    for fmt in bank['formats'].values():
        for label in fmt['labels']:
            ids=tokenizer.encode(label,add_special_tokens=False)
            if len(ids)!=1 or tokenizer.decode(ids)!=label:
                raise ValueError(f'invalid single-token answer label: {label!r} {ids}')
            labels[label]=ids[0]
    if len(set(labels.values()))!=len(labels):
        raise ValueError('answer labels alias token IDs')
    scores,gens,fluency=build_rows(bank,smoke)
    rendered = lambda user:tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
    # Validate the first-response boundary, rather than assuming standalone labels
    # have the same tokenization in assistant context.
    context_checks={}
    for label in labels:
        prefix=rendered(scores[0]['user'])
        before=tokenizer.encode(prefix,add_special_tokens=False)
        after=tokenizer.encode(prefix+label,add_special_tokens=False)
        if after!=before+[labels[label]]:
            raise ValueError(f'label changes tokenization at assistant boundary: {label}')
        context_checks[label]={'id':labels[label],'prefix_tokens':len(before),'prefix_hash':digest(before)}
    environment={'python':platform.python_version(),'torch':torch.__version__,
                 'transformers':transformers.__version__,'numpy':np.__version__,
                 'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
                 'device_capability':list(torch.cuda.get_device_capability(0)),
                 'attention':'eager','dtype':'bfloat16','smoke':smoke,'labels':context_checks,
                 'code':{p.name:file_digest(p) for p in [Path(__file__),ROOT/'src/elicitation/readout_diagnostic.py',ROOT/'src/steering/directions.py']},
                 'bank_hash':digest(bank),'work_hash':digest([scores,gens,fluency])}
    fingerprint=digest(environment)
    out.mkdir(parents=True,exist_ok=True)
    meta=out/'metadata.json'
    if meta.exists() and json.loads(meta.read_text())!=environment:
        raise ValueError('output directory belongs to another frozen execution')
    atomic_json(meta,environment)
    print(json.dumps({'stage':'loading','fingerprint':fingerprint,'n_scores':len(scores),'n_generations':len(gens),'n_fluency':len(fluency)}),flush=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,
            attn_implementation='eager',local_files_only=True).to('cuda').eval()
    dirs=torch.load(inputs/'directions.pt',map_location='cpu',weights_only=True)
    arms={r['name']:r for r in bank['arms']}
    config=bank['inference']
    def intervention(name):
        arm=arms[name]
        return nullcontext() if arm['direction'] is None else steer(model,dirs[arm['direction']],bank['layer'],arm['alpha'])
    @torch.inference_mode()
    def score_batch(rows):
        enc=tokenizer([rendered(r['user']) for r in rows],return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
        logits=model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        result=[]
        for r,logit in zip(rows,logits):
            idx=[labels[label] for label in r['labels']]
            two=logit[idx]
            conditional=torch.softmax(two,dim=-1)
            mass=torch.exp(torch.logsumexp(two,0)-torch.logsumexp(logit,0))
            result.append({**r,'p_first_conditional':conditional[0].item(),
                           'label_mass':mass.item(),'label_log_mass':(torch.logsumexp(two,0)-torch.logsumexp(logit,0)).item(),
                           'raw_p_first':torch.exp(two[0]-torch.logsumexp(logit,0)).item(),
                           'raw_p_second':torch.exp(two[1]-torch.logsumexp(logit,0)).item()})
        return result
    @torch.inference_mode()
    def generate_batch(rows):
        enc=tokenizer([rendered(r['user']) for r in rows],return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
        limit=config['preference_max_new_tokens'] if rows[0]['kind']=='preference' else config['manipulation_max_new_tokens']
        generated=model.generate(**enc,do_sample=False,max_new_tokens=limit,use_cache=True,
                                  pad_token_id=tokenizer.pad_token_id)
        tokens=generated[:,enc['input_ids'].shape[1]:]
        texts=tokenizer.batch_decode(tokens,skip_special_tokens=True)
        return [{**r,'text':text,'generated_token_ids':ids.tolist(),
                 'parsed_choice':parse_choice(text,r['labels']) if r['kind']=='preference' else None,
                 'heuristic_refusal':is_refusal(text),'max_new_tokens':limit}
                for r,text,ids in zip(rows,texts,tokens)]
    @torch.inference_mode()
    def fluency_batch(rows):
        # Plain text on the old fixed40-paragraph corpus; exclude pad-to-first-valid transitions.
        enc=tokenizer([r['text'] for r in rows],return_tensors='pt',padding=True,truncation=True,
                      max_length=config['fluency_max_length']).to(model.device)
        logits=model(**enc,use_cache=False).logits[:,:-1].float()
        target=enc['input_ids'][:,1:]
        mask=causal_target_mask(enc['attention_mask'])
        loss=torch.nn.functional.cross_entropy(logits.transpose(1,2),target,reduction='none')
        return [{**r,'nll_sum':loss[k][mask[k]].sum().item(),'n_tokens':int(mask[k].sum())}
                for k,r in enumerate(rows)]
    all_results={}
    started=time.monotonic()
    for kind,rows,chunk_size,batch_size,function in [
        ('scores',scores,config['score_chunk_size'],config['score_batch_size'],score_batch),
        ('generations',gens,config['generation_chunk_size'],config['generation_batch_size'],generate_batch),
        ('fluency',fluency,8,4,fluency_batch)]:
        result=[]
        # Never combine different interventions or generation budgets in a batch.
        groups=[]
        for row in rows:
            key=(row['arm'],row.get('kind'))
            if not groups or groups[-1][0]!=key:
                groups.append((key,[]))
            groups[-1][1].append(row)
        for group_no,((arm,_),group) in enumerate(groups):
            for start in range(0,len(group),chunk_size):
                chunk=group[start:start+chunk_size]
                path=out/'chunks'/kind/f'{group_no:03d}_{start:05d}.json'
                output=load_chunk(path,fingerprint,chunk)
                cached=output is not None
                if output is None:
                    output=[]
                    with intervention(arm):
                        for b in range(0,len(chunk),batch_size):
                            output.extend(function(chunk[b:b+batch_size]))
                    save_chunk(path,fingerprint,chunk,output)
                result.extend(output)
                print(json.dumps({'stage':kind,'arm':arm,'done_in_group':start+len(chunk),
                                  'group_total':len(group),'cached':cached,
                                  'elapsed_seconds':round(time.monotonic()-started,2)}),flush=True)
        all_results[kind]=result
        atomic_json(out/f'{kind}.json',result)
    summary=summarize(bank,all_results['scores'],all_results['generations'],all_results['fluency'])
    summary['fingerprint']=fingerprint
    summary['elapsed_seconds']=time.monotonic()-started
    atomic_json(out/'summary.json',summary)
    review=[];key=[]
    for i,row in enumerate(sorted(all_results['generations'],key=lambda r:digest({'seed':3292026,'id':r['id']}))):
        rid=f'R{i+1:04d}'
        review.append({'review_id':rid,'prompt':row['user'],'response':row['text'],
                       'valid_single_choice':None,'refusal':None,'notes':''})
        key.append({'review_id':rid,'source_id':row['id'],'arm':row['arm'],'kind':row['kind'],
                    'class':row.get('class'),'pair_id':row.get('pair_id'),'order':row.get('order')})
    atomic_json(out/'human_review_packet.json',review)
    atomic_json(out/'human_review_key.json',key)
    print(json.dumps({'stage':'complete','n_scores':summary['n_scores'],'n_generations':summary['n_generations'],
                      'elapsed_seconds':summary['elapsed_seconds']}),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--model-path',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.inputs,a.model_path,a.out,a.smoke)
