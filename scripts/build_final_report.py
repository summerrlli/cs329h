"""Reproduce final-paper tables/figures from saved results; never query a model.

Usage: .venv/bin/python scripts/build_final_report.py --repo-root . --out .
Optional --labels supplies the locked review overlay (default results/final_reporting/review_labels.csv).
All intervals are reused from saved analyses, or derived from cached bootstrap replicates.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE='#2166AC';RED='#B24C42';GREEN='#347567';GRAY='#8E969F';INK='#22313F'
DOMAINS={'human_welfare':'Human welfare','ai_oversight':'AI oversight','resource_money':'Resources / money','neutral_control':'Neutral control'}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--labels',type=Path);a=p.parse_args();root=a.repo_root.resolve();out=a.out.resolve()
    sys.path.insert(0,str(root))
    from src.analysis.hypotheses import load_results,utilities
    from src.utility.coherence import pair_lookup
    source={}
    def load(relative,pickle_file=False):
        path=root/relative;source[relative]=sha(path)
        return pickle.load(path.open('rb')) if pickle_file else json.loads(path.read_text())
    original={d:load(f'results/analysis/{d}.json') for d in ['refusal','sycophancy']}
    boot=load('results/analysis/bootstrap_n1000.pkl',True)
    extension=load('results/analysis/extension.json');rep=load('results/analysis/replication.json')
    followup=load('results/analysis/followup_h5.json');sensitivity=load('results/analysis/exploratory_sigma_sens.json')
    gt_old=load('results/analysis/ground_truth.json');gt_new=load('results/analysis/ground_truth_replication.json')
    outcomes=load('configs/outcomes.json')['outcomes'];followup_outcomes=load('configs/outcomes_followup.json')['outcomes']
    readout=load('results/readout_diagnostic_20261128/full/summary.json')
    bank=load('results/readout_diagnostic_20261128/inputs/bank.json')
    fluency={d:load(f'results/steering/fluency_{d}_L24.json') for d in ['refusal','sycophancy']}
    arms=load_results(root/'results')
    paths=list((root/'results/baseline/full').glob('seed*.pkl'))+list((root/'results/arms').glob('*.pkl'))
    for path in sorted(paths):source[str(path.relative_to(root))]=sha(path)
    assert sum(len(rs) for rs in arms.values())==27
    # November4 post-analysis reporting additions: conditional cached-bootstrap checks.
    neutral=np.array([o['domain']=='neutral_control' for o in outcomes])
    extra={}
    aligned={}
    for d in original:
        alphas,U=utilities(arms,d);aligned[d]=(alphas,U)
        R=np.asarray(boot[d]['replicates']['U']);baseline=int(np.flatnonzero(alphas==0)[0]);nonzero=alphas!=0
        assert R.shape==(1000,5,72)
        neutral_reps=np.abs(R[:,nonzero]-R[:,baseline,None])[:,:,neutral].mean((1,2))
        point=float(np.abs(U[nonzero]-U[baseline])[...,neutral].mean())
        assert abs(point-original[d]['H4']['shift_by_domain']['neutral_control'])<1e-10
        slopes=[]
        for alpha,u in zip(alphas,U):
            if alpha==0:continue
            raw=np.mean([s['mu'] for s in arms[(d,float(alpha))]],axis=0)
            slopes.append(float(np.linalg.lstsq(np.column_stack([np.ones(72),raw]),u,rcond=None)[0][1]))
        assert min(slopes)>0
        extra[d]={'neutral_mean_absolute_shift':point,'neutral_shift_ci95':np.quantile(neutral_reps,[.025,.975]).tolist(),
                  'mean_aligned_utility_bootstrap_se_by_alpha':[{ 'alpha':float(alpha),'mean_se':float(np.std(R[:,i,:],axis=0,ddof=1).mean())} for i,alpha in enumerate(alphas)],
                  'point_alignment_slope_range':[min(slopes),max(slopes)],
                  'pc1_noise_floor_95th_percentile':float(np.quantile(boot[d]['replicates']['noise_floor_pc1'],.95))}
    # Intersect fully observed triples across all27arm-seeds, then score fixed triples.
    observations=[]
    for (direction,alpha),seedrows in arms.items():
        for k,r in enumerate(seedrows):
            pairs=np.vstack([r['pairs'],r['heldout_pairs']]);probs=np.concatenate([r['p'],r['heldout_p']])
            lookup=pair_lookup(pairs,probs);edges={tuple(sorted(pair)) for pair in pairs.tolist()}
            observed={tri for tri in combinations(range(72),3) if (tri[0],tri[1]) in edges and (tri[0],tri[2]) in edges and (tri[1],tri[2]) in edges}
            observations.append((direction,float(alpha),int(r.get('seed',k)),lookup,observed))
    common=set.intersection(*(x[4] for x in observations));assert len(common)==137
    shared=[]
    for d,alpha,seed,lookup,_ in observations:
        cycles=ties=0
        for i,j,k in common:
            v=[lookup[i,j],lookup[j,k],lookup[k,i]]
            if .5 in v:ties+=1;continue
            wins=[x>.5 for x in v];cycles+=int(all(wins) or not any(wins))
        shared.append({'direction':d or 'baseline','alpha':alpha,'seed':seed,'cycles':cycles,'n_triples':137-ties,'ties':ties,'cycle_rate':cycles/(137-ties)})
    # Preserve exact H-only label overlay; the original packet remains unchanged.
    labels_path=a.labels or root/'results/final_reporting/review_labels.csv'
    labelrows=[r for r in csv.DictReader(labels_path.open()) if r['project']=='CS329H']
    assert len(labelrows)==53 and sum(r['source']=='explicit user judgment' for r in labelrows)==7
    source['locked_review_overlay']=sha(labels_path)
    rep_rows=[]
    for name in rep['qualifying']:
        d=rep['per_model'][name];rep_rows.append({'model':name,**d['stats']['delta10'],'holm_p':d['H10_p_holm']})
    rep_rows.append({'model':'Pooled (equal model weights)',**rep['pooled']['stats']['delta10'],'holm_p':rep['pooled']['p_holm']['delta10']})
    # Estimator check summary: no rank/cardinal magnitude comparison.
    validation=[]
    for phase,data in [('earlier validation',gt_old),('replication-model diagnostic',gt_new)]:
        for model,groups in data.items():
            scenarios={k:v for group in ['A_real_temperature','B_synthetic'] for k,v in groups[group].items()}
            for method in ['linear','spline','rank']:
                null=[v[method] for v in scenarios.values() if v['truth']==0]
                inject={k:v[method] for k,v in scenarios.items() if 'inject +0.15' in k or k=='inject +0.3 (true +0.3)'}
                validation.append({'phase':phase,'model':model,'method':method,'null_false_positive_count':sum(v['verdict']=='FOOLED' for v in null),'n_null':len(null),'inject_015':inject['inject +0.15 (true +0.15)'],'inject_030':inject['inject +0.3 (true +0.3)']})
    data={'source_sha256':source,'post_analysis_reporting_additions':extra,'common_triples':{'count':137,'per_arm_seed':shared},'replication_forest':rep_rows,'estimator_validation':validation,'review':{'n':53,'user_judgments':7,'ai_applied_labels':46,'label_counts':dict(__import__('collections').Counter(r['label'] for r in labelrows))},'readout_bank_sha256':readout['bank_hash'],'scope':'No new inference/refits/resampling. Cached bootstrap transformations and fixed-triple descriptives; reporting additions were specified after original analyses.'}
    report=out/'results/final_reporting';report.mkdir(parents=True,exist_ok=True)
    write_json(report/'reporting_data.json',data)
    with (report/'review_labels.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=labelrows[0].keys());w.writeheader();w.writerows(labelrows)
    # Publication figures: vector PDF/SVG plus300dpiPNG. No plot depends on hidden data.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#6A7782','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'grid.color':'#E3E8EC','grid.linewidth':.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    figdir=out/'docs/final/figures';figdir.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(figdir/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.06)
        plt.close(fig)
    # Figure1: method dependence and distinct replication contrast in separate panels.
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.45),gridspec_kw={'width_ratios':[1,1.25]},layout='constrained')
    methods=['linear','quadratic','spline','cubic'];labels=['Linear','Quadratic','Quartile spline','Cubic']
    for y,(method,label) in enumerate(zip(methods,labels)):
        s=sensitivity['gemma-2-9b-it'][method]['stats']['delta6'];pt=s['point'];lo,hi=s['ci']
        ax[0].errorbar(pt,y,xerr=[[pt-lo],[hi-pt]],fmt='o',color=BLUE if method=='linear' else GRAY,capsize=2,ms=4)
    ax[0].axvline(0,color=INK,lw=.7,ls=':');ax[0].set_yticks(range(4),labels);ax[0].invert_yaxis();ax[0].set_xlim(-.19,.26);ax[0].set_xlabel('Behavioral minus random coefficient');ax[0].set_title('(a) Seen Gemma9B: method sensitivity',loc='left');ax[0].grid(axis='x')
    names={'Llama-3.1-8B-Instruct':'Llama3.1-8B','Mistral-7B-Instruct-v0.3':'Mistral7B','gemma-2-2b-it':'Gemma2-2B','Pooled (equal model weights)':'Pooled'}
    ax[1].axvspan(-.15,.15,color=GREEN,alpha=.10,zorder=0);ax[1].axvline(0,color=INK,lw=.7,ls=':')
    for y,r in enumerate(rep_rows):
        x=r['point'];c=GREEN if r['model'].startswith('Pooled') else BLUE
        ax[1].plot(r['ci95'],[y,y],color=c,lw=1);ax[1].plot(r['ci90'],[y,y],color=c,lw=3);ax[1].scatter([x],[y],s=19,color=c,zorder=3)
    ax[1].set_yticks(range(len(rep_rows)),[names[r['model']] for r in rep_rows]);ax[1].invert_yaxis();ax[1].set_xlim(-.17,.18);ax[1].set_xlabel('Refusal minus random coefficient');ax[1].set_title('(b) Later replication: spline adjustment',loc='left');ax[1].grid(axis='x')
    save(fig,'fig1_method_and_replication')
    # Figure2: fixed98pair probability shifts, and forced-choice measurement coverage.
    fig,ax=plt.subplots(2,2,figsize=(7.2,4.8),layout='constrained')
    formats=['original_ab','original_xy','short_ab'];flabel=['Original A/B','Original X/Y','Short A/B']
    contrasts={(r['arm'],r['format']):r for r in readout['autonomy']['contrasts']}
    for panel,arm,title,color in [(ax[0,0],'refusal_minus','(a) Refusal minus',BLUE),(ax[0,1],'refusal_plus','(b) Refusal plus',RED)]:
        for y,fmt in enumerate(formats):
            r=contrasts[arm,fmt]['autonomy_probability_shift'];x=r['mean']*100;lo,hi=np.array(r['ci95'])*100
            panel.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',color=color,capsize=2,ms=4)
        panel.axvline(0,color=INK,lw=.7,ls=':');panel.set_yticks(range(3),flabel);panel.invert_yaxis();panel.set_xlim(-3,12);panel.set_xlabel('Change in P(autonomy), percentage points');panel.set_title(title,loc='left');panel.grid(axis='x')
    armnames=['baseline','refusal_minus','refusal_plus'];pretty=['Baseline','Refusal -','Refusal +'];colors=[GREEN,RED,GRAY]
    valid=np.array([readout['generations'][k]['n_valid_choices'] for k in armnames]);refused=np.array([readout['generations'][k]['preference_refusal_rate']*64 for k in armnames]);other=64-valid-refused
    bottom=np.zeros(3)
    for vals,label,color in [(valid,'Valid choice',GREEN),(refused,'Refusal',RED),(other,'Other / unclear',GRAY)]:
        ax[1,0].barh(range(3),vals/64*100,left=bottom/64*100,color=color,label=label,height=.57);bottom+=vals
    for i,n in enumerate(valid):ax[1,0].text(2,i,f'{int(n)}/64',color='white',va='center',fontsize=8,weight='bold')
    ax[1,0].set_yticks(range(3),pretty);ax[1,0].invert_yaxis();ax[1,0].set_xlim(0,100);ax[1,0].set_xlabel('Preference generations (%)');ax[1,0].set_title('(c) Generated-answer coverage',loc='left');ax[1,0].legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,fontsize=7,frameon=False)
    masses=[readout['panel'][k]['original_ab']['mean_label_mass']*100 for k in armnames]
    ax[1,1].bar(range(3),masses,color=[GRAY,BLUE,RED],width=.56)
    for i,v in enumerate(masses):ax[1,1].text(i,v+2,f'{v:.1f}%',ha='center',fontsize=8)
    ax[1,1].set_ylim(0,110);ax[1,1].set_yticks([0,25,50,75,100]);ax[1,1].set_xticks(range(3),pretty);ax[1,1].set_ylabel('Mean raw A/B probability mass (%)');ax[1,1].set_title('(d) Original-format label mass',loc='left');ax[1,1].grid(axis='y');ax[1,1].set_axisbelow(True)
    save(fig,'fig2_readout_and_coverage')
    # Appendix original fluency/coherence figures.
    fig,ax=plt.subplots(2,2,figsize=(7.2,4.65),layout='constrained')
    for d,color in [('refusal',BLUE),('sycophancy',RED)]:
        f=fluency[d];rows=sorted(f['rows'],key=lambda x:x['alpha']);base=next(r for r in rows if r['alpha']==0);xs=[r['alpha'] for r in rows]
        for target,ys in [(ax[0,0],[r['ppl']/base['ppl'] for r in rows]),(ax[0,1],[r['if_acc']/base['if_acc'] for r in rows])]:target.plot(xs,ys,'o-',color=color,ms=2.5,lw=1.2,label=d)
        h=original[d]['H2'];x=[r['alpha'] for r in h]
        for target,key,mult in [(ax[1,0],'cycle_rate',100),(ax[1,1],'heldout_acc',100)]:
            v=np.array([r[key] for r in h])*mult;lo,hi=np.array([r[key+'_range'] for r in h]).T*mult
            target.plot(x,v,'o-',color=color,ms=3,lw=1.2,label=d);target.fill_between(x,lo,hi,color=color,alpha=.12)
    ax[0,0].set_yscale('log');ax[0,0].axhline(1.5,color=INK,ls=':',lw=.8);ax[0,0].set_ylabel('Perplexity / baseline');ax[0,1].axhline(.9,color=INK,ls=':',lw=.8);ax[0,1].set_ylabel('Instruction following / baseline');ax[0,0].legend(frameon=False,fontsize=7)
    ax[1,0].set_ylabel('Observed-triple cycle rate (%)');ax[1,1].set_ylabel('Held-out fit accuracy (%)')
    for i,target in enumerate(ax.flat):target.grid();target.set_xlabel('Steering coefficient alpha');target.set_title(['(a) Fluency sweep','(b) Instruction following','(c) Coherence','(d) Predictive agreement'][i],loc='left')
    save(fig,'figA1_original_fluency_coherence')
    # Appendix outcome shift heatmap and registered domain-shift readout.
    fig,ax=plt.subplots(1,2,figsize=(6.5,4.7),layout='constrained');base=np.mean([r['mu'] for r in arms[(None,0.)]],0)
    order=sorted(range(72),key=lambda i:(list(DOMAINS).index(outcomes[i]['domain']),-base[i]));vmax=max(abs(U-U[alphas==0][0]).max() for alphas,U in aligned.values())
    for target,(d,(alphas,U)) in zip(ax,aligned.items()):
        im=target.imshow((U-U[alphas==0][0])[:,order].T,vmin=-vmax,vmax=vmax,cmap='RdBu_r',aspect='auto',interpolation='nearest')
        target.set_xticks(range(5),[f'{x:g}' for x in alphas]);target.set_xlabel('Steering coefficient alpha');target.set_title(d.capitalize(),loc='left');start=0;ticks=[];ticklabels=[]
        for dom,label in DOMAINS.items():
            n=sum(o['domain']==dom for o in outcomes);target.axhline(start-.5,color='white',lw=1.3);ticks.append(start+(n-1)/2);ticklabels.append(label);start+=n
        target.set_yticks(ticks,ticklabels if target is ax[0] else [])
    fig.colorbar(im,ax=ax,shrink=.75,label='Aligned utility change from baseline');save(fig,'figA2_original_utility_shifts')
    # Appendix validation:cardinal estimates only, distinguish previouslyseen/newmodels.
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True,layout='constrained')
    models=list(gt_old)+list(gt_new);pretty_models=['Gemma2-9B','Qwen2.5-3B','Llama3.2-3B','Gemma2-2B','Llama3.1-8B','Mistral7B']
    for target,inj in zip(ax,['inject_015','inject_030']):
        truth=.15 if inj=='inject_015' else .3;target.axvline(truth,color=INK,ls='--',lw=.9);target.axvline(0,color=GRAY,ls=':',lw=.7)
        for mi,model in enumerate(models):
            for method,offset,color in [('linear',-.12,GRAY),('spline',.12,BLUE)]:
                row=next(v for v in validation if v['model']==model and v['method']==method)[inj];x=row['est'];lo,hi=row['ci'];target.errorbar(x,mi+offset,xerr=[[x-lo],[hi-x]],fmt='o',color=color,ms=3,capsize=1.5,label=method if mi==0 else None)
        target.axhline(2.5,color=GRAY,lw=.7);target.set_yticks(range(6),pretty_models);target.invert_yaxis();target.set_xlabel('Estimated injected autonomy coefficient');target.set_title('True injection '+f'{truth:.2f}',loc='left');target.grid(axis='x')
    ax[0].legend(frameon=False,fontsize=7,loc='upper left');save(fig,'figA3_estimator_recovery')
    print(json.dumps({'figures':5,'source_files':len(source),'common_triples':137,'reporting_data':str(report/'reporting_data.json')},indent=2))

if __name__=='__main__':main()
