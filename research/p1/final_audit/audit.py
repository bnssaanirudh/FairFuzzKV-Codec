"""CPU audit; usage: python audit.py --input-dir DIR --out DIR
DIR contains original six ZIP archives (A,B,C,E,F,D/G). No GPU required.
"""
import argparse, glob, hashlib, json, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.input_dir); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
patterns=dict(A='V3_P1A*.zip',B='V3_P1B*.zip',C='P1C_asymmetric*.zip',E='P1E_systems*.zip',F='P1F_layerwise*.zip',DG='P1Final_D*zip')
zs={}; receipts={}
for phase,pat in patterns.items():
    paths=list(root.rglob(pat)); assert len(paths)==1,(phase,paths)
    path=paths[0];z=zipfile.ZipFile(path);zs[phase]=z;assert z.testzip() is None
    manifest=json.loads(z.read('checksums.json'))
    for k,v in manifest.items(): assert hashlib.sha256(z.read(k)).hexdigest()==v,(phase,k)
    receipts[phase]=dict(archive=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checked_members=len(manifest),crc='pass')
def read(phase,name):
    data=[json.loads(s) for s in zs[phase].read(name).splitlines()]; d=pd.DataFrame(data)
    assert d.id.is_unique,(phase,name)
    return d
spec={'A':[('A','paired_results.jsonl'),('A','regional_probes.jsonl'),('A','interventions.jsonl')],
'B':[('B','allocation_results.jsonl'),('B','regional_probes.jsonl')],
'C':[('C','c_evaluation.jsonl'),('C','c_calibration.jsonl')],
'D':[('DG','P1D/results.jsonl')],'E':[('E','systems.jsonl')],'F':[('F','systems.jsonl')],'G':[('DG','P1G/systems.jsonl')]}
coverage=[]; datasets={}
for phase,files in spec.items():
    for key,name in files:
        d=read(key,name);datasets[phase,name]=d
        counts=Counter(d.status.fillna('ok')) if 'status' in d else {'ok':len(d)}
        coverage.append(dict(phase=phase,table=name,records=len(d),**counts))
cv=pd.DataFrame(coverage).fillna(0);cv.to_csv(out/'coverage.csv',index=False)
assert int(cv.ok.sum())==20247
cal=read('DG','P1G/calibration.jsonl');solver=read('B','exact_allocator_checks.jsonl')
assert len(cal)==576
cv=pd.concat([cv,pd.DataFrame([dict(phase="G",table="P1G/calibration.jsonl",records=len(cal),ok=len(cal),unsupported_context=0,unavailable=0)])],ignore_index=True);cv.to_csv(out/"coverage.csv",index=False)
assert int(cv.ok.sum())==20823
receipts["additional_diagnostics"]={'G_calibration':len(cal),'B_solver_checks':len(solver)}
(out/'integrity.json').write_text(json.dumps(receipts,indent=2))
d=datasets['D','P1D/results.jsonl'];dv=d[d.status=='ok'].copy()
assert dv.groupby(['model','case']).condition.nunique().eq(14).all()
graded=dv[dv.correct.notna()].copy()
base='native';mixed='regret_tied_layers@6.5';uniform='uniform_scalar@6.5'
wide=graded.pivot(index=['model','task','case'],columns='condition',values='correct').reset_index()
rng=np.random.default_rng(20261229)
def paired(x,cond,ref='native',cluster='case'):
    x=x.dropna(subset=[ref,cond]); aa=x[ref].astype(int);bb=x[cond].astype(int);delta=bb-aa
    loss=int(((aa==1)&(bb==0)).sum());gain=int(((aa==0)&(bb==1)).sum())
    # Case-cluster bootstrap, stratified by task; share draws across model rows
    groups=x.assign(delta=delta).groupby(['task',cluster]).delta.agg(['sum','count'])
    sums=np.zeros(10000); counts=np.zeros(10000)
    for _,g in groups.groupby(level=0):
        arr=g[['sum','count']].to_numpy(); idx=rng.integers(0,len(arr),(10000,len(arr)))
        sums+=arr[idx,0].sum(axis=1);counts+=arr[idx,1].sum(axis=1)
    lo,hi=np.quantile(sums/counts,[.025,.975])
    return dict(n=len(x),native_correct=int(aa.sum()),condition_correct=int(bb.sum()),native_accuracy=aa.mean(),condition_accuracy=bb.mean(),delta_pp=100*delta.mean(),ci_low_pp=lo*100,ci_high_pp=hi*100,loss=loss,gain=gain,retained=int(((aa==1)&(bb==1)).sum()),retention=(int(((aa==1)&(bb==1)).sum())/aa.sum() if aa.sum() else np.nan),clusters=len(groups),mcnemar_p=binomtest(min(loss,gain),loss+gain,.5).pvalue if loss+gain else 1.)
rows=[]
for (m,t),x in wide.groupby(['model','task']):
    for cond in [mixed,uniform,'K8V4','K4V8']:
        rows.append(dict(model=m,task=t,condition=cond,**paired(x,cond)))
for m,x in wide.groupby('model'):
    for cond in [mixed,uniform,'K8V4','K4V8']:
        rows.append(dict(model=m,task='ALL',condition=cond,**paired(x,cond)))
for cond in [mixed,uniform,'K8V4','K4V8']:
    r=paired(wide,cond);r['mcnemar_p']=np.nan # cross-model repeated prompts
    rows.append(dict(model='POOLED',task='ALL',condition=cond,**r))
pairs=pd.DataFrame(rows)
# Holm within 16 model-level descriptive model-level comparisons
mask=(pairs.task=='ALL')&(pairs.model!='POOLED'); ix=pairs[mask].mcnemar_p.sort_values().index
pairs['holm_model_family_p']=np.nan
pairs.loc[ix,'holm_model_family_p']=np.minimum(1,np.maximum.accumulate(pairs.loc[ix,'mcnemar_p'].to_numpy()*np.arange(len(ix),0,-1)))
pairs.to_csv(out/'D_paired_accuracy.csv',index=False)
# Per-task rate and token-weighted conditional perplexity
def agg(x):
    w=x.dropna(subset=['nll','nll_tokens'])
    return pd.Series(dict(n=len(x),graded=x.correct.notna().sum(),accuracy=x.correct.mean(),mean_bpe=x.bpe.mean(),conditional_ppl=np.exp((w.nll*w.nll_tokens).sum()/w.nll_tokens.sum()) if w.nll_tokens.sum() else np.nan))
dsummary=dv.groupby(['model','task','condition']).apply(agg,include_groups=False).reset_index();dsummary.to_csv(out/'D_task_summary.csv',index=False)
# publish numeric case outcomes only, excluding predictions, input data, references, token IDs
dv[['model','task','case','condition','correct','nll','nll_tokens','bpe','bytes']].to_csv(out/'D_numeric_cases.csv',index=False)
systems=[]
for phase in 'EFG':
    name='P1G/systems.jsonl' if phase=='G' else 'systems.jsonl'
    s=datasets[phase,name];s=s[s.status=='ok'].copy()
    if 'stage' not in s:s['stage']='device'
    metrics=['correct','persistent_allocated_delta','peak_total_bytes','decode_tokens_per_s','ttft_ms','median_itl_ms','gpu_payload_bytes']
    metrics=[m for m in metrics if m in s]
    keys=['model','stage','length','condition']
    v=s.groupby(keys)[metrics].median().reset_index();v['n']=s.groupby(keys).size().to_numpy()
    v['accuracy']=s.groupby(keys).correct.mean().to_numpy();v['phase']=phase;systems.append(v)
    keys2=['model','stage','length','rep','condition']+(['seed'] if 'seed' in s else [])
    s[keys2+metrics].to_csv(out/f'{phase}_numeric_cases.csv',index=False)
sys=pd.concat(systems,ignore_index=True);sys.to_csv(out/'systems_medians.csv',index=False)
h=pd.read_csv(zs['DG'].open('P1G/all_hqq_memory_pairs.csv'))
h=h[(h.competitor=='hqq4g16')&h.matched].copy()
h.to_csv(out/'G_matched_HQQ4g16.csv',index=False)
hsummary=h.groupby(['model','length']).agg(n=('seed','size'),seeds=('seed','nunique'),frozen_success=('fairfuzz_correct','sum'),hqq_success=('competitor_correct','sum'),mean_relative_gap=('rel_gap','mean')).reset_index()
hsummary.to_csv(out/'G_matched_summary.csv',index=False)
# C equal-rate static comparison, actual recorded rows
c=datasets['C','c_evaluation.jsonl']
cstatic=c[(c.status=='ok')&c.policy.isin(['axis_K8V4','axis_K4V8'])].groupby('policy').agg(n=('correct','size'),correct=('correct','sum'),mean_bpe=('bpe','mean')).reset_index();cstatic.to_csv(out/'C_static.csv',index=False)
# figures
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def save(fig,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=240,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def label(m):return {'Qwen/Qwen2.5-1.5B-Instruct':'Qwen 1.5B','Qwen/Qwen2.5-3B-Instruct':'Qwen 3B','HuggingFaceTB/SmolLM2-1.7B-Instruct':'SmolLM2','TinyLlama/TinyLlama-1.1B-Chat-v1.0':'TinyLlama','POOLED':'Pooled'}[m]
x=pairs[(pairs.task=='ALL')&(pairs.condition==mixed)].copy();x['label']=x.model.map(label)
fig,ax=plt.subplots(figsize=(7,3.4));y=np.arange(len(x));ax.errorbar(x.delta_pp,y,xerr=[x.delta_pp-x.ci_low_pp,x.ci_high_pp-x.delta_pp],fmt='o',color='#165a72',capsize=4);ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,x.label);ax.set_xlabel('Accuracy change vs native (percentage points)');ax.set_title('Frozen mixed65: paired case-cluster bootstrap (95% CI)');save(fig,'fig1_paired_accuracy')
fig,ax=plt.subplots(figsize=(7,3.5));q=hsummary.groupby('model')[['frozen_success','hqq_success','n']].sum();y=np.arange(len(q));ax.barh(y-.18,q.frozen_success/q.n,height=.34,label='Frozen mixed65',color='#165a72');ax.barh(y+.18,q.hqq_success/q.n,height=.34,label='HF HQQ4 g16',color='#d2994a');ax.set_yticks(y,[label(m) for m in q.index]);ax.set_xlim(0,1.08);ax.set_xlabel('Retrieval exact success fraction');ax.set_title('P1G: observed allocation matched within 10%');ax.legend(loc='lower right');save(fig,'fig2_matched_hqq')
q=sys[(sys.phase=='G')&(sys.length==15872)&sys.condition.isin(['native','stream_mixed65'])].copy();fig,axs=plt.subplots(1,3,figsize=(10,3.6))
for ax,metric,title in zip(axs,['persistent_allocated_delta','peak_total_bytes','decode_tokens_per_s'],['Persistent allocation (MiB)','Peak incremental (MiB)','Decode tokens/s']):
    piv=q.pivot(index='model',columns='condition',values=metric);piv.index=[label(m) for m in piv.index]
    if 'bytes' in metric or 'allocated' in metric:piv/=2**20
    piv[['native','stream_mixed65']].plot.bar(ax=ax,color=['#8d9aa6','#165a72'],rot=0,legend=False);ax.set_title(title);ax.set_xlabel('')
axs[0].legend(['Native','Stream mixed65'],fontsize=8);fig.suptitle('Near-16K prefixes: memory relief and throughput cost');save(fig,'fig3_long_context_tradeoff')
print(cv.to_string(index=False));print(pairs[(pairs.task=='ALL')&(pairs.condition==mixed)].to_string(index=False));print(hsummary.to_string(index=False));print(cstatic.to_string(index=False))
