"""Reproduce the post-hoc CPU sensitivity analysis from the published numeric archives."""
from pathlib import Path
import argparse, zipfile, json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--input-dir',default='.',type=Path);p.add_argument('--out',default='sensitivity_results.csv',type=Path);a=p.parse_args()
def records(phase,member):
    with zipfile.ZipFile(a.input_dir/f'P1{phase}_numeric_records.zip') as z:
        return pd.DataFrame(json.loads(x) for x in z.read(member).splitlines())
d=records('D','results.jsonl')
w=d[(d.status=='ok')&d.correct.notna()].pivot(index=['model','task','case'],columns='condition',values='correct').reset_index()
assert len(w)==718
w['delta']=w.K8V4-w.K4V8
results=[]
for m in sorted(w.model.unique()):
    x=w[w.model!=m]
    results.append(dict(test='leave_one_model_out',subset=m,n=len(x),fair_correct=int(x.K8V4.sum()),reference_correct=int(x.K4V8.sum()),delta_pp=100*x.delta.mean(),reference='axis_K4V8'))
for task,x in w.groupby('task'):
    results.append(dict(test='task',subset=task,n=len(x),fair_correct=int(x.K8V4.sum()),reference_correct=int(x.K4V8.sum()),delta_pp=100*x.delta.mean(),reference='axis_K4V8'))
g=records('G','systems.jsonl')
keys=['model','length','seed','rep']
f=g[(g.status=='ok')&(g.condition=='stream_mixed65')];h=g[(g.status=='ok')&(g.condition=='hqq4g16')]
m=f.merge(h,on=keys,suffixes=('_fair','_ref'))
m=m[m.persistent_allocated_delta_ref>0].copy()
m['gap']=(m.persistent_allocated_delta_fair-m.persistent_allocated_delta_ref).abs()/m.persistent_allocated_delta_fair
assert len(m)==48
for tol in [.02,.05,.075,.1]:
    x=m[m.gap<=tol]
    results.append(dict(test='memory_match_tolerance',subset=str(tol),n=len(x),fair_correct=int(x.correct_fair.sum()),reference_correct=int(x.correct_ref.sum()),delta_pp=100*(x.correct_fair-x.correct_ref).mean(),reference='hqq4g16'))
pd.DataFrame(results).to_csv(a.out,index=False)
print(pd.DataFrame(results).to_string(index=False))
