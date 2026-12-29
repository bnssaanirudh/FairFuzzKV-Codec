"""Reproduce the additional directed pair comparisons from D_numeric_cases.csv."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('numeric_csv');p.add_argument('out_csv');a=p.parse_args()
d=pd.read_csv(a.numeric_csv)
w=d[d.correct.notna()].pivot(index=['model','task','case'],columns='condition',values='correct').reset_index()
rates=d.pivot(index=['model','task','case'],columns='condition',values='bpe')
assert len(w)==718
assert np.array_equal(rates.K8V4.to_numpy(),rates.K4V8.to_numpy())
rng=np.random.default_rng(20261229);rows=[]
for treatment,ref in [('K8V4','K4V8'),('regret_tied_layers@6.5','K8V4'),('regret_tied_layers@6.5','uniform_scalar@6.5')]:
 z=w.assign(delta=w[treatment]-w[ref]);g=z.groupby(['task','case']).delta.agg(['sum','count']);s=np.zeros(10000);n=s.copy()
 for _,t in g.groupby(level=0):
  arr=t[['sum','count']].to_numpy();idx=rng.integers(0,len(arr),(10000,len(arr)));s+=arr[idx,0].sum(axis=1);n+=arr[idx,1].sum(axis=1)
 lo,hi=np.quantile(s/n,[.025,.975])*100
 rows.append(dict(treatment=treatment,reference=ref,n=len(z),case_clusters=len(g),treatment_success=int(z[treatment].sum()),ref_success=int(z[ref].sum()),delta_pp=z.delta.mean()*100,ci_low_pp=lo,ci_high_pp=hi,gain=int(sum(z.delta==1)),loss=int(sum(z.delta==-1)),treatment_mean_bpe_all_supported=rates[treatment].mean(),ref_mean_bpe_all_supported=rates[ref].mean(),casewise_equal_rate=bool(np.array_equal(rates[treatment].to_numpy(),rates[ref].to_numpy()))))
pd.DataFrame(rows).to_csv(a.out_csv,index=False)
