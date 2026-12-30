"""Verify P1H evidence and independently summarize paired outcomes; CPU only."""
import argparse, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--out',default='p1h_audit');a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.archive) as z:
    assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
    j=lambda n:json.loads(z.read(n))
    checks=j('checksums.json')
    assert set(checks)==set(z.namelist())-{'checksums.json'}
    assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in checks.items())
    cfg=j('config.json');manifest=j('case_manifest.json')
    manifest_rows=pd.DataFrame(manifest['cases'])
    assert manifest_rows.case.is_unique and manifest_rows.question_hash.is_unique
    assert set(manifest_rows.task)==set(cfg['tasks'])
    assert (manifest_rows.groupby(['task','split']).size().unstack().loc[:,['cal','test']]==[cfg['n_cal'],cfg['n_test']]).all().all()
    assert manifest['revision']==cfg['data_revision']
    t=pd.DataFrame(json.loads(x) for x in z.read('test.jsonl').splitlines())
    c=pd.DataFrame(json.loads(x) for x in z.read('calibration.jsonl').splitlines())
    for data,split,methods in [(t,'test',cfg['methods']),(c,'cal',['native']+list(cfg['candidates']))]:
        expected={(model,row.case,method) for model in cfg['models'] for row in manifest_rows[manifest_rows.split==split].itertuples() for method in methods}
        actual=set(zip(data.model,data.case,data.method))
        assert data.id.is_unique and len(data)==len(actual)==len(expected) and actual==expected
        assert data.status.eq('ok').all() and data.split.eq(split).all()
        assert data.revision.eq(data.model.map(cfg['models'])).all()
        assert data.task.eq(data.case.map(manifest_rows.set_index('case').task)).all()
        assert data.f1.between(0,1).all() and data.em.isin([0,1]).all()
        assert data.allocated_prefill_delta_bytes.gt(0).all()
    parity={}
    for model in cfg['models']:
        safe=model.replace('/','_')
        r=j('parity_'+safe+'.json');assert r['passed'] and len(r['steps'])==4 and all(s['finite'] and s['top1_agreement'] and s['centered_rmse']<=.01 for s in r['steps']);parity[model]=r['passed']
        base=c[(c.model==model)&(c.method=='native')].set_index('case')
        eligible=[]
        for m in cfg['candidates']:
            x=c[(c.model==model)&(c.method==m)].set_index('case')
            ratio=float((x.allocated_prefill_delta_bytes/base.allocated_prefill_delta_bytes).median())
            if ratio<=cfg['cal_mem_ratio']:eligible.append([float(x.f1.mean()),ratio,m])
        selected=sorted(eligible,key=lambda x:(-x[0],x[1],x[2]))[0][2]
        rec=j('calibration_selection_'+safe+'.json')
        assert rec['selected']==selected
        assert t[(t.model==model)&(t.method=='upstream_cal_selected')].selected.eq(selected).all()
    assert j('upstream_import.json')['passed']
    ready=j('readiness.json')
    assert ready['missing_test']==ready['missing_cal']==0 and ready['recorded_test']==len(t) and ready['recorded_cal']==len(c)
    supplied=pd.read_csv(z.open('paired_f1.csv'))
    supplied_matches=pd.read_csv(z.open('observed_memory_pairs.csv'))
    runtime=j('runtime.json')
keys=['model','task','case'];fair=t[t.method=='fair_frozen65']
rows=[];matched=[];rng=np.random.default_rng(cfg['seed'])
for method in cfg['methods']:
    s=t[t.method==method]
    r={'method':method,'n':len(s),'mean_f1':s.f1.mean(),'em_correct':int(s.em.sum()),'mean_alloc_mib':s.allocated_prefill_delta_bytes.mean()/2**20,'median_alloc_mib':s.allocated_prefill_delta_bytes.median()/2**20,'median_peak_mib':s.peak_incremental_bytes.median()/2**20,'median_ttft_s':s.ttft_s.median(),'median_decode_tps':s.decode_toks_s.median(),'decode_valid_n':int(s.decode_toks_s.notna().sum())}
    if method!='fair_frozen65':
        x=fair.merge(s,on=keys,suffixes=('_fair','_comp'),validate='one_to_one')
        delta=x.f1_fair-x.f1_comp
        r.update(fair_minus_method_f1_pp=100*delta.mean(),fair_median_alloc_reduction=1-(x.allocated_prefill_delta_bytes_fair/x.allocated_prefill_delta_bytes_comp).median(),fair_median_peak_reduction=1-(x.peak_incremental_bytes_fair/x.peak_incremental_bytes_comp).median())
        q=supplied[(supplied.model=='POOLED')&(supplied.comparator==method)].iloc[0];assert np.isclose(q.delta_pp,r['fair_minus_method_f1_pp']);r.update(receipt_ci_low_pp=q.low_pp,receipt_ci_high_pp=q.high_pp)
        if method.startswith('upstream'):
            gap=(x.allocated_prefill_delta_bytes_fair-x.allocated_prefill_delta_bytes_comp).abs()/x.allocated_prefill_delta_bytes_comp
            for tol in [.05,.10,.15,.20]:
                y=x[gap<=tol];matched.append({'comparator':method,'tolerance':tol,'n':len(y),'fair_mean_f1':y.f1_fair.mean(),'comp_mean_f1':y.f1_comp.mean(),'delta_pp':100*(y.f1_fair-y.f1_comp).mean()})
            assert (gap<=cfg['mem_match_tol']).sum()==supplied_matches[(supplied_matches.comparator==method)&supplied_matches.matched].shape[0]
    rows.append(r)
pd.DataFrame(rows).to_csv(out/'p1h_summary.csv',index=False)
pd.DataFrame(matched).to_csv(out/'p1h_match_sensitivity.csv',index=False)
t.groupby(['model','task','method']).agg(n=('f1','size'),mean_f1=('f1','mean'),em_correct=('em','sum'),median_alloc=('allocated_prefill_delta_bytes','median'),median_decode=('decode_toks_s','median')).reset_index().to_csv(out/'p1h_model_task.csv',index=False)
receipt={'archive_sha256':hashlib.sha256(Path(a.archive).read_bytes()).hexdigest(),'sha256_members_verified':len(checks),'test_ok':len(t),'calibration_ok':len(c),'unique_test_cases':int((manifest_rows.split=='test').sum()),'unique_calibration_cases':int((manifest_rows.split=='cal').sum()),'parity':parity,'calibration_selection_verified':True,'matched_counts_recomputed':True,'pooled_f1_deltas_recomputed':True,'truncated_native_prompts':int(t[t.method=='native'].truncated.sum()),'runtime':runtime,'limitations':ready['limitations']+['Only 36 distinct test questions reused across 3 models; 108 model-case pairs.','Baseline parity checks are native vs FairFuzzKV raw16, not upstream quantized equivalence.','No rerun of GPU inference; audit of supplied receipts.','Bootstrap intervals read from original receipt; pooled differences independently recomputed.']}
(out/'p1h_audit_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2));print(pd.DataFrame(rows).to_string(index=False))
