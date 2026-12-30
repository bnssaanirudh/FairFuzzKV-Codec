"""Export public numerical evidence from authorized P1A–G archives.

Usage: python release_numeric.py --input-dir DIR --out DIR
No raw prompts, answers, generated text, token IDs, or error messages are released.
"""
import argparse, collections, hashlib, json, zipfile
from pathlib import Path
P=argparse.ArgumentParser()
P.add_argument('--input-dir',required=True);P.add_argument('--out',required=True)
a=P.parse_args(); root=Path(a.input_dir); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
patterns={'A':'V3_P1A*.zip','B':'V3_P1B*.zip','C':'P1C_asymmetric*.zip','D':'P1Final_D*zip','E':'P1E_systems*.zip','F':'P1F_layerwise*.zip','G':'P1Final_D*zip'}
spec={
'A':['paired_results.jsonl','regional_probes.jsonl','interventions.jsonl'],
'B':['allocation_results.jsonl','regional_probes.jsonl','exact_allocator_checks.jsonl'],
'C':['c_calibration.jsonl','c_evaluation.jsonl'],
'D':['P1D/results.jsonl'],
'E':['systems.jsonl'],'F':['systems.jsonl'],'G':['P1G/calibration.jsonl','P1G/systems.jsonl']}
labels={'id','model','revision','case','case_id','task','script','codec','condition','benchmark','policy','status','stage','mode'}
numeric={'group','variant','fragmentation','context_tokens','target_context','depth','retrieval_length','retrieval_position','length','rep','seed','decode_tokens','needle_position','bits','block','unit','action','budget','blocks','correct','native_correct','nll','native_nll','nll_reference','nll_tokens','nll_regret','regret','kv_mse','mse','first_logit_mse','first_token_kl','mean_intervention_mse','physical_bytes','intervention_bytes','bytes','bpe','serialized','encode_s','decode_s','dense_replay_s','peak_allocated_bytes','incremental_peak_bytes','greedy_surrogate','exact_surrogate','surrogate_gap','exact_bytes','greedy_bytes','cap_bytes','f1','intervention_nll','prefill_ms','encode_ms','plan_ms','ttft_ms','first_forward_ms','median_itl_ms','p95_itl_ms','decode_tokens_per_s','peak_prefill_bytes','peak_decode_bytes','peak_total_bytes','peak_reserved_growth_bytes','persistent_allocated_delta','end_allocated_delta','baseline_allocated_bytes','gpu_payload_bytes','suffix_bytes','decode_ms'}
numeric_arrays={'features','spans','choice_nll'}
def num(v):return v is None or isinstance(v,(int,float,bool))
def nums(v):return num(v) or isinstance(v,list) and all(nums(x) for x in v)
def safeplan(p):
    return nums(p) or isinstance(p,list) and all(isinstance(x,list) and len(x)==2 and isinstance(x[0],int) and x[1] in {'raw','scalar','axis','outlier'} for x in p)
def digest(b):return hashlib.sha256(b).hexdigest()
manifest={}
for phase,members in spec.items():
 paths=list(root.rglob(patterns[phase])); assert len(paths)==1,(phase,paths)
 source=paths[0]
 dst=out/f'P1{phase}_numeric_records.zip'; report={}
 with zipfile.ZipFile(source) as zin, zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as zout:
  assert zin.testzip() is None
  for member in members:
   records=[json.loads(s) for s in zin.read(member).splitlines()]
   assert len({r['id'] for r in records})==len(records)
   safe=[]
   for r in records:
    row={}
    for k,v in r.items():
     if k in labels and (v is None or isinstance(v,str) and len(v)<=180):row[k]=v
     elif k in numeric and num(v):row[k]=v
     elif k in numeric_arrays and nums(v):row[k]=v
     elif k=='plan' and safeplan(v):row[k]=v
    assert 'id' in row
    safe.append(row)
   payload=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in safe).encode()
   name=member.split('/')[-1]
   zout.writestr(name,payload)
   report[name]={'rows':len(safe),'status':dict(collections.Counter(r.get('status','ok') for r in safe)),'sha256':digest(payload),'fields':sorted(set().union(*(r.keys() for r in safe)))}
 with zipfile.ZipFile(dst) as z:
  assert z.testzip() is None
  assert all(digest(z.read(k))==v['sha256'] for k,v in report.items())
 manifest[phase]={'source_archive':source.name,'source_sha256':digest(source.read_bytes()),'release_archive':dst.name,'release_sha256':digest(dst.read_bytes()),'members':report}
(out/'numeric_release_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print([(k,sum(x['rows'] for x in v['members'].values())) for k,v in manifest.items()])
print('Total',sum(x['rows'] for v in manifest.values() for x in v['members'].values()),'records including failed/unsupported and 48 solver checks')
