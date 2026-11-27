import sys, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
SRC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC))
from router_v3.data import load, subset
from router_v3.run import Split, route_all
import argparse
parser=argparse.ArgumentParser(description='Rerun LOFO at lambda .05 and .2 without replacing archived results.')
parser.add_argument('--output', type=Path, default=SRC/'output/lofo_reproduction')
args=parser.parse_args()
OUT=args.output.resolve()
OUT.mkdir(parents=True,exist_ok=True)
if any(OUT.iterdir()):
    raise SystemExit('Output directory must be empty. Choose a new --output path.')
start=time.time()
inputs=[SRC/'data/routerbench/routerbench_v3_export.npz', SRC/'results/router_v1/split_manifest.csv', SRC/'results/router_v3/leave_one_family_out.csv', *sorted((SRC/'router_v3').glob('*.py'))]
hashes={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
all_d=load();d=subset(all_d,all_d['binary'] & all_d['complete']);assert len(d['q'])==28578
rows=[];setups=[]
methods=['OPT (features + embeddings)','OPT (prompt features only)','Best fixed model (train)','Regress-and-compare (HAIM-style)','RouteLLM-style classifier']
for fam in sorted(set(d['family'])):
 held=d['family']==fam
 dd=dict(d);dd['v1']=np.where(held,'test',np.where(d['v1']=='test','excluded',d['v1']))
 S=Split(dd,'v1')
 assert set(S.te['family'])=={fam}
 assert fam not in S.tr['family'] and fam not in S.va['family']
 assert not set(S.tr['sample_id']) & set(S.te['sample_id'])
 print('Prepared',fam,len(S.tr['q']),len(S.va['q']),len(S.te['q']),flush=True)
 for lam in [.05,.2]:
  pol,info,_=route_all(S,lam)
  for name in methods:
   a,rc=pol[name][1],pol[name][3];ii=np.arange(len(a));q=S.te['qa'][ii,a];c=S.te['ca'][ii,a]+rc;r=q-lam*c/S.ref
   rows.append(dict(held_out_family=fam,n_eval=len(a),lambda_value=lam,method=name,quality=float(q.mean()),cost_per_1000_usd=float(1000*c.mean()),router_cost_per_1000_usd=float(1000*rc.mean()),reward=float(r.mean()),c_ref=float(S.ref)))
  setups.append(dict(family=fam,lambda_value=lam,n_train=len(S.tr['q']),n_validation=len(S.va['q']),n_test=len(S.te['q']),actions=S.names,best_fixed=info['best_fixed'],opt_leaf=info['opt_leaf'],opt_uses_embedding=bool(info['opt_uses_embedding']),opt_tree=info['opt_tree'],surface_tree=info['opt4_tree']))
  pd.DataFrame(rows).rename(columns={'lambda_value':'lambda'}).to_csv(OUT/'new_runs.csv',index=False)
  (OUT/'setups.json').write_text(json.dumps(setups,indent=2))
  print('Finished',fam,lam,'elapsed',round(time.time()-start,1),flush=True)
old=pd.read_csv(SRC/'results/router_v3/leave_one_family_out.csv');new=pd.DataFrame(rows).rename(columns={'lambda_value':'lambda'})
check=new[new['lambda']==.2].merge(old[old['lambda']==.2],on=['held_out_family','lambda','method'],suffixes=('_new','_old'),validate='one_to_one')
assert len(check)==30
errors={c:float((check[c+'_new']-check[c+'_old']).abs().max()) for c in ['quality','reward']}
check.to_csv(OUT/'lambda02_reproduction_check.csv',index=False)
verified=check[check.method!='Regress-and-compare (HAIM-style)']
verified_errors={c:float((verified[c+'_new']-verified[c+'_old']).abs().max()) for c in ['quality','reward']}
assert max(verified_errors.values())<1e-6,verified_errors
assert all(hashlib.sha256((SRC/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
(OUT/'run_record.json').write_text(json.dumps(dict(status='complete',lambdas=[.05,.2],rows=len(new),runtime_seconds=time.time()-start,reproduction_max_abs_error=errors,verified_methods_max_abs_error=verified_errors,baseline_reproduction_warning=(max(errors.values())>=1e-6),source_hashes=hashes,python=platform.python_version()),indent=2))
print('COMPLETE: verified OPT/fixed/classifier errors',verified_errors,flush=True)
if max(errors.values())>=1e-6:
    print('WARNING: regress-and-compare differs from historical results; do not use it to claim reproduction.',flush=True)
