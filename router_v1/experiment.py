"""Run prepare/train first, then evaluate frozen artifacts in a separate command."""
import argparse, hashlib, json, math, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .core import FEATURE_NAMES,decode_prompt,feature_vector,prompt_key,fit_tree,predict

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/router_v1'
MODELS=['mistralai/mixtral-8x7b-chat','gpt-3.5-turbo-1106','gpt-4-1106-preview']
SHORT=['Mixtral','GPT-3.5','GPT-4']
LAMBDAS=[0.,.05,.10,.20,.40]
SEED=42

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def source_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'router_v1').glob('*.py'))}

def allocate_splits(tasks):
    rng=np.random.default_rng(SEED);split=np.full(len(tasks),'',dtype='<U10')
    for task in sorted(set(tasks)):
        idx=np.flatnonzero(tasks==task);rng.shuffle(idx);n=len(idx)
        if n<3:raise ValueError(f'Task too small for all three splits: {task}')
        nv=max(1,int(round(.2*n)));nt=max(1,int(round(.2*n)))
        if nv+nt>=n: nv=nt=1
        split[idx[:n-nv-nt]]='train';split[idx[n-nv-nt:n-nt]]='validation';split[idx[n-nt:]]='test'
    return split

def arrays_metrics(q,c,lam,ref):
    return {'quality':float(q.mean()),'cost_usd':float(c.mean()),
            'cost_per_1000_usd':float(c.mean()*1000),'reward':float((q-lam*c/ref).mean())}

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'frozen.json').exists():raise RuntimeError('Frozen run exists; do not overwrite it silently')
    sys.path.insert(0,str(ROOT/'data/routerbench'))
    from inspect_data import load
    d=load();raw_n=len(d)
    text=d.prompt.map(decode_prompt); keys=text.map(prompt_key)
    duplicate=keys.duplicated(keep='first')
    d=d.loc[~duplicate].copy();text=text.loc[~duplicate];keys=keys.loc[~duplicate]
    q=d[MODELS].apply(pd.to_numeric,errors='raise').to_numpy(dtype=float)
    c=d[[m+'|total_cost' for m in MODELS]].to_numpy(dtype=float)
    assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
    assert np.isfinite(c).all() and (c>0).all()
    x=np.array([feature_vector(t) for t in text],dtype=float)
    tasks=d.eval_name.to_numpy(dtype=str);splits=allocate_splits(tasks)
    ids=d.sample_id.to_numpy(dtype=str);keys=keys.to_numpy(dtype=str)
    assert len(set(ids))==len(ids) and len(set(keys))==len(keys)
    manifest=pd.DataFrame({'sample_id':ids,'prompt_sha256':keys,'task':tasks,'split':splits})
    manifest.to_csv(OUT/'split_manifest.csv',index=False)
    for split in ['train','validation','test']:
        idx=splits==split
        np.savez_compressed(OUT/(split+'.npz'),x=x[idx],q=q[idx],c=c[idx],tasks=tasks[idx],ids=ids[idx])
    audit={'raw_rows':raw_n,'removed_normalized_duplicate_rows':int(duplicate.sum()),'retained_rows':len(d),
           'split_sizes':{s:int((splits==s).sum()) for s in set(splits)},'task_count':len(set(tasks)),
           'invalid_quality_or_cost':0,'features':FEATURE_NAMES,
           'training_feature_summary':pd.DataFrame(x[splits=='train'],columns=FEATURE_NAMES).describe().to_dict(),
           'group_overlap':0,'grouping':'NFKC and whitespace-normalized exact prompt deduplication; no semantic-near-duplicate guarantee',
           'source_url':'https://huggingface.co/datasets/withmartian/routerbench',
           'source_sha256':sha(ROOT/'data/routerbench/routerbench_0shot.pkl')}
    write_json(OUT/'data_audit.json',audit)
    print(json.dumps(audit,indent=2))

def train():
    if (OUT/'frozen.json').exists():raise RuntimeError('Frozen run exists')
    tr=np.load(OUT/'train.npz');va=np.load(OUT/'validation.npz')
    x,q,c=tr['x'],tr['q'],tr['c'];ref=float(c[:,2].mean());minimum=math.ceil(.05*len(x))
    candidates=[]
    for j in range(2):
        candidates.extend((j,float(t)) for t in np.unique(np.quantile(x[:,j],[.25,.5,.75])))
    for j in [2,3]:
        if len(np.unique(x[:,j]))>1:candidates.append((j,.5))
    frozen={'models':MODELS,'short_names':SHORT,'features':FEATURE_NAMES,'lambdas':LAMBDAS,'seed':SEED,
            'max_depth':2,'min_leaf':minimum,'reference_cost_usd':ref,'candidates':candidates,
            'policies':{},'source_hashes':source_hashes(),'manifest_sha256':sha(OUT/'split_manifest.csv'),
            'data_hashes':{s:sha(OUT/(s+'.npz')) for s in ['train','validation','test']},
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
            'test_outcomes_used_in_training':False}
    validation=[];headroom=[]
    for lam in LAMBDAS:
        r=q-lam*c/ref;key=str(lam);models={}
        for depth in [0,1,2]:
            t=time.perf_counter();tree=fit_tree(x,r,candidates,depth,minimum)
            tree['runtime_seconds']=time.perf_counter()-t;models[f'OPT_depth{depth}']=tree
            pred=predict(tree,x)
            assert np.isclose(r[np.arange(len(x)),pred].sum(),tree['score'])
        assert models['OPT_depth2']['score']+1e-8>=models['OPT_depth1']['score']>=models['OPT_depth0']['score']-1e-8
        t=time.perf_counter();tree=fit_tree(x,r,candidates,2,minimum,greedy=True)
        tree['runtime_seconds']=time.perf_counter()-t;models['Greedy_depth2']=tree
        assert models['OPT_depth2']['score']>=tree['score']-1e-8
        best_fixed=int(r.mean(axis=0).argmax())
        assert models['OPT_depth0']['model']==best_fixed
        vpred=predict(models['OPT_depth2'],va['x']);weights=np.bincount(vpred,minlength=3)/len(vpred)
        frozen['policies'][key]={'trees':models,'best_fixed_training':best_fixed,'random_weights_validation':weights.tolist()}
        headroom.append({'lambda':lam,'best_fixed':SHORT[best_fixed],
                         'best_fixed_reward':float(r.mean(axis=0).max()),'oracle_reward':float(r.max(axis=1).mean()),
                         'headroom':float(r.max(axis=1).mean()-r.mean(axis=0).max())})
        for name,node in models.items():
            a=predict(node,va['x']);ix=np.arange(len(a))
            validation.append({'lambda':lam,'method':name,**arrays_metrics(va['q'][ix,a],va['c'][ix,a],lam,ref),
                               'depth':node['depth'],'leaves':node['leaves']})
        for j,name in enumerate(SHORT):
            validation.append({'lambda':lam,'method':'Always_'+name,**arrays_metrics(va['q'][:,j],va['c'][:,j],lam,ref)})
        validation.append({'lambda':lam,'method':'Random_mixture',**arrays_metrics(va['q']@weights,va['c']@weights,lam,ref)})
    pd.DataFrame(validation).to_csv(OUT/'validation_metrics.csv',index=False)
    pd.DataFrame(headroom).to_csv(OUT/'training_headroom.csv',index=False)
    write_json(OUT/'frozen.json',frozen)
    print('Policies frozen; no test metrics computed.')
    print(pd.DataFrame(validation).round(6).to_string(index=False))
    print('TRAINING HEADROOM\n',pd.DataFrame(headroom).round(6).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train']);args=parser.parse_args()
    {'prepare':prepare,'train':train}[args.stage]()
