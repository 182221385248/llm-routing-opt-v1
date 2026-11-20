"""Evaluate only frozen policies; no refitting or hyperparameter selection here."""
import itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from .core import predict,FEATURE_NAMES
from .experiment import ROOT,OUT,sha,write_json,arrays_metrics

def outcome_vectors(q,c,actions=None,weights=None):
    if (actions is None)==(weights is None):raise ValueError('Specify actions OR weights')
    if weights is not None:
        weights=np.asarray(weights)
        if (weights<0).any() or not np.isclose(weights.sum(),1):raise ValueError('Invalid weights')
        return q@weights,c@weights
    idx=np.arange(len(q));return q[idx,actions],c[idx,actions]

def paired_intervals(differences,tasks,reps=1000,seed=20261120):
    """Task-stratified prompt bootstrap conditional on frozen training and task counts."""
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(tasks==t) for t in sorted(set(tasks))]
    boot=np.empty((reps,differences.shape[1]))
    for b in range(reps):
        idx=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        boot[b]=differences[idx].mean(axis=0)
    return np.quantile(boot,[.025,.975],axis=0)

def draw_tree(tree,names,path):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5.2));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(-.1,1.1)
    short_features=['Prompt characters','Digit proportion','Code indicator','Multiple-choice indicator']
    def visit(node,x,y,dx):
        if 'model' in node:
            text=f"{names[node['model']]}\nTraining n = {node['n']:,}";color='#dceee3'
        else:
            text=f"{short_features[node['feature']]}\n<= {node['threshold']:g}?";color='#e3eaf7'
        ax.text(x,y,text,ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.65',fc=color,ec='#526477'),zorder=3)
        if 'left' in node:
            for child,nx,label in [(node['left'],x-dx,'Yes'),(node['right'],x+dx,'No')]:
                ny=y-.4;ax.plot([x,nx],[y-.07,ny+.07],color='#67788a',zorder=1)
                ax.text((x+nx)/2,(y+ny)/2+.04,label,ha='center',fontsize=10)
                visit(child,nx,ny,dx/2)
    visit(tree,.5,.95,.26)
    ax.set_title('Frozen policy tree | lambda = 0.10\nThresholds and leaf actions learned on training data',fontsize=14,pad=12)
    fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)

def charts(metrics,frozen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,6))
    fixed=metrics[(metrics['lambda']==0)&metrics.method.str.startswith('Always_')]
    for a,b in itertools.combinations(fixed.itertuples(),2):
        ax.plot([a.cost_per_1000_usd,b.cost_per_1000_usd],[a.quality,b.quality],ls=':',color='#aab1bd',lw=1)
    ax.scatter(fixed.cost_per_1000_usd,fixed.quality,s=90,color='#66717e',marker='s',label='Fixed models',zorder=4)
    for row in fixed.itertuples():
        ax.annotate(row.method.replace('Always_',''),(row.cost_per_1000_usd,row.quality),xytext=(7,7),textcoords='offset points')
    for name,color,marker,label in [('OPT_depth2','#176b52','o','Optimal policy tree'),('Random_mixture','#a4527a','x','Validation-matched random mixture')]:
        sub=metrics[metrics.method==name].sort_values('lambda')
        ax.plot(sub.cost_per_1000_usd,sub.quality,color=color,marker=marker,label=label,lw=1.5)
    opt=metrics[metrics.method=='OPT_depth2']
    for (cost,quality),g in opt.groupby(['cost_per_1000_usd','quality']):
        label='lambda = '+', '.join(f'{v:g}' for v in g['lambda'])
        ax.annotate(label,(cost,quality),xytext=(5,-18),textcoords='offset points',fontsize=9,color='#176b52')
    ax.set(xlabel='Historical inference cost (USD per 1,000 prompts)',ylabel='Average recorded quality score',
           title='RouterBench V1 | held-out test prompts\nFixed models, optimized routing, and prompt-independent mixtures')
    ax.grid(alpha=.16);ax.margins(x=.12,y=.18);ax.legend(loc='lower right');fig.tight_layout()
    fig.savefig(OUT/'quality_cost.png',dpi=170);fig.savefig(OUT/'quality_cost.pdf');plt.close(fig)
    draw_tree(frozen['policies']['0.1']['trees']['OPT_depth2'],frozen['short_names'],OUT/'policy_tree_lambda_0.10.png')

def evaluate():
    if (OUT/'test_metrics.csv').exists():raise RuntimeError('Final evaluation exists; do not overwrite silently')
    frozen=json.loads((OUT/'frozen.json').read_text())
    for path,digest in frozen['source_hashes'].items():assert sha(ROOT/path)==digest, f'Changed training source: {path}'
    assert sha(OUT/'split_manifest.csv')==frozen['manifest_sha256']
    for split,digest in frozen['data_hashes'].items():assert sha(OUT/(split+'.npz'))==digest
    te=np.load(OUT/'test.npz');x,q,c,tasks=te['x'],te['q'],te['c'],te['tasks'];ref=frozen['reference_cost_usd']
    n=len(x);rows=[];bytask=[];routes=[];diffs=[];diffmeta=[];all_greedy_equal=True
    for lam in frozen['lambdas']:
        policy=frozen['policies'][str(lam)];reward=q-lam*c/ref;oracle=reward.max(axis=1)
        records={};actions_map={}
        for name,tree in policy['trees'].items():
            actions_map[name]=predict(tree,x)
        for j,name in enumerate(frozen['short_names']):actions_map['Always_'+name]=np.full(n,j,dtype=int)
        actions_map['Oracle']=reward.argmax(axis=1)
        for name,a in actions_map.items():records[name]=outcome_vectors(q,c,actions=a)
        weights=policy['random_weights_validation'];records['Random_mixture']=outcome_vectors(q,c,weights=weights)
        all_greedy_equal &= bool(np.array_equal(actions_map['OPT_depth2'],actions_map['Greedy_depth2']))
        for name,(quality,cost) in records.items():
            val=quality-lam*cost/ref
            assert np.all(val<=oracle+1e-10)
            row={'lambda':lam,'method':name,'n':n,**arrays_metrics(quality,cost,lam,ref),'oracle_regret':float((oracle-val).mean())}
            if name in policy['trees']:
                node=policy['trees'][name];row.update(depth=node['depth'],leaves=node['leaves'],fit_seconds=node['runtime_seconds'])
            freq=np.bincount(actions_map[name],minlength=3)/n if name in actions_map else np.array(weights)
            row.update({f'share_{short}':float(p) for short,p in zip(frozen['short_names'],freq)})
            task_results=[]
            for task in sorted(set(tasks)):
                mask=tasks==task;tm=arrays_metrics(quality[mask],cost[mask],lam,ref)
                bytask.append({'lambda':lam,'method':name,'task':task,'n':int(mask.sum()),**tm});task_results.append(tm)
            row['task_balanced_quality']=float(np.mean([t['quality'] for t in task_results]))
            row['task_balanced_cost_usd']=float(np.mean([t['cost_usd'] for t in task_results]))
            rows.append(row)
        a=actions_map['OPT_depth2']
        for i in range(n):routes.append({'sample_id':te['ids'][i],'lambda':lam,'model':frozen['short_names'][a[i]],'quality':q[i,a[i]],'cost_usd':c[i,a[i]]})
        optq,optc=records['OPT_depth2'];optv=optq-lam*optc/ref
        best='Always_'+frozen['short_names'][policy['best_fixed_training']]
        for comparator in [best,'Random_mixture','Greedy_depth2']:
            bq,bc=records[comparator]
            for metric,diff in [('quality',optq-bq),('cost_usd',optc-bc),('reward',optv-(bq-lam*bc/ref))]:
                diffmeta.append({'lambda':lam,'comparison':'OPT_depth2 minus '+comparator,'metric':metric,'mean_difference':float(diff.mean())});diffs.append(diff)
    ci=paired_intervals(np.column_stack(diffs),tasks)
    for j,m in enumerate(diffmeta):m.update(ci95_low=float(ci[0,j]),ci95_high=float(ci[1,j]))
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'test_metrics.csv',index=False)
    pd.DataFrame(bytask).to_csv(OUT/'test_task_metrics.csv',index=False)
    pd.DataFrame(routes).to_csv(OUT/'test_routes.csv',index=False)
    pd.DataFrame(diffmeta).to_csv(OUT/'paired_bootstrap.csv',index=False)
    write_json(OUT/'evaluation_record.json',{'frozen_sha256':sha(OUT/'frozen.json'),'evaluation_source_sha256':sha(Path(__file__)),
       'test_n':n,'bootstrap_replicates':1000,'bootstrap_seed':20261120,
       'ci_scope':'95% percentile intervals, paired/task-stratified; fixed trained policies and task counts; no multiplicity adjustment',
       'all_greedy_and_opt_test_actions_equal':all_greedy_equal,'no_test_selection':True})
    charts(metrics,frozen)
    print(metrics[metrics.method.isin(['OPT_depth2','Always_Mixtral','Always_GPT-3.5','Always_GPT-4','Random_mixture'])][['lambda','method','quality','cost_per_1000_usd','reward','oracle_regret']].round(6).to_string(index=False))
    print('PAIRED REWARD INTERVALS\n',pd.DataFrame(diffmeta).query("metric == 'reward'").round(6).to_string(index=False))
    print('Greedy/OPT identical test actions:',all_greedy_equal)

if __name__=='__main__':
    from pathlib import Path
    evaluate()
