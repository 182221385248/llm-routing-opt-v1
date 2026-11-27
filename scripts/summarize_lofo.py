from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Summarize a completed focused LOFO run.')
parser.add_argument('--input',type=Path,default=ROOT/'output/lofo_reproduction')
args=parser.parse_args()
out=args.input.resolve()
record=json.loads((out/'run_record.json').read_text())
new=pd.read_csv(out/'new_runs.csv');old=pd.read_csv(ROOT/'results/router_v3/leave_one_family_out.csv')
x=pd.concat([new,old[old['lambda']==.1]],ignore_index=True)
x.to_csv(out/'combined_results.csv',index=False)
fams=['ARC','HellaSwag','MBPP','MMLU','Other','Winogrande'];ls=[.05,.1,.2]
p=x.pivot(index='held_out_family',columns=['method','lambda'],values='reward')
delta=(p['OPT (features + embeddings)']-p['Best fixed model (train)']).reindex(fams)[ls]
delta.to_csv(out/'embedding_opt_reward_differences.csv')
surface=(p['OPT (prompt features only)']-p['Best fixed model (train)']).reindex(fams)[ls];surface.to_csv(out/'surface_opt_reward_differences.csv')
new['reward_reconstructed']=new.quality-new['lambda']*new.cost_per_1000_usd/1000/new.c_ref
assert np.max(np.abs(new.reward-new.reward_reconstructed))<1e-6
fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,l in zip(axs,ls):
 v=delta[l].values;ax.barh(fams,v,color=['#8A1538' if z<0 else '#58798B' for z in v]);ax.axvline(0,color='#333333',linewidth=.8);ax.set_xlim(-.27,.14);ax.set_title(f'λ = {l:g}');ax.grid(axis='x',alpha=.2);ax.set_xlabel('OPT reward − best fixed reward')
axs[0].invert_yaxis();fig.suptitle('Held-out-family sensitivity: embedding-enabled OPT',fontsize=14);fig.tight_layout();fig.savefig(out/'transfer_sensitivity.png',dpi=200);plt.close(fig)
lines=['UNSEEN-FAMILY LAMBDA SENSITIVITY','', 'Protocol: unchanged original leave-one-family-out procedure. Hold out all rows of one family as test. Use the original training and validation partitions from all other families. Exclude other families\' original test rows. Fit action selection, PCA, models and leaf-size selection without the held-out family. Evaluate five original methods; no cascade extension.', '', 'Coverage: newly evaluated lambda=0.05 and reran lambda=0.2. The original CSV already contained lambda=0.1 and 0.2. Reproduced the 24 lambda=0.2 rows for both OPT variants, best fixed and classifier within 1e-6. Regress-and-compare is checked separately and any discrepancy is disclosed in run_record.json. No conclusion here relies on that baseline. Original files are unchanged.', '', 'Embedding-enabled OPT reward minus training-selected best fixed:', 'Family | lambda=.05 | lambda=.1 | lambda=.2']
for f in fams:lines.append(f+' | '+' | '.join(f'{delta.loc[f,l]:+.6f}' for l in ls))
lines+=['','Compare methods within the same family and lambda. Do not compare raw reward across different lambda values or fit-specific normalizations. Values are point estimates, without new confidence intervals. Do not select lambda from held-out-family outcomes and then present that same evaluation as external validation.','','See combined_results.csv for quality and reward for all three weights. The new_runs.csv also records costs, overhead and per-fit cost normalization for .05 and .2. The historical .1 file did not contain cost columns; those cells remain blank rather than invented.']
(out/'experiment_summary.txt').write_text('\n'.join(lines)+'\n')
print(delta.to_string(float_format=lambda z:f'{z:+.6f}'));print('reproduction error:',record['reproduction_max_abs_error']);print('runtime:',record['runtime_seconds'])
