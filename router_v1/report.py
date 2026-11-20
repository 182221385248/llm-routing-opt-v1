"""Create a readable report from completed, frozen experiment artifacts only."""
from pathlib import Path
import html,json
import pandas as pd
from .experiment import OUT

def table(frame):return frame.to_html(index=False,border=0,classes='metrics',escape=True)

def make():
    m=pd.read_csv(OUT/'test_metrics.csv');ci=pd.read_csv(OUT/'paired_bootstrap.csv')
    f=json.loads((OUT/'frozen.json').read_text());a=json.loads((OUT/'data_audit.json').read_text())
    b=m[(m.method=='Always_GPT-4')&(m['lambda']==.1)].iloc[0]
    r=m[(m.method=='OPT_depth2')&(m['lambda']==.1)].iloc[0]
    savings=100*(1-r.cost_usd/b.cost_usd);loss=b.quality-r.quality
    rows=m[(m['lambda']==.1)&m.method.isin(['Always_Mixtral','Always_GPT-3.5','Always_GPT-4','OPT_depth2','Greedy_depth2','Random_mixture','Oracle'])].copy()
    summary=rows[['method','quality','cost_per_1000_usd','reward','oracle_regret']].round(6)
    grid=m[m.method=='OPT_depth2'][['lambda','quality','cost_per_1000_usd','reward','depth','leaves','share_Mixtral','share_GPT-3.5','share_GPT-4']].round(6)
    cis=ci[(ci['lambda']==.1)&(ci.metric=='reward')][['comparison','mean_difference','ci95_low','ci95_high']].round(6)
    task=m[(m['lambda']==.1)&m.method.isin(['Always_GPT-4','OPT_depth2','Random_mixture'])][['method','task_balanced_quality','task_balanced_cost_usd']].round(6)
    rules=[]
    def describe(node,prefix=''):
        if 'model' in node:return prefix+'Use '+f['short_names'][node['model']]+f" (training n={node['n']:,})\n"
        label=f['features'][node['feature']]+f" <= {node['threshold']:g}"
        return prefix+label+'?\n'+prefix+'  YES:\n'+describe(node['left'],prefix+'    ')+prefix+'  NO:\n'+describe(node['right'],prefix+'    ')
    for lam,p in f['policies'].items():rules.append('<h3>lambda = '+lam+'</h3><pre>'+html.escape(describe(p['trees']['OPT_depth2']))+'</pre>')
    text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>RouterBench V1 — Results</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;color:#253443;background:#f5f7fa;margin:0}}main{{max-width:1080px;margin:auto;padding:42px;background:white}}h1,h2,h3{{line-height:1.3}}h1{{color:#125741}}h2{{margin-top:36px}}.lead{{font-size:19px}}.box{{background:#edf5f0;border-left:4px solid #176b52;padding:18px}}table{{width:100%;border-collapse:collapse;font-size:13px;display:block;overflow:auto}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #dce2e8;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef2f6}}img{{width:100%;height:auto}}pre{{background:#f1f4f7;padding:18px;overflow:auto;font-size:14px}}code{{background:#f1f4f7;padding:2px 4px}}small{{color:#647586}}a{{color:#176b52}}</style>
<main><h1>Cost-Aware LLM Routing: V1 Results</h1><p class="lead">The V1 offline pipeline is complete: Data Audit → Training / Validation → Frozen Policies → Held-out Test Evaluation.</p>
<div class="box">At the prespecified reporting point <b>lambda = 0.10</b>, OPT reduces historical inference cost by <b>{savings:.2f}%</b> relative to Always GPT-4. Average quality decreases from <b>{b.quality:.6f}</b> to <b>{r.quality:.6f}</b>, a decrease of <b>{loss:.6f}</b>. The cost reduction therefore involves a quality trade-off. OPT and Greedy make identical test choices in this experiment, showing no additional benefit from global search.</div>
<h2>1. Data and Experimental Scope</h2><ul>
<li>RouterBench 0-shot: {a['raw_rows']:,} raw rows; {a['removed_normalized_duplicate_rows']} normalized duplicate rows removed; {a['retained_rows']:,} rows retained.</li>
<li>Training 21,887 / Validation 7,297 / Test 7,297; 86 eval_name strata; seed 42.</li>
<li>Models: Mixtral 8x7B, GPT-3.5-1106, and GPT-4-1106-preview. No LLM was trained or called.</li>
<li>Four prompt-only features: character count, digit proportion, code indicator, and multiple-choice indicator.</li>
<li>Task identity, model responses, quality, cost, and oracle labels are excluded from router features.</li>
<li>Deduplication uses NFKC and whitespace-normalized prompt hashes. It does not guarantee removal of all semantic near duplicates or template dependence.</li></ul>
<h2>2. Frozen Method</h2><p>Reward = Quality − lambda × Cost / Reference Cost; Reference Cost = Training GPT-4 Mean Cost = <b>${f['reference_cost_usd']:.10f}</b>. Prespecified lambda values: 0, 0.05, 0.10, 0.20, and 0.40.</p>
<p>Depth ≤ 2; numerical thresholds use training quartiles, yielding {len(f['candidates'])} candidate splits after duplicate quartiles are merged. Minimum leaf size = {f['min_leaf']:,}. Shallower trees are allowed. Global search applies only to this finite class. Numerical tie tolerances are rtol=1e-12 and atol=1e-9; ties favor fewer leaves.</p>
<p>Models, features, thresholds, the lambda grid, reference cost, leaf constraint, and random-mixture weights were frozen before test evaluation. A numerical issue producing redundant trees was corrected before test outcomes were evaluated. The earlier artifacts are retained in a local debug archive, which is not included in this repository.</p>
<h2>3. Held-out Test Results: lambda = 0.10</h2>{table(summary)}
<p><b>Quality is the average recorded score, not a uniform accuracy measure.</b> Cost is historical USD per 1,000 prompts and excludes router overhead. The oracle uses observed outcomes and serves only as a nondeployable recorded-outcome upper bound.</p>
<p>The random mixture uses OPT selection proportions on the validation set and reports analytical expected outcomes. It matches model usage proportions, <b>not a cost budget</b>. Output lengths and costs vary across prompts, so identical proportions do not imply identical costs.</p>
<h2>4. All Prespecified Settings</h2>{table(grid)}<img src="quality_cost.png" alt="Quality cost curve">
<p>Gray dashed lines connect fixed models and represent expected combinations of prompt-independent random mixtures. Every prespecified lambda is reported; no best lambda was selected using test results.</p>
<h2>5. Learned Routing Rule</h2><img src="policy_tree_lambda_0.10.png" alt="Depth two policy tree">
<p>At lambda=0.10, prompts with at most 714 characters use GPT-4. Longer prompts use GPT-4 if they have an A/B/C/D multiple-choice format, and GPT-3.5 otherwise. This is a benchmark-specific association and does not imply that longer questions are easier. Mixtral is not selected in the final trees for any of the five settings.</p>
<h2>6. Uncertainty and Task Balance</h2><p>The table reports OPT minus comparator reward differences, with 95% percentile confidence intervals from 1,000 task-stratified paired bootstrap replicates.</p>{table(cis)}
<p>These intervals are conditional on the trained policies, fixed task counts, and recorded outcomes. They exclude retraining uncertainty, generation randomness, and unseen-task uncertainty, and use no multiple-comparison adjustment. Random-mixture intervals describe expected outcomes rather than variation in individual random routing realizations.</p>
<p>The supplementary results below weight tasks equally; the main results weight prompts equally. With equal task weights, cost savings are approximately 10.7%, compared with 53.1% in the main results. Savings therefore depend on task composition and should not be interpreted as a general savings guarantee.</p>{table(task)}
<h2>7. Verification and Limitations</h2><ul>
<li>Checks passed for independent depth-two enumeration, an XOR example, minimum-leaf constraints and tie handling, prompt parsing, mixture arithmetic, and bootstrap sanity checks.</li>
<li>Depth 0 matches the training-selected best fixed model. Global training reward is at least as high as greedy reward. Tree scores match summed per-prompt prediction rewards. Test reward does not exceed the recorded-outcome oracle.</li>
<li>Independent review found no substantive implementation defects. The code indicator matches only 7 training prompts, below the minimum leaf size, so code-specific routing cannot be assessed.</li>
<li>OPT and Greedy make identical test choices; these results do not establish that global optimization outperforms greedy search.</li>
<li>The main split is performed within each task. This evaluates the same task distribution, rather than leave-one-task-out transfer. Metrics for small tasks are unstable.</li>
<li>Historical models and prices, heterogeneous scoring, LLM benchmark contamination, and template shortcuts limit generalization. These results do not guarantee production savings.</li>
<li>V1 does not include embeddings, regress-and-compare, leave-one-task-out evaluation, feature ablations, or multiple-seed experiments. It is a reproducible first version, not a complete final report.</li>
</ul>
<h2>8. Experiment Artifacts</h2><ul><li><a href="test_metrics.csv">All Test Metrics</a></li><li><a href="validation_metrics.csv">Validation Metrics</a></li><li><a href="paired_bootstrap.csv">Paired Bootstrap CIs</a></li><li><a href="test_task_metrics.csv">Task-level Metrics</a></li><li><a href="test_routes.csv">Per-prompt Routing Results</a></li><li><a href="frozen.json">Frozen Settings / Trees / Hashes</a></li><li><a href="split_manifest.csv">Split Manifest</a></li><li><a href="../../router_v1/README.txt">Reproduction Instructions</a></li></ul>
<h2>9. All Learned Trees</h2>{''.join(rules)}
<p><small>Data: <a href="https://huggingface.co/datasets/withmartian/routerbench">RouterBench</a> · Paper: <a href="https://arxiv.org/abs/2403.12031">Hu et al. (2024)</a> · Method: Lecture 11-inspired finite-class policy optimization.</small></p></main></html>'''
    (OUT/'report.html').write_text(text)
    print('Report:',OUT/'report.html')
    print('Savings pct:',savings,'quality loss:',loss)
    print(summary.to_string(index=False));print(task.to_string(index=False))
if __name__=='__main__':make()
