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
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RouterBench V1 — Results</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;color:#253443;background:#f5f7fa;margin:0}}main{{max-width:1080px;margin:auto;padding:42px;background:white}}h1,h2,h3{{line-height:1.3}}h1{{color:#125741}}h2{{margin-top:36px}}.lead{{font-size:19px}}.box{{background:#edf5f0;border-left:4px solid #176b52;padding:18px}}table{{width:100%;border-collapse:collapse;font-size:13px;display:block;overflow:auto}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #dce2e8;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef2f6}}img{{width:100%;height:auto}}pre{{background:#f1f4f7;padding:18px;overflow:auto;font-size:14px}}code{{background:#f1f4f7;padding:2px 4px}}small{{color:#647586}}a{{color:#176b52}}</style>
<main><h1>Cost-Aware LLM Routing: V1 Results</h1><p class="lead">第一版 Offline Pipeline 已完成：Data Audit → Training / Validation → Frozen Policies → Held-out Test Evaluation。</p>
<div class="box">预先指定的展示点 <b>lambda = 0.10</b>：与 Always GPT-4 相比，OPT 的 Historical Inference Cost 降低 <b>{savings:.2f}%</b>，Average Quality Score 从 <b>{b.quality:.6f}</b> 降至 <b>{r.quality:.6f}</b>，下降 <b>{loss:.6f}</b>。这不是“Quality 完全不下降”。本次 OPT 与 Greedy 的 Test Choices 完全相同，未体现 Global Search 的额外收益。</div>
<h2>1. Data 与实验范围</h2><ul>
<li>RouterBench 0-shot: {a['raw_rows']:,} rows；移除 {a['removed_normalized_duplicate_rows']} 条 normalized duplicate rows；保留 {a['retained_rows']:,} 条。</li>
<li>Training 21,887 / Validation 7,297 / Test 7,297；86 个 eval_name strata；Seed 42。</li>
<li>Models: Mixtral 8x7B、GPT-3.5-1106、GPT-4-1106-preview；未训练或调用任何 LLM。</li>
<li>四个 Prompt-only Features: Character Count、Digit Proportion、Code Indicator、Multiple-choice Indicator。</li>
<li>Task Identity、Model Responses、Quality、Cost 和 Oracle Label 均未作为 Router Features。</li>
<li>去重基于 NFKC + whitespace-normalized prompt hash；没有保证去除所有 Semantic Near Duplicates 或 Template Dependence。</li></ul>
<h2>2. 固定 Method</h2><p>Reward = Quality − lambda × Cost / Reference Cost；Reference Cost = Training GPT-4 Mean Cost = <b>${f['reference_cost_usd']:.10f}</b>。全部预设 lambda: 0、0.05、0.10、0.20、0.40。</p>
<p>Depth ≤ 2；Numerical Thresholds 使用 Training Quartiles；重复 Quantiles 合并后共 {len(f['candidates'])} 个 Candidate Splits；Minimum Leaf Size = {f['min_leaf']:,}。允许更浅 Tree。Global Search 仅对这个有限 Class 成立，Numerical Tie Tolerance 为 rtol=1e-12、atol=1e-9；Ties 优先更少 Leaves。</p>
<p>Test Evaluation 前已固定 Models、Features、Thresholds、lambda Grid、Reference Cost、Leaf Constraint 和 Random Mixture Weights。期间仅修复了浮点误差导致的冗余 Tree，修复前结果保存在 pretest_debug_archive；Test Outcomes 当时尚未评价。</p>
<h2>3. Held-out Test Results: lambda = 0.10</h2>{table(summary)}
<p><b>Quality 是 Average Recorded Score，不是统一的 Accuracy。</b> Cost 为 Historical USD per 1,000 prompts，不含 Router 自身 Overhead。Oracle 使用真实 Outcomes，仅是不可部署的 Recorded-outcome Upper Bound。</p>
<p>Random Mixture 使用 OPT 在 Validation Set 上的 Selection Proportions，并计算 Analytical Expected Outcomes。它匹配的是 Model 使用比例，<b>不是 Cost Budget</b>；不同 Prompts 的 Output Length 和 Cost 不同，因此相同比例不保证相同 Cost。</p>
<h2>4. 全部预设 Settings</h2>{table(grid)}<img src="quality_cost.png" alt="Quality cost curve">
<p>灰色虚线连接 Fixed Models，表示 Prompt-independent Random Mixtures 的期望组合。每个 lambda 都报告，没有根据 Test 结果挑选一个最好的 lambda。</p>
<h2>5. 学到的 Routing Rule</h2><img src="policy_tree_lambda_0.10.png" alt="Depth two policy tree">
<p>lambda=0.10 的规则：Prompt Length ≤714 Characters 时使用 GPT-4；更长时，具有 A/B/C/D Multiple-choice Format 则使用 GPT-4，否则使用 GPT-3.5。该规则是 Benchmark-specific Association，不能解释为“长问题更简单”。Mixtral 在本次五个 Settings 的最终 Trees 中均未被选中。</p>
<h2>6. 不确定性与 Task Balance</h2><p>下表为 OPT 减去 Comparator 的 Reward Difference，使用 1,000 次 Task-stratified Paired Bootstrap 的 95% Percentile CI。</p>{table(cis)}
<p>CI 以固定训练后的 Policies、固定 Task Counts 和 Recorded Outcomes 为条件；不包含重新 Training 的不确定性、Generation Randomness 或 Unseen-task Uncertainty，未做 Multiple-comparison Adjustment。Random Mixture 的 CI 描述其 Expected Outcomes，不是某一次随机调用的波动。</p>
<p>每个 Task 等权重的补充结果如下（主表按 Prompt 等权重）：按这种权重计算，Cost Savings 约为 10.7%，明显低于主结果的 53.1%。因此 Savings 对 Task Composition 敏感，不能把主结果解释成通用 Savings 承诺。</p>{table(task)}
<h2>7. 验证与局限</h2><ul>
<li>通过独立 Depth-two Enumeration、XOR Example、Minimum Leaf / Tie Handling、Prompt Parsing、Mixture Arithmetic 和 Bootstrap Sanity Checks。</li>
<li>Depth 0 等于 Training-selected Best Fixed Model；Global Training Reward 不低于 Greedy；Tree Score 与逐条 Prediction Reward Sum 一致；Test Reward 不超过 Recorded-outcome Oracle。</li>
<li>Independent Review 未发现实质性实现缺陷。Code Indicator 只命中 7 条 Training Prompts，低于 Minimum Leaf Size，无法评估 Code-specific Routing。</li>
<li>OPT 与 Greedy Test Choices 相同，不能声称 Global Optimization 优于 Greedy。</li>
<li>主 Split 在每个 Task 内进行；这是 Same-task-distribution Evaluation，不是 Leave-one-task-out Transfer。小 Task 的 Metrics 很不稳定。</li>
<li>Historical Models / Prices、异质 Scoring、LLM Benchmark Contamination 和 Template Shortcuts 限制外推；不能承诺真实 Production Savings。</li>
<li>V1 未做 Embeddings、Regress-and-compare、Leave-one-task-out、Feature Ablations 或多 Seed 实验；它是可复现的第一版，不是完整 Final Report。</li>
</ul>
<h2>8. 完整文件</h2><ul><li><a href="test_metrics.csv">全部 Test Metrics</a></li><li><a href="validation_metrics.csv">Validation Metrics</a></li><li><a href="paired_bootstrap.csv">Paired Bootstrap CIs</a></li><li><a href="test_task_metrics.csv">Task-level Metrics</a></li><li><a href="test_routes.csv">逐 Prompt Routing Results</a></li><li><a href="frozen.json">Frozen Settings / Trees / Hashes</a></li><li><a href="split_manifest.csv">Split Manifest</a></li><li><a href="../../router_v1/README.txt">Reproduction Instructions</a></li></ul>
<h2>9. 所有 Learned Trees</h2>{''.join(rules)}
<p><small>Data: <a href="https://huggingface.co/datasets/withmartian/routerbench">RouterBench</a> · Paper: <a href="https://arxiv.org/abs/2403.12031">Hu et al. (2024)</a> · Method: Lecture 11-inspired finite-class policy optimization.</small></p></main></html>'''
    (OUT/'report.html').write_text(text)
    print('Report:',OUT/'report.html')
    print('Savings pct:',savings,'quality loss:',loss)
    print(summary.to_string(index=False));print(task.to_string(index=False))
if __name__=='__main__':make()
