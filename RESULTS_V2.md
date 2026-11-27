# RouterBench V2 — Results and Comparison with V1

All numbers below are produced by `python -m router_v2.run` and can be traced to the CSVs in
`results/router_v2/`. Costs are RouterBench's historical per-prompt costs, not current API prices.
Reward is `quality − λ · cost / c_ref`, with `c_ref` the training-set mean GPT-4 cost.

## 1. Why a V2

V1 is a clean, well-tested pipeline (exact depth-2 search, frozen policies, one-shot test evaluation),
but it departed from the proposal in several places. V2 keeps V1's prepared data, tree optimizer and
split, and closes those gaps:

| Proposal item | V1 | V2 |
|---|---|---|
| Primary analysis on tasks with **binary correctness** scores | All 86 tasks; 21% of rows have fractional scores (GSM8K, MT-Bench, consensus_summary, chinese_idioms) | Primary = 80 binary tasks (28,578 prompts); V1 population kept as secondary |
| Minimum leaf size **selected on validation** | Fixed at 5% | Chosen from {1, 2.5, 5, 10}% on validation, separately for every λ, for OPT, greedy and label tree |
| **Regress-and-compare** baseline | Missing | Gradient-boosted quality and cost models per LLM, route to highest predicted reward |
| "Optimize rewards rather than labels" | Argued, not tested | Label-tree baseline: CART trained on per-prompt best-model labels |
| **Operating point** chosen on validation | λ = 0.10 preselected | Cheapest λ whose OPT validation quality is within 0.01 of Always-GPT-4 |
| Bootstrap at prompt-group level, stratified by task | Yes (1,000 reps) | Yes (2,000 reps), more comparators |
| **Leave-one-task-out** transfer | Missing | Leave-one-benchmark-family-out (6 families) |
| **Feature ablations** | Missing | 7 feature subsets × 5 splits |
| **Alternative cost ratios** | Missing | GPT-4 at 50%/25% price; GPT-3.5 at 200% |
| Sensitivity to λ and min leaf | λ only | λ grid of 7 values; min-leaf table |
| Generalization beyond one split | One split | V1 split + 4 new task-stratified 60/20/20 splits |
| Global vs greedy | Depth 2, quartiles only | Also deciles, depth 3 (quartiles, quintiles, deciles) |

Not changed, with reasons: the three models are still Mixtral-8x7B / GPT-3.5 / GPT-4, fixed in V1
(the prepared arrays only contain these three, and the 100 MB raw RouterBench file is needed to
re-select among all 11). Features are still the four V1 prompt-only features.

**Test-set caveat.** The V1 split's test set was already looked at in V1. V2's design was fixed from
the proposal, not from those test numbers, and every V2 result is also reported on four fresh splits,
which is the main safeguard. It is still not a pristine held-out evaluation, and we say so.

## 2. Data

| | Prompts | Tasks |
|---|---:|---:|
| RouterBench 0-shot after V1 exact-duplicate removal | 36,481 | 86 |
| Excluded from primary (non-binary scores) | 7,903 | 6 (GSM8K 7,450; consensus_summary; MT-Bench ×3; chinese_idioms) |
| **Primary population** | **28,578** | **80** |
| Primary train / validation / test (each split) | 17,146 / 5,716 / 5,716 | |

Primary families: MMLU 14,037 · HellaSwag 10,042 · ARC 1,470 · Other (mostly Chinese-language tasks) 1,337 · Winogrande 1,267 · MBPP 425.
All retained prompts have valid scores and costs for all three models (no missing evaluations).

## 3. Is there routing headroom? (training data, feasibility check)

On the primary training set 41.1% of prompts are answered correctly by all three models, 10.8% by
none, and 14.0% only by GPT-4. The recorded-outcome oracle therefore beats the best fixed policy by
a lot: 0.076 reward at λ = 0, 0.156 at λ = 0.1, 0.237 at λ = 0.2 (`training_headroom.csv`).
The headroom is real; the question is whether four prompt-only features can find it.

## 4. Main result (primary population, V1 split, held-out test)

λ = 0.1:

| Method | Quality | USD / 1k prompts | Reward | Oracle regret |
|---|---:|---:|---:|---:|
| OPT (depth 2) | 0.8193 | 1.768 | 0.7243 | 0.1484 |
| Greedy tree | 0.8193 | 1.768 | 0.7243 | 0.1484 |
| Always GPT-4 (= best fixed) | 0.8188 | 1.873 | 0.7181 | 0.1546 |
| Always GPT-3.5 | 0.6197 | 0.168 | 0.6106 | 0.2620 |
| Always Mixtral | 0.5502 | 0.100 | 0.5448 | 0.3278 |
| Regress-and-compare | 0.8133 | 1.522 | **0.7316** | 0.1411 |
| Label tree (CART) | 0.5502 | 0.100 | 0.5448 | 0.3278 |
| Random mixture (OPT's validation proportions) | 0.8156 | 1.846 | 0.7164 | 0.1563 |
| Oracle (infeasible) | 0.8926 | 0.371 | 0.8727 | 0 |

λ = 0.2 (where routing matters most):

| Method | Quality | USD / 1k | Reward |
|---|---:|---:|---:|
| OPT | 0.7827 | 1.274 | 0.6457 |
| Greedy tree | 0.7427 | 0.916 | 0.6442 |
| Always GPT-4 (= best fixed) | 0.8188 | 1.873 | 0.6174 |
| Regress-and-compare | 0.7612 | 1.068 | 0.6463 |
| Random mixture | 0.7825 | 1.563 | 0.6145 |

Paired, task-stratified bootstrap 95% intervals for OPT's reward difference (`paired_bootstrap_v1split.csv`):

| λ | vs best fixed | vs greedy | vs regress-and-compare | vs label tree | vs random mixture |
|---:|---|---|---|---|---|
| 0.05 | +0.0034 [0.0019, 0.0048] | +0.0034 [0.0019, 0.0048] | −0.0017 [−0.0035, 0.0001] | +0.224 | +0.0058 [0.0044, 0.0072] |
| 0.1 | +0.0062 [0.0047, 0.0077] | 0 | −0.0073 [−0.0099, −0.0046] | +0.179 | +0.0079 [0.0064, 0.0094] |
| 0.2 | +0.0283 [0.0222, 0.0343] | +0.0015 [−0.0040, 0.0071] | −0.0006 [−0.0086, 0.0071] | +0.106 | +0.0312 [0.0256, 0.0363] |
| 0.4 | 0 (both pick GPT-3.5 everywhere) | 0 | −0.0039 [−0.0094, 0.0016] | +0.055 | 0 |

Across all five splits (`fig3_gain_across_splits.png`), OPT − best fixed is +0.0052 ± 0.0007 at λ = 0.1 and
+0.0212 ± 0.0063 at λ = 0.2; OPT − regress-and-compare is −0.0070 ± 0.0015 and −0.0106 ± 0.0069.

**Validation-chosen operating point.** The rule picks λ = 0.05 on the V1 split and λ = 0.025 on the
other four. Test result, every split: OPT keeps quality within 0.001 of Always-GPT-4 while cutting
historical cost by **5.4–5.6%** (task-balanced: 6.7–7.5%). It still sends ~98% of prompts to GPT-4.

Learned rule at the operating point (V1 split):

```
if prompt_characters <= 1023:            -> GPT-4
else if not multiple-choice formatted:   -> GPT-3.5   (281 training prompts)
else:                                    -> GPT-4
```

All of its savings come from the "Other" family (long, non-multiple-choice Chinese-language prompts),
where GPT-3.5 is as good as GPT-4 (`family_metrics_operating_point.csv`).

## 5. What V2 says about V1's headline

On the **V1 population** V2 reproduces V1 exactly at λ = 0.1 (reward 0.7264, cost −53.1% vs GPT-4,
quality −0.009). But decomposing that saving by family on V1's own test routes:

| Family | V1 OPT share to GPT-4 | Share of V1's total saving |
|---|---:|---:|
| GSM8K | 0% | **93.4%** |
| Other | 48% | 6.6% |
| every other family | 94–100% | 0% |

V1's tree (`prompt length > 714 and not multiple-choice → GPT-3.5`) is essentially a GSM8K detector:
GSM8K prompts are long and free-form. GSM8K has fractional scores and is exactly what the proposal said
to exclude from the primary analysis. Once it is excluded, the saving at matched quality drops from 53%
to about 5.5%. In addition, with V2's validation-based operating-point rule, the V1-population tree's
validation quality drop (0.0123) exceeds the 0.01 tolerance, so the rule chooses λ = 0 (no routing) on
all five splits. V1's 53% is a real number for its setting, but it should be reported as
"mostly from recognizing one benchmark", not as general routing ability.

## 6. Robustness

**Leave-one-family-out (λ = 0.1, `fig5_leave_one_family_out.png`).** A tree fit without a family is
evaluated on every prompt of that family. For ARC, HellaSwag, MBPP, MMLU and Other the tree simply
sends everything to GPT-4 (ties best fixed). For **Winogrande** it sends 99% of prompts to cheap
models: quality 0.579 vs 0.819, reward 0.576 vs 0.791 for best fixed. At λ = 0.2 the transferred tree
also loses to best fixed on HellaSwag (0.429 vs 0.561) and MMLU (0.665 vs 0.686), and wins only on
Other (0.278 vs 0.095). Learned splits do not transfer reliably to unseen benchmarks.

**Feature ablations (5 splits, `fig6_feature_ablations.png`).** "Length + multiple-choice indicator"
reproduces the full gain at every λ. Length alone gives zero gain at λ ≤ 0.1; format alone gives
about a fifth of it at λ = 0.1. The digit and code features add nothing (the code indicator fires on
7 training prompts). So the router relies on two superficial cues that largely encode benchmark format.

**Alternative cost ratios (`cost_ratio_sensitivity.csv`).** If GPT-4 were 50% or 25% cheaper, the best
fixed model stays GPT-4 for longer, and the λ at which routing helps shifts upward; the size of the gain
over best fixed stays small (with GPT-4 at 25%: 0 at λ ≤ 0.1, +0.003 at λ = 0.2, +0.005 at λ = 0.4). Doubling GPT-3.5's price barely
changes the policy at low λ.

**Minimum leaf size (`min_leaf_sensitivity.csv`).** Validation reward is flat across 1–10% at λ ≥ 0.2;
at λ = 0.05–0.1 smaller leaves (1%) are needed to isolate the 281-prompt "long non-MC" leaf.

## 7. Global (OPT) vs greedy search

Same features, thresholds, depth and validated leaf size (`global_vs_greedy.csv`):

* OPT's training reward is always ≥ greedy's, as it must be.
* On the primary test set OPT beats greedy at λ = 0.05 by +0.0034 [0.0019, 0.0048]: no single first
  split improves reward on its own, so greedy stops at one leaf, while OPT finds the two-split rule
  (an XOR-like interaction of length and format). Over five splits the gain is +0.0025 (range
  0.0016–0.0034). This is a small but consistent advantage that V1 did not observe.
* At other λ and in richer classes (deciles, depth 3) the test difference is within ±0.005 and often 0.
  Depth 3 with quintiles at λ = 0.4 is the largest gain (+0.0051), but depth 3 is not consistently
  better than depth 2.
* Exhaustive search is cheap here: ≤ 0.1 s per tree for depth 3 with 15 candidate thresholds.

## 8. Rewards vs labels

The CART classifier trained to predict each prompt's best model always predicts **Mixtral**: when all
three models are right (41%) or all wrong (11%), the cheapest model is the "best" label, so Mixtral is
the majority label everywhere, and accuracy-driven splits never overturn it. Its reward is 0.18 below
OPT at λ = 0.1. This is the proposal's argument made concrete: label accuracy ignores how much quality
is lost when the hard prompts are sent to the cheap model.

## 9. Conclusions

1. There is large headroom (oracle +0.16 reward at λ = 0.1), but four prompt-only features capture
   only a small part of it on binary-score tasks: ~5.5% cost saving at GPT-4-level quality, and a
   +0.005 to +0.028 reward gain over the best fixed model depending on λ.
2. A depth-2 OPT is competitive with, but slightly below, a black-box regress-and-compare router
   (−0.007 reward at λ = 0.1). The OPT gives up a little reward for a rule that fits in three lines.
3. Global search beats greedy only occasionally and by small amounts in this feature space.
4. Optimizing rewards matters a lot more than optimizing labels.
5. Learned rules mostly detect benchmark format. V1's 53% saving is 93% GSM8K, and transfer to an
   unseen benchmark can be worse than not routing at all (Winogrande).

Limitations: historical prices and models; one recorded generation per prompt; four shallow features;
same three models as V1; the V1 split's test set had been seen before V2; bootstrap intervals are
conditional on fitted policies and are not corrected for multiple comparisons.
