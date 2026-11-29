# Final report: code and result guide

This guide describes the implementation behind `report/final_report.pdf`. Historical numerical results are preserved. V3 is the main analysis, V1/V2 provide context, and the supplementary lambda run extends the held-out-family analysis.

## 1. End-to-end workflow

1. Load released scores, historical model costs, prompt features and frozen embeddings.
2. Remove exact normalized duplicates and retain complete binary-score tasks.
3. Split prompts within tasks into training, validation and test partitions.
4. On training data, choose candidate LLMs and fit PCA and routers.
5. Use validation reward to select minimum leaf size and baseline settings.
6. Evaluate accuracy, cost and reward on test outcomes.
7. Separately select an operating point with a validation accuracy tolerance.
8. Run imputation, ablation, search, cost-sensitivity and held-out-family experiments.

No LLM is trained, fine-tuned or queried during the routing experiments. The frozen embedding export is already included.

## 2. File map

| File | Responsibility |
|---|---|
| `data/routerbench/export_v3.py` | Downloads and checksum-verifies raw data if needed, builds the all-model export, embeds prompts with all-MiniLM-L6-v2, stores response lengths and answer hashes |
| `data/routerbench/routerbench_v3_export.npz` | All 11 models' recorded scores/costs, four surface features, quantized 384-dimensional embeddings and response summaries |
| `router_v3/data.py` | Deduplication, binary-score filter, completeness filter, family labels, preserved V1 split and task-stratified resplits, training Pareto frontier |
| `router_v3/tree.py` | `Prepared`, `fit`, `predict`, `rules`: restricted depth-at-most-two tree optimization, prefix sums and greedy comparison |
| `router_v3/routers.py` | Gradient-boosted regress-and-compare, label CART, two-model RouteLLM-style classifier, restricted FrugalGPT-style cascade and overhead proxies |
| `router_v3/impute.py` | Artificial masking, column mean, alternating nearest-neighbor/update imputation, rank-four SVD, missing-cost regression |
| `router_v3/run.py` | Main experiment orchestration and evaluation functions listed below |
| `router_v3/figures.py` | Figures generated from saved V3 result files |
| `scripts/lofo_lambda_sensitivity.py` | Portable focused rerun at lambda 0.05/0.2, split checks, checkpoint CSVs and historical reproduction checks |
| `tests/test_router_v1.py` | V1 search and evaluation checks |
| `tests/test_router_v2.py` | V2 policy/data/evaluation checks |
| `tests/test_router_v3.py` | Brute-force tree comparison, multiple leaf sizes, imputation, cascade accounting, Pareto and embedding checks |
| `report/main.tex`, `report/images/` | Final report source and its original five vector figures |

`router_v3` imports split helpers and reference tree code from V1/V2, so all three code folders are required. V1 results remain unchanged.

## 3. Report sections and saved evidence

| Report section | Implementation | Saved evidence |
|---|---|---|
| Data and scope | `data.load`, `data.subset` | `results/router_v3/data_audit_v3.json`, V1 split manifest |
| Actions/features/splits | `data.pareto_models`, `run.Split` | `policy_setup.csv`, `run_record.json` |
| Reward and units | `run.reward`, `run.metrics` | `test_metrics_all_seeds.csv` |
| OPT search | `tree.fit`, `run.choose_leaf` | `learned_trees.txt`, `readable_tree.json`, `search_checks.csv` |
| Comparator methods | `run.route_all`, `run.cascade_eval`, `routers.py` | Main metrics and policy setup |
| Operating point | `run.main` selection block | `operating_points.csv`, `operating_tree.json` |
| Paired comparisons | `run.bootstrap` | `paired_bootstrap_v1split.csv` |
| Sources of gain | `run.ablation`, `run.checks` | `feature_ablation.csv`, `search_checks.csv`, V2 results |
| Overhead sensitivity | `run.router_cost_sensitivity` | `router_cost_sensitivity.csv` |
| Imputation | `run.imputation_experiment` | `imputation_accuracy.csv`, `imputation_routing.csv` |
| Original transfer | `run.lofo` | `leave_one_family_out.csv` (contains 0.1 AND 0.2) |
| New transfer sensitivity | `scripts/lofo_lambda_sensitivity.py` | `output/experiments/lofo_lambda_sensitivity/` |

Unless a different directory is shown, saved evidence in this table is under `results/router_v3/`.

## 4. Formulas and how the code uses them

For correctness `s_im`, model cost `c_im`, assigned router cost `h_i`, and mean training GPT-4 cost `c_ref`:

`r_im(lambda) = s_im - lambda * (c_im + h_i) / c_ref`

Costs in the formula are USD per prompt. Displayed costs per 1,000 prompts must be divided by 1,000 before entering the formula. Cascade evaluation charges every called model plus its overhead.

For each lambda and minimum leaf count `b`, the tree maximizes summed training reward within `Pi_(2,G,b)`. Root candidates use the prescribed percentile grid (or all distinct splits for low-cardinality features), and second-level search uses all distinct thresholds. Exactness applies only to this finite class, within numerical tolerance. IAI was not run.

`b = ceil(alpha * n_train)` for `alpha` in 1%, 2.5%, 5%, 10%. `choose_leaf` selects by validation reward, breaking ties toward larger leaves. This is distinct from the later operating-point selection.

For operating-point selection, keep candidate policies whose validation accuracy is at least GPT-4 validation accuracy minus 0.01, then select the candidate with the lowest validation cost. All five saved runs select lambda 0.05. This does not guarantee a one-percentage-point test loss.

## 5. Features and baselines

The four surface features are character count, digit proportion, code-format indicator and multiple-choice-format indicator. Frozen 384-dimensional embeddings are truncated at 256 input tokens. Training-fitted PCA supplies five components to OPT and 32 to regress-and-compare. Task identity is not a routing input.

The learned tree may ignore embeddings even when they are available. Evaluation charges tree embedding cost only if a split uses an embedding component. The assigned embedding rate is $0.10 per million estimated input tokens, with characters divided by four. Surface-rule overhead is assigned zero. These are proxies, not measured production costs.

RouteLLM-style is an adapted two-model logistic classifier, not the original preference-trained system. FrugalGPT-style is a restricted cascade using prompt features, response length and answer agreement, not response text. The label CART minimizes label error rather than summed lost reward. The perfect-verifier cascade is a nondeployable idealized reference, not a cost-adjusted reward upper bound. The recorded-outcome oracle bounds single-model routing reward over the specified action set.

## 6. Which experiments use which lambdas?

| Experiment | Lambdas |
|---|---|
| Main policies and five splits | 0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8 |
| Validation-selected operating point | Chooses among the above; all saved splits select 0.05 |
| Imputation | 0.1, 0.2 |
| Original leave-one-family-out | 0.1, 0.2 |
| Supplementary leave-one-family-out | New 0.05, rerun/check 0.2, compared with archived 0.1 |

Imputation is a separate stress test on otherwise complete evaluations. Masking rates are 25%, 50%, 75%, retaining at least one observed score per prompt. Its minimum leaf size is fixed at 2.5%, and its fully observed reference is distinct from the validation-tuned main experiment. The conditional study retains complete-data action selection and reference normalization.

LOFO holds out the entire family. Other families retain their original training and validation assignments; their original test rows are excluded. Action selection, PCA and fitted policies use no held-out-family outcomes. The supplementary script asserts these separations.

## 7. Reproduction and preserved outputs

From the repository root:

```bash
python -m unittest discover -s tests -v
ROUTER_V3_OUT=output/v3_reproduction python -m router_v3.run
python scripts/lofo_lambda_sensitivity.py --output output/lofo_reproduction
python scripts/summarize_lofo.py --input output/lofo_reproduction
```

The full runner normally overwrites its configured output directory; choose a new directory to preserve archived results. The focused script refuses a nonempty output directory. It runs both 0.05 and 0.2, records model costs and rewards, and checks 0.2 against the original CSV.

The current focused run repeated identically twice. Both OPT variants, best fixed and the classifier reproduce historical 0.2 results within 1e-6. Regress-and-compare differs from the historical CSV, with an unresolved cause; it must not be described as successfully reproduced. New transfer conclusions rely only on verified OPT versus best fixed comparisons. The portable audit record is `docs/sensitivity_run_record.json`.

The combined CSV preserves historical 0.1 rows and uses the new 0.05/0.2 rows. Historical 0.1 costs were not stored in that CSV, so those cost columns remain blank. No new confidence intervals were computed for the supplementary transfer differences.

## 8. Interpretation boundaries

Accuracy and historical cost trade off as lambda changes. Compare rewards only within the same lambda and normalization. Finite test samples need not show monotone changes at every grid point. The original V1 test split was inspected previously; resplits are not independent external validation.

Embedding-enabled OPT loses to best fixed on held-out HellaSwag and Winogrande at 0.05, 0.1 and 0.2. Other families and surface-only OPT behave differently. This supports sensitivity to cost weight, task family and representation, not universal transfer failure or universal OPT superiority.
