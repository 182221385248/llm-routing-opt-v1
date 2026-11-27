# V3 results aligned with the final report

The authoritative narrative is the [final report](report/final_report.pdf). This summary corrects ambiguous statements in earlier working notes without modifying the saved experiments.

- Main population: 28,578 prompts, 80 binary-score tasks, five task-stratified splits.
- At lambda 0.1 on the original split, surface OPT has accuracy 0.796, cost $0.83 per 1,000 prompts and reward 0.751. Always GPT-4 has 0.819, $1.87 and 0.718. This is a trade-off, not unchanged accuracy.
- Surface OPT mean reward gain over training-selected best fixed is 0.030 at 0.1 and 0.044 at 0.2 across five splits.
- Regress-and-compare original-split accuracy rounds to **0.798**, not 0.799.
- At the separate validation-selected operating point, four runs save 19.03–22.38% with test accuracy losses up to 0.00315 (0.315 percentage points). The fifth saves 37.31% but loses 0.01330 (1.330 points).
- Conditional paired intervals favor embedding-enabled OPT over the implemented classifier and cascade at tested lambda 0.1, 0.2 and 0.4. Intervals versus regress-and-compare cross zero at 0.05–0.4: inconclusive evidence, not proof of equivalence.
- At low weights, the cascade has higher five-split mean reward than embedding-enabled OPT. No method is established as best for all preferences.
- Imputation uses fixed 2.5% minimum leaves and separate fully observed references. Complete-case fitting was skipped at higher missingness under the code's eligibility rule; this does not prove every shallower complete-case policy is impossible.
- Search optimality is restricted to the specified class. Refining the root grid preserved recorded training reward; this is not a proof that all learned trees or thresholds are identical.

## Transfer sensitivity

Original LOFO outputs already include lambda 0.1 and 0.2. The follow-up adds 0.05 and checks 0.2. Embedding-enabled OPT reward minus training-selected best fixed:

| Family | 0.05 | 0.1 | 0.2 |
|---|---:|---:|---:|
| ARC | -0.0002 | +0.0001 | +0.0114 |
| HellaSwag | -0.0771 | -0.1740 | -0.0933 |
| MBPP | -0.0019 | +0.0973 | -0.2046 |
| MMLU | -0.0007 | -0.0033 | +0.0465 |
| Other | +0.0020 | +0.0602 | -0.0085 |
| Winogrande | -0.2537 | -0.2406 | -0.0761 |

Surface-only OPT matches best fixed on HellaSwag and Winogrande at 0.05 and exceeds it on Winogrande at 0.2. Transfer therefore depends on lambda, task family and representation. These are point estimates without new intervals.

The rerun verified OPT/fixed/classifier results at 0.2 but not regress-and-compare. Its historical and new outputs remain separate and the discrepancy is documented. See [code guide](docs/REPORT_CODE_GUIDE.md) and [run record](docs/sensitivity_run_record.json).
