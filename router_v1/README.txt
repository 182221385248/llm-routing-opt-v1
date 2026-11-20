RouterBench V1 — offline cost-aware policy learning

Run from project root with Python 3.12 and numpy/pandas/matplotlib installed.
No GPU, LLM training, API key, or API inference is required.

1. python3 -m unittest discover -s tests -v
2. python3 -m router_v1.experiment prepare
3. python3 -m router_v1.experiment train
4. Inspect results/router_v1/validation_metrics.csv and frozen.json.
5. python3 -m router_v1.evaluate

The delivered run has already been executed. prepare/train refuse to overwrite
frozen.json; evaluate refuses to overwrite test_metrics.csv. Preserve/archive a
whole run directory before a separate reproducibility run. Do not tune against
this published test split after examining its results.

Files:
- core.py: restricted exact tree search, greedy tree, prompt features.
- experiment.py: normalized prompt deduplication, deterministic within-task
  splits, training/validation only, frozen policies and SHA-256 provenance.
- evaluate.py: test evaluation without refitting, analytic random mixtures,
  paired task-stratified bootstrap, plots.
- ../tests/test_router_v1.py: optimizer correctness, numerical ties, prompt
  parsing and expected-outcome checks.
- ../data/routerbench/inspect_data.py: allowlisted unpickling of official file.

Data: https://huggingface.co/datasets/withmartian/routerbench
Paper: https://arxiv.org/abs/2403.12031
Source: 0-shot release; prompts parsed as lists of strings; 3 model outcomes
retained. No response text, outcome, task identity, oracle label or realized
cost is a routing feature. Scores are [0,1] quality, not uniformly accuracy.

Tree class: axis-aligned max depth 2, training quartile thresholds, >=5% of
training prompts per leaf. Optimality is only over this finite class, to
numerical tolerance (rtol=1e-12, atol=1e-9 on reward sums). Numerical ties favor
fewer leaves, then lower depth, then the first candidate encountered.
Greedy tree stops when no split improves immediate two-leaf reward.

Random mixture metrics are analytic expectations, using frozen validation
selection proportions. Costs differ by prompt even for the same selected
model; matching action proportions does not imply matching average cost.

Interpretation: historical benchmark only, one random split, no live traffic
validation. Prompt grouping removes normalized exact duplicates, not all
semantic near duplicates. All tasks enter the same-distribution main split;
this is not a held-out-task transfer experiment. Very small tasks have noisy
per-task scores. Bootstrap intervals condition on trained policies and fixed
task counts; no training uncertainty or multiple-comparison adjustment.
