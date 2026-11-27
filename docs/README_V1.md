# Cost-Aware LLM Routing with Optimal Policy Trees

Version 1 of the **RouterBench offline experiment** learns interpretable LLM routing rules from prompt features and evaluates the quality–cost trade-off. This repository preserves the original V1 settings and results and does not include batch-allocation experiments.

## Frozen V1 results

Training / Validation / Test: **21,887 / 7,297 / 7,297** prompts. Removed 16 normalized duplicate rows from 36,497 original rows. Seed: 42.

At the preselected illustration point **lambda = 0.10**:

| Method | Average quality score | Historical USD / 1,000 prompts |
|---|---:|---:|
| Always Mixtral | 0.545786 | 0.135017 |
| Always GPT-3.5 | 0.616911 | 0.242775 |
| Always GPT-4 | 0.782246 | 3.292534 |
| Optimal policy tree | **0.773270** | **1.544126** |
| Greedy policy tree | 0.773270 | 1.544126 |

Compared with Always GPT-4, cost falls **53.1%**, while quality falls **0.00898**. These are historical benchmark costs, not current API prices or production savings. With equal weight per task, cost savings are approximately **10.7%**. OPT and greedy give identical test choices: this run does **not** show a benefit from global over greedy search.

![Quality–cost plot](results/router_v1/quality_cost.png)

![Learned tree](results/router_v1/policy_tree_lambda_0.10.png)

## Method

- Models: `mistralai/mixtral-8x7b-chat`, `gpt-3.5-turbo-1106`, `gpt-4-1106-preview`.
- Features: prompt character count, digit proportion, code-format indicator, multiple-choice-format indicator. No model response, score, realized cost, oracle label, or task identity is a routing feature.
- Reward: `quality - lambda * cost / reference_cost`; reference cost is the training mean GPT-4 cost.
- Lambdas: `0, 0.05, 0.10, 0.20, 0.40`.
- Depth <= 2; training quartile split candidates; minimum leaf size 1,095.
- Exhaustive optimization applies only to this finite tree class, within stated numerical tolerance. Shallower trees are allowed.
- Random mixtures use validation selection frequencies and analytic expected outcomes; they are not budget-matched.

## Results and source

- [Full report (download and open locally)](results/router_v1/report.html)
- [Test metrics](results/router_v1/test_metrics.csv)
- [Validation metrics](results/router_v1/validation_metrics.csv)
- [Task-level metrics](results/router_v1/test_task_metrics.csv)
- [Paired bootstrap intervals](results/router_v1/paired_bootstrap.csv)
- [Frozen settings and policies](results/router_v1/frozen.json)
- [Split manifest](results/router_v1/split_manifest.csv)
- [Verification record](results/router_v1/verification.txt)
- [Implementation](router_v1/)

The report's neighboring images must remain alongside the HTML file when opening it locally. GitHub displays HTML source rather than hosting this report as a website.

## Setup and tests

Python 3.12 was used. No GPU, API key, new LLM inference, or LLM fine-tuning is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Seven tests cover independent enumeration, an XOR case where greedy misses the optimum, minimum-leaf constraints, numerical ties, prompt parsing, and mixture/bootstrap arithmetic.

## Reproduce from included prepared data

Prepared arrays contain the four features and recorded scores/costs for the three models; original prompt/response text is not included. Preserve the delivered results before replaying. Run the following **once**, from the repository root:

```bash
mv results/router_v1 results/router_v1_saved
mkdir -p results/router_v1
cp results/router_v1_saved/train.npz results/router_v1/
cp results/router_v1_saved/validation.npz results/router_v1/
cp results/router_v1_saved/test.npz results/router_v1/
cp results/router_v1_saved/split_manifest.csv results/router_v1/
cp results/router_v1_saved/data_audit.json results/router_v1/
python -m router_v1.experiment train
python -m router_v1.evaluate
python -m router_v1.report
```

Training and evaluation refuse to overwrite their frozen/final artifacts. Replay is for reproducibility, not permission to tune on this already-inspected test set. Runtime and source-file hash metadata may differ in a replay.

## Original data

Source: [withmartian/routerbench](https://huggingface.co/datasets/withmartian/routerbench), `routerbench_0shot.pkl`.

The approximately 100 MB original file is excluded from Git. To reconstruct preprocessing in a fresh results directory:

```bash
curl -L --fail 'https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl' -o data/routerbench/routerbench_0shot.pkl
shasum -a 256 data/routerbench/routerbench_0shot.pkl
python -m router_v1.experiment prepare
python -m router_v1.experiment train
python -m router_v1.evaluate
python -m router_v1.report
```

Expected source SHA-256:
`ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d`

The upstream file may change; compare the checksum before loading it. The included loader restricts pickle class imports. Data remain subject to upstream rights; this repository does not relicense RouterBench.

## Interpretation limits

This is a same-task-distribution evaluation, not an unseen-task transfer experiment. Exact normalized duplicates are removed, but semantic/template overlap may remain. Scores are fractional quality scores, not uniformly accuracy. Bootstrap intervals condition on fixed policies and task counts, with no multiplicity correction. The code indicator matches only seven training prompts and cannot support meaningful code-specific claims. No embeddings, regress-and-compare, leave-one-task-out or multiple-seed experiments are included in V1.

Reference: Hu et al. (2024), [ROUTERBENCH: A Benchmark for Multi-LLM Routing System](https://arxiv.org/abs/2403.12031). Course connection: Lecture 11 policy learning / optimal policy trees.
