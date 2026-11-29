# Cost-Aware LLM Routing with Optimal Policy Trees

Whitney Wang and Zheming Zhang — MIT 15.095.

This project learns interpretable rules for selecting an LLM before generation. It evaluates accuracy and historical cost using RouterBench's recorded outcomes. The experiments train lightweight routers, not LLMs, and make no new LLM API calls.

## Start here

- [Final report (8 pages)](report/final_report.pdf), [LaTeX source](report/main.tex)
- [Report-to-code guide](docs/REPORT_CODE_GUIDE.md): methods, formulas, experiment settings, files and commands
- [Current results and limitations](RESULTS_V3.md)
- [Additional lambda sensitivity results](output/experiments/lofo_lambda_sensitivity/experiment_summary.txt)
- [V1 documentation](docs/README_V1.md) and [archived V2 results](RESULTS_V2.md)

## Versions

| Version | Role |
|---|---|
| `router_v1/` | Preserved three-model benchmark on all 86 tasks |
| `router_v2/` | Binary-score population, additional baselines and five splits |
| `router_v3/` | Main final-report implementation: 11-model data, training-selected action set, embeddings, restricted optimal policy tree search, adapted classifier/cascade baselines and imputation |
| `scripts/lofo_lambda_sensitivity.py` | Additional held-out-family evaluation at lambda 0.05 and reproduction check at 0.2 |

The primary V3 population has 28,578 prompts across 80 binary-score tasks. The main action set has five models chosen from 11 using the training mean accuracy–cost Pareto frontier. Main results use complete evaluations. Artificially missing evaluations are a separate experiment.

## Run

Python 3.12 was used. Install dependencies from `requirements.txt` in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Full V3 run. Use a new output directory to preserve archived results.
ROUTER_V3_OUT=output/v3_reproduction python -m router_v3.run

# Focused sensitivity run, typically around one to two minutes on the original machine.
# The script requires an empty output directory.
python scripts/lofo_lambda_sensitivity.py --output output/lofo_reproduction
python scripts/summarize_lofo.py --input output/lofo_reproduction
```

The included `data/routerbench/routerbench_v3_export.npz` is approximately 12.6 MB. V3 also reads the preserved V1 split manifest. No GPU or API key is required for these commands. Rebuilding the export needs `sentence-transformers`, a model download and the original RouterBench dataset:

```bash
python -m pip install sentence-transformers
python data/routerbench/export_v3.py
```

The earlier `data/routerbench/export_v3` file is preserved from repository history. The documented Python entry point is `export_v3.py`.

Build the report from its folder with Tectonic:

```bash
cd report
tectonic main.tex
```

The five report figures retain the original visual assets. Report text and saved CSVs explain the exact settings; regenerated figures may use a different layout.

## Interpretation

Lambda changes the cost penalty. A result at one lambda is not evidence of superiority at all cost preferences. Validation selection targets an accuracy tolerance but cannot guarantee it on test. Exact tree optimization is restricted to the specified finite tree class. Transfer depends on the task family and feature representation.

The supplementary run reproduced both OPT variants, best fixed and classifier at lambda 0.2. Regress-and-compare differed from its historical CSV for an unresolved reason. Its rerun values are retained for transparency, but the new sensitivity conclusion uses OPT versus best fixed only. See the [audit record](docs/sensitivity_run_record.json).

## Embedding-cost selection correction

Validation now charges embedding overhead only when the candidate OPT or greedy tree uses an embedding component; operating-point selection uses the same policy-specific accounting as test evaluation. The [controlled rerun](results/embedding_cost_fix/verification_summary.txt) compares the old and corrected code in the same environment. All 35 main OPT settings, all five operating points, original-split bootstrap intervals, and the checked transfer results are unchanged. One greedy result changes at the fifth split (seed 4), lambda 0.8: reward increases from 0.617891 to 0.623568. Historical V3 CSVs are preserved; corrected before/after results are stored separately in `results/embedding_cost_fix/`. Historical rerun discrepancies are documented separately and are not attributed to this fix. The suite now contains 21 tests.

Legacy CSV method identifiers containing `Cascade with oracle verifier (bound)` are retained for compatibility. The report and displayed figure label identify this as an idealized perfect-verifier reference, not a cost-adjusted reward upper bound.
