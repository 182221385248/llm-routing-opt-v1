"""V2 data layer: pools the V1 prepared arrays and builds proposal-conformant splits.

The V1 prepared arrays (results/router_v1/{train,validation,test}.npz) already hold
the four prompt-only features and the recorded score/cost of the three models for
every deduplicated RouterBench 0-shot prompt. V2 re-uses them, so no raw text,
API call, or new LLM inference is needed.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / 'results/router_v1'
OUT = ROOT / 'results/router_v2'
MODELS = ['Mixtral', 'GPT-3.5', 'GPT-4']
FEATURES = ['prompt_characters', 'digit_proportion', 'code_indicator', 'multiple_choice_indicator']


def family(task: str) -> str:
    """Coarse benchmark family, used only for stratification and leave-one-family-out."""
    if task.startswith('mmlu'):
        return 'MMLU'
    named = {'hellaswag': 'HellaSwag', 'grade-school-math': 'GSM8K', 'arc-challenge': 'ARC',
             'winogrande': 'Winogrande', 'mbpp': 'MBPP'}
    if task in named:
        return named[task]
    if task.startswith('mtbench'):
        return 'MT-Bench'
    return 'Other'


def load_pool():
    """All 36,481 deduplicated prompts with their V1 split label."""
    parts = []
    for split in ['train', 'validation', 'test']:
        d = np.load(V1 / f'{split}.npz')
        parts.append(dict(x=d['x'], q=d['q'], c=d['c'], tasks=d['tasks'].astype(str),
                          ids=d['ids'].astype(str), v1=np.full(len(d['x']), split)))
    pool = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Binary-score tasks: every recorded score of every model in the task is 0 or 1.
    binary_task = {}
    for t in np.unique(pool['tasks']):
        qq = pool['q'][pool['tasks'] == t]
        binary_task[t] = bool(((qq == 0) | (qq == 1)).all())
    pool['binary'] = np.array([binary_task[t] for t in pool['tasks']])
    pool['family'] = np.array([family(t) for t in pool['tasks']])
    return pool


def allocate(tasks, seed, frac=(0.6, 0.2, 0.2)):
    """Task-stratified 60/20/20 split. Exact-duplicate prompt groups were already
    collapsed to one row in V1, so each row is its own prompt group."""
    rng = np.random.default_rng(seed)
    out = np.full(len(tasks), '', dtype='<U10')
    for t in sorted(set(tasks)):
        idx = np.flatnonzero(tasks == t)
        rng.shuffle(idx)
        n = len(idx)
        nv = max(1, int(round(frac[1] * n)))
        nt = max(1, int(round(frac[2] * n)))
        if nv + nt >= n:
            nv = nt = 1
        out[idx[:n - nv - nt]] = 'train'
        out[idx[n - nv - nt:n - nt]] = 'validation'
        out[idx[n - nt:]] = 'test'
    return out


def subset(pool, mask):
    return {k: v[mask] for k, v in pool.items()}
