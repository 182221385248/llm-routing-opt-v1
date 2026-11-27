"""V3 data: all 11 RouterBench models, prompt embeddings, response summaries.

Input: data/routerbench/routerbench_v3_export.npz, written by data/routerbench/export_v3.py.
Same de-duplication (normalized prompt hash, keep first), binary-score filter and splits as V2.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from router_v2.data import allocate, family

ROOT = Path(__file__).resolve().parents[1]
EXPORT = Path(os.environ.get('ROUTER_V3_EXPORT', ROOT / 'data/routerbench/routerbench_v3_export.npz'))
V1 = ROOT / 'results/router_v1'
OUT = Path(os.environ.get('ROUTER_V3_OUT', ROOT / 'results/router_v3'))
SHORT = {'WizardLM/WizardLM-13B-V1.2': 'WizardLM-13B', 'claude-instant-v1': 'Claude-Instant',
         'claude-v1': 'Claude-1', 'claude-v2': 'Claude-2', 'gpt-3.5-turbo-1106': 'GPT-3.5',
         'gpt-4-1106-preview': 'GPT-4', 'meta/code-llama-instruct-34b-chat': 'CodeLlama-34B',
         'meta/llama-2-70b-chat': 'Llama-2-70B', 'mistralai/mistral-7b-chat': 'Mistral-7B',
         'mistralai/mixtral-8x7b-chat': 'Mixtral-8x7B', 'zero-one-ai/Yi-34B-Chat': 'Yi-34B'}
X4_NAMES = ['prompt_characters', 'digit_proportion', 'code_indicator', 'multiple_choice_indicator']


def load(path=EXPORT):
    z = np.load(path, allow_pickle=False)
    keys = z['prompt_sha256']
    keep = ~pd.Series(keys).duplicated(keep='first').to_numpy()
    d = {k: z[k][keep] for k in ['sample_id', 'task', 'q', 'c', 'x4', 'response_length', 'answer_hash']}
    d['emb'] = z['embedding_int8'][keep].astype(np.float32) / 127.0
    d['models'] = np.array([SHORT.get(m, m) for m in z['models']])
    d['family'] = np.array([family(t) for t in d['task']])
    q = d['q']
    obs = ~np.isnan(q)
    binary_task = {}
    for t in np.unique(d['task']):
        qq = q[d['task'] == t]
        binary_task[t] = bool(np.all((qq[~np.isnan(qq)] == 0) | (qq[~np.isnan(qq)] == 1)))
    d['binary'] = np.array([binary_task[t] for t in d['task']])
    d['complete'] = obs.all(axis=1) & np.isfinite(d['c']).all(axis=1)
    d['prompt_tokens'] = d['x4'][:, 0] / 4.0          # ~4 characters per token
    man = pd.read_csv(V1 / 'split_manifest.csv').set_index('sample_id').split
    d['v1'] = man.reindex(d['sample_id']).fillna('unassigned').to_numpy(dtype=str)
    return d


def subset(d, mask):
    out = {}
    for k, v in d.items():
        out[k] = v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(mask) and k != 'models' else v
    return out


def splits_for(d, seed):
    return d['v1'] if seed == 'v1' else allocate(d['task'], 1000 + seed)


def pareto_models(q, c):
    """Indices of models not dominated in (mean cost, mean quality) on the given rows, by cost."""
    mq, mc = np.nanmean(q, 0), np.nanmean(c, 0)
    keep = [m for m in range(len(mq))
            if not any((mq[o] >= mq[m]) and (mc[o] <= mc[m]) and ((mq[o] > mq[m]) or (mc[o] < mc[m]))
                       for o in range(len(mq)))]
    return sorted(keep, key=lambda m: mc[m])
