"""Export everything V3 needs from the raw RouterBench file into one compact .npz.

Run ONCE on a computer with internet, from the repository root:

    pip install numpy pandas sentence-transformers
    python data/routerbench/export_v3.py

It downloads routerbench_0shot.pkl (~100 MB) if it is not already in data/routerbench/,
checks its SHA-256, and writes data/routerbench/routerbench_v3_export.npz (~15-20 MB).
Upload that .npz file. No prompt or response text leaves your machine; only numbers,
prompt embeddings, and short hashes of responses are saved.

What is exported per prompt:
  * sample_id, task, normalized-prompt SHA-256 (same key V1 used for de-duplication)
  * recorded score and historical cost for ALL 11 models (NaN kept if missing)
  * the four V1 prompt features
  * a pretrained sentence embedding of the prompt (all-MiniLM-L6-v2, 384-d, int8-quantized)
  * per model: response length, and a hash of the normalized final answer
    (lets a cascade check whether two models agree, as FrugalGPT-style scorers do)
Runtime: ~5-15 minutes on a laptop CPU (the embedding step dominates).
"""
import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data/routerbench'))
PKL = ROOT / 'data/routerbench/routerbench_0shot.pkl'
OUT = ROOT / 'data/routerbench/routerbench_v3_export.npz'
URL = 'https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl'
SHA = 'ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d'
ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def answer_hash(resp):
    """Stable 63-bit hash of a response's normalized final answer (last 40 alphanumerics)."""
    s = re.sub(r'[^a-z0-9]', '', str(resp).lower())[-40:]
    return int(hashlib.md5(s.encode()).hexdigest()[:15], 16)


def find_response_column(d, model):
    for cand in (f'{model}|model_response', f'{model}|response', f'{model}|output'):
        if cand in d.columns:
            return cand
    hits = [c for c in d.columns if c.startswith(model + '|') and 'cost' not in c]
    return hits[0] if hits else None


def build(d, embed=True):
    from router_v1.core import decode_prompt, prompt_key, feature_vector
    models = [c for c in d.columns if c + '|total_cost' in d.columns]
    text = d.prompt.map(decode_prompt)
    keys = text.map(prompt_key).to_numpy(dtype=str)
    q = d[models].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    c = d[[m + '|total_cost' for m in models]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    x4 = np.array([feature_vector(t) for t in text], dtype=np.float32)
    rlen = np.full((len(d), len(models)), -1, dtype=np.int32)
    ahash = np.zeros((len(d), len(models)), dtype=np.int64)
    for j, m in enumerate(models):
        col = find_response_column(d, m)
        if col is None:
            print('WARNING: no response column for', m)
            continue
        resp = d[col]
        rlen[:, j] = resp.map(lambda r: len(str(r)) if r is not None and r == r else -1).to_numpy()
        ahash[:, j] = resp.map(answer_hash).to_numpy()
    out = dict(sample_id=np.array(d.sample_id.astype(str).tolist(), dtype=str), task=np.array(d.eval_name.astype(str).tolist(), dtype=str),
               prompt_sha256=np.array(keys.tolist(), dtype=str), models=np.array(models, dtype=str), q=q, c=c, x4=x4,
               response_length=rlen, answer_hash=ahash, encoder=np.array(ENCODER))
    if embed:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(ENCODER)
        enc.max_seq_length = 256
        e = enc.encode(text.tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        out['embedding_int8'] = np.clip(np.round(np.asarray(e) * 127), -127, 127).astype(np.int8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-embed', action='store_true', help='skip embeddings (testing only)')
    args = ap.parse_args()
    if not PKL.exists():
        print('Downloading', URL)
        urllib.request.urlretrieve(URL, PKL)
    digest = sha256(PKL)
    if digest != SHA:
        sys.exit(f'Checksum mismatch: got {digest}, expected {SHA}. The upstream file changed; stop and tell Claude.')
    from inspect_data import load            # V1's allow-listed (safe) unpickler
    d = load()
    print('Loaded', d.shape)
    out = build(d, embed=not args.no_embed)
    out['source_sha256'] = np.array(digest)
    np.savez_compressed(OUT, **out)
    print('Wrote', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')
    print('Missing scores per model:', dict(zip(out['models'], np.isnan(out['q']).sum(0).tolist())))


if __name__ == '__main__':
    main()
