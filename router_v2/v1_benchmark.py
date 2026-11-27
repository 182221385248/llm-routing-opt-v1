"""Decompose the frozen V1 benchmark's test-set cost saving (lambda = 0.1) by benchmark family."""
import json
import numpy as np
import pandas as pd
from router_v1.core import predict
from .data import V1, OUT, family


def v1_saving_by_family(lam='0.1'):
    frozen = json.loads((V1 / 'frozen.json').read_text())
    te = np.load(V1 / 'test.npz')
    a = predict(frozen['policies'][lam]['trees']['OPT_depth2'], te['x'])
    i = np.arange(len(a))
    df = pd.DataFrame({'family': [family(t) for t in te['tasks'].astype(str)], 'to_gpt4': a == 2,
                       'saving': te['c'][:, 2] - te['c'][i, a], 'dq': te['q'][i, a] - te['q'][:, 2]})
    out = df.groupby('family').agg(n=('to_gpt4', 'size'), share_to_gpt4=('to_gpt4', 'mean'),
                                   saving_usd=('saving', 'sum'), quality_change=('dq', 'mean')).reset_index()
    out['share_of_total_saving'] = out.saving_usd / out.saving_usd.sum()
    out = out.sort_values('share_of_total_saving', ascending=False)
    out.to_csv(OUT / 'v1_saving_by_family.csv', index=False)
    return out


if __name__ == '__main__':
    print(v1_saving_by_family())
