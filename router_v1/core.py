"""Prompt-only features and exact finite-candidate policy-tree search."""
import ast
import hashlib
import re
import unicodedata
import numpy as np

FEATURE_NAMES = ['prompt_characters', 'digit_proportion', 'code_indicator', 'multiple_choice_indicator']

def decode_prompt(serialized):
    parts = ast.literal_eval(serialized)
    if not isinstance(parts, list) or not parts or not all(isinstance(p, str) for p in parts):
        raise ValueError('Expected a nonempty list of prompt strings')
    return '\n'.join(parts)

def prompt_key(text):
    normalized = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()
    return hashlib.sha256(normalized.encode()).hexdigest()

def feature_vector(text):
    length = len(text)
    code = bool(re.search(r'```|\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bfunction\s+\w+\s*\(', text))
    choices = all(re.search(r'(?:^|\n)\s*'+c+r'[.)]\s', text) for c in 'ABCD')
    return [length, sum(c.isdigit() for c in text)/max(1,length), int(code), int(choices)]

def fit_tree(x, rewards, candidates, max_depth=2, min_leaf=1, greedy=False):
    """Exact recursion over fixed candidates; ties prefer shallower/earlier trees.

    Greedy splits maximize immediate two-leaf reward and stop if no strict gain.
    Global search may traverse a zero-immediate-gain split (e.g. XOR).
    """
    x=np.asarray(x); rewards=np.asarray(rewards,dtype=float)
    if len(x)!=len(rewards) or len(x)==0 or not np.isfinite(rewards).all():
        raise ValueError('Invalid training arrays')
    if min_leaf<1 or max_depth<0: raise ValueError('Invalid tree constraints')
    def leaf(ids):
        sums=rewards[ids].sum(axis=0); model=int(sums.argmax())
        return {'model':model,'score':float(sums[model]),'n':len(ids),'depth':0,'leaves':1}
    def recurse(ids,depth):
        best=leaf(ids)
        if not depth or len(ids)<2*min_leaf:return best
        splits=[]
        for f,t in candidates:
            mask=x[ids,f]<=t; a=ids[mask]; b=ids[~mask]
            if min(len(a),len(b))>=min_leaf:splits.append((f,t,a,b))
        if greedy:
            chosen=None; value=best['score']
            for split in splits:
                immediate=leaf(split[2])['score']+leaf(split[3])['score']
                if immediate>value and not np.isclose(immediate,value,rtol=1e-12,atol=1e-9):chosen=split;value=immediate
            splits=[] if chosen is None else [chosen]
        for f,t,a,b in splits:
            left=recurse(a,depth-1);right=recurse(b,depth-1)
            value=left['score']+right['score']
            tied=np.isclose(value,best['score'],rtol=1e-12,atol=1e-9)
            simpler=(left['leaves']+right['leaves'],1+max(left['depth'],right['depth'])) < (best['leaves'],best['depth'])
            if (value>best['score'] and not tied) or (tied and simpler):
                best={'feature':int(f),'threshold':float(t),'left':left,'right':right,
                      'score':value,'n':len(ids),'depth':1+max(left['depth'],right['depth']),
                      'leaves':left['leaves']+right['leaves']}
        return best
    return recurse(np.arange(len(x)),max_depth)

def predict(tree,x):
    x=np.asarray(x); out=np.empty(len(x),dtype=int)
    def assign(node,ids):
        if 'model' in node:out[ids]=node['model'];return
        mask=x[ids,node['feature']]<=node['threshold']
        assign(node['left'],ids[mask]);assign(node['right'],ids[~mask])
    assign(tree,np.arange(len(x)))
    return out
