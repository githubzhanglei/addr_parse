"""Recall by annotated road name for one set and one list-membership stratum.

Use one row per name x system x fitted seed. hits counts exact typed span
matches, total counts all annotated mentions of this road string. For an
unvarying checkpoint repeat its counts across seeds. Use opaque, zero-padded
name ranks in Unicode string order to reproduce the original random draws.
"""
import argparse, csv, json
import numpy as np


def analyze(rows, target='D', seed=20261125, draws=2000):
    hits, totals, models, seeds = {}, {}, set(), set()
    for row in rows:
        n,m,s = (row[t] for t in ('name','system','seed'))
        h,k = int(row['hits']),int(row['total'])
        if (not all((n,m,s)) or (n,m,s) in hits or k<=0 or not 0<=h<=k
            or totals.setdefault(n,k)!=k):
            raise ValueError('Check name, system, seed and counts')
        models.add(m)
        seeds.add(s)
        hits[n,m,s] = h
    names,models,seeds = sorted(totals),sorted(models),sorted(seeds)
    size = len(names)
    if target not in models or len(models)<2 or draws<2 or len(hits)!=size*len(models)*len(seeds):
        raise ValueError('Need a target, comparator and complete grid')
    k = np.array([totals[n] for n in names])
    h = np.array([[[hits[n,m,s] for s in seeds] for m in models] for n in names]).mean(axis=2)
    w = np.random.default_rng(seed).multinomial(size,np.full(size,1/size),size=draws)
    recall = 100*h.sum(axis=0)/k.sum()
    j = models.index(target)
    out = dict(names=size,mentions=int(k.sum()),target=target,draws=draws,bootstrap_seed=seed,
               recall_percent=dict(zip(models,recall.tolist())),differences_pp={})
    for i,m in enumerate(models):
        if i==j:
            continue
        d = h[:,j]-h[:,i]
        boot = 100*(w@d)/(w@k)
        out['differences_pp'][m] = dict(difference=float(recall[j]-recall[i]),
                                       ci95=np.percentile(boot,[2.5,97.5]).tolist())
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv')
    p.add_argument('--target',default='D')
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--draws',type=int,default=2000)
    a = p.parse_args()
    with open(a.csv,encoding='utf-8-sig',newline='') as f:
        print(json.dumps(analyze(csv.DictReader(f),a.target,a.seed,a.draws),indent=2))
