"""Paired bootstrap intervals for four-type, road and point of interest (POI) F1.

Each analysis reports the target minus each comparator in F1 points. All
metrics, systems and fitted seeds share the same draws within an analysis.

One evaluation set per CSV. Supply every item x system x seed x type, including
zero counts. Counts must refer to identical gold labels. A cluster is a connected
component of texts sharing a gold road, POI or community string, with isolated
texts assigned singleton clusters. near=1 marks character trigram set Jaccard
similarity >= 0.8 to at least one training text. No text or names are needed.
"""
import argparse, csv, json
import numpy as np

TYPES = ('road', 'poi', 'community', 'roadno')


def read_rows(rows):
    counts, meta, gold, models, seeds = {}, {}, {}, set(), set()
    for r in rows:
        i, m, s, t = (r[k] for k in ('item','system','seed','type'))
        info = (r['stratum'], r['cluster'], int(r['near']))
        vals = tuple(int(r[k]) for k in ('tp','pred','gold'))
        key = i,m,s,t
        if (not all((i,m,s,info[0],info[1])) or info[-1] not in (0,1)
            or t not in TYPES or key in counts or min(vals)<0 or vals[0]>min(vals[1:])):
            raise ValueError('Invalid labels, counts or duplicate row')
        if info != meta.setdefault(i,info) or vals[2] != gold.setdefault((i,t),vals[2]):
            raise ValueError('Inconsistent item metadata or gold counts')
        counts[key] = vals
        models.add(m)
        seeds.add(s)
    items, models, seeds = sorted(meta), sorted(models), sorted(seeds)
    if len(models)<2 or len(counts) != len(items)*len(models)*len(seeds)*len(TYPES):
        raise ValueError('Need at least two systems and a complete grid')
    x = np.array([counts[i,m,s,t] for i in items for m in models for s in seeds
                  for t in TYPES],float).reshape(len(items),len(models),len(seeds),len(TYPES),3)
    return models, seeds, [meta[i] for i in items], x


def f1(x):
    # Sum counts over sampled items before scoring, then average fitted seeds.
    return (200*x[...,0]/np.maximum(1,x[...,1]+x[...,2])).mean(axis=-1)


def resample(x, strata, draws, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((draws,len(x)))
    for name in sorted(set(strata)):
        ix = np.flatnonzero(np.asarray(strata)==name)
        n = len(ix)
        w[:,ix] = rng.multinomial(n,np.full(n,1/n),size=draws)
    return f1((w @ x.reshape(len(x),-1)).reshape((draws,)+x.shape[1:]))


def analyze(models, seeds, meta, counts, target='D', seed=20261123, draws=2000):
    if target not in models or draws<2:
        raise ValueError('Check target or number of bootstrap draws')
    j = models.index(target)
    # Axes: item, metric, model, fitted seed, count.
    metrics = {'four_type': counts.sum(axis=3),
               'road': counts[:, :, :, TYPES.index('road'), :],
               'poi': counts[:, :, :, TYPES.index('poi'), :]}
    x = np.stack(list(metrics.values()),axis=1)
    strata, cluster, near = map(np.asarray,zip(*meta))
    groups, inv, sizes = np.unique(cluster,return_inverse=True,return_counts=True)
    grouped = np.zeros((len(groups),)+x.shape[1:])
    np.add.at(grouped,inv,x)
    out = dict(target=target,seeds=seeds,bootstrap_seed=seed,draws=draws,
               n_items=len(x),n_near=int(near.sum()),n_clusters=len(groups),
               largest_cluster=int(sizes.max()),analyses={})
    for method,xx,ss in [('all',x,strata), ('omit_near',x[near==0],strata[near==0]),
                         ('cluster',grouped,['all']*len(groups))]:
        if not len(xx):
            raise ValueError('No items remain')
        obs = f1(xx.sum(axis=0))
        reps = resample(xx,ss,draws,seed)
        result = out['analyses'][method] = {}
        for k,metric in enumerate(metrics):
            block = result[metric] = {}
            for l,m in enumerate(models):
                if l==j:
                    continue
                ci = np.percentile(reps[:,k,j]-reps[:,k,l],[2.5,97.5])
                block[m] = dict(target_f1=float(obs[k,j]),baseline_f1=float(obs[k,l]),
                                difference=float(obs[k,j]-obs[k,l]),ci95=ci.tolist())
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('csv',help='complete count table from span_counts.py')
    p.add_argument('--target',default='D',help='system compared against all other systems')
    p.add_argument('--seed',type=int,default=20261123,help='bootstrap random seed')
    p.add_argument('--draws',type=int,default=2000,help='bootstrap draws per analysis')
    args = p.parse_args()
    with open(args.csv,encoding='utf-8-sig',newline='') as f:
        data = read_rows(csv.DictReader(f))
    print(json.dumps(analyze(*data,target=args.target,seed=args.seed,draws=args.draws),indent=2))
