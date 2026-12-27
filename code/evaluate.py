"""Exact typed character-span metrics and paired text bootstrap from user-supplied JSON."""
import argparse,json
from pathlib import Path
import numpy as np
from annot_common import score
def f1(c):
    return 200*c[...,0]/np.maximum(c[...,1]+c[...,2],1)
def paired_bootstrap(rows,seed=20261020,replicates=2000):
    a=np.array([[len(set(map(tuple,r['gold'])) & set(map(tuple,r['prediction_a']))),len(r['prediction_a']),len(r['gold'])] for r in rows],float)
    b=np.array([[len(set(map(tuple,r['gold'])) & set(map(tuple,r['prediction_b']))),len(r['prediction_b']),len(r['gold'])] for r in rows],float)
    weights=np.random.default_rng(seed).multinomial(len(rows),np.full(len(rows),1/len(rows)),size=replicates)
    delta=f1(weights@b)-f1(weights@a)
    return {'difference':float(f1(b.sum(0))-f1(a.sum(0))),'ci95':np.percentile(delta,[2.5,97.5]).tolist()}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--seed',type=int,default=20261020,help='Paired text resampling seed (B minus A)')
    ap.add_argument('--draws',type=int,default=2000)
    a=ap.parse_args()
    if a.draws<1: ap.error('Draws must be positive')
    rows=json.loads(Path(a.input).read_text(encoding='utf-8'))
    if not rows: raise ValueError('Evaluation input is empty')
    out=score([(set(map(tuple,r['gold'])),set(map(tuple,r['prediction']))) for r in rows])
    if all('prediction_a' in r and 'prediction_b' in r for r in rows):
        out['paired_bootstrap']=paired_bootstrap(rows,a.seed,a.draws)
    print(json.dumps(out))
if __name__=='__main__':main()
