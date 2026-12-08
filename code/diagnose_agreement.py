"""Count road retention and transfer of correct and incorrect proposed additions."""
import argparse,json
from collections import Counter
from pathlib import Path
from matched_lookup import read,keyed,complete
from parse_hotline_spans import fill

def roads(spans):
    return {tuple(x) for x in spans if x[0]=='road'}

def diagnose(rows,source,m0,student,names):
    ids={r['item'] for r in rows}
    if len(ids)!=len(rows) or any(set(x)!=ids for x in (source,m0,student)):
        raise ValueError('Expected the same unique evaluation keys')
    c=Counter()
    for row in rows:
        k=row['item']
        g=roads(row['gold'])
        original=roads(m0[k])
        out=roads(student[k])
        base=set(map(tuple,source[k]))
        d=set(complete(row['text'],base,names))-base
        m=fill(base,original)-base
        c.update(original_correct=len(original&g),kept=len(original&g&out),
                 lost=len((original&g)-out),new_correct=len((out&g)-original))
        for name,items in [('shared',d&m),('directory_only',d-m),('model_only',m-d)]:
            for result,part in [('correct',items&g),('incorrect',items-g)]:
                key=name+'_'+result
                c[key]+=len(part)
                c[key+'_repeated']+=len(out&part)
    return dict(c)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('annotated','source','model','student','roads'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    source=keyed([json.loads(s) for s in a.source.read_text(encoding='utf8').splitlines() if s.strip()],'id','spans')
    print(json.dumps(diagnose(read(a.annotated),source,read(a.model)['pred'],read(a.student)['pred'],
                              {x for x in read(a.roads)['roads'] if len(x)>=3}),indent=2))

