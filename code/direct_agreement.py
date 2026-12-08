"""Apply both gap rules to the same source predictions at inference."""
import argparse,json
from pathlib import Path
from matched_lookup import read,write,keyed,complete
from parse_hotline_spans import fill

def combine(text,source,m0,roads):
    base=set(map(tuple,source))
    d=set(complete(text,source,roads))
    m=fill(base,[tuple(x) for x in m0 if x[0]=='road'])
    return sorted(d&m)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('payload','source','model','roads','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    texts=keyed(read(a.payload)['eval400'],'key','text')
    source=keyed([json.loads(s) for s in a.source.read_text(encoding='utf8').splitlines() if s.strip()],'id','spans')
    m0=read(a.model)['pred']
    roads={x for x in read(a.roads)['roads'] if len(x)>=3}
    if texts.keys()!=source.keys() or texts.keys()!=m0.keys():
        raise ValueError('Expected matching evaluation keys')
    write(a.output,dict(pred={k:combine(t,source[k],m0[k],roads) for k,t in texts.items()}))

