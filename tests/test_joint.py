"""Offline agreement example. Offsets refer to invented strings."""
from pathlib import Path
import json,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from joint_labels import build,decode
from direct_agreement import combine
from local_groups import enrich

texts={'a':'甲乙路','b':'丙丁路','c':'戊己路','d':'庚辛路'}
roads=set(texts.values())
r=('road',0,3)
base={k:[] for k in texts}
base['d']=[('poi',0,3)]
directory={'a':[r],'b':[r],'c':[r],'d':base['d']}
m=decode({'a':[[*r,1]],'b':[[*r,0]],'c':[['road',1,3,1]],'d':[[*r,1]]})
def fake_boundaries(opts):
    # Simulate a tokenizer that cannot encode one candidate.
    return {(k,x):1 for k,v in opts.items() for x in v if k!='b'}
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'labels'
    stats=build(base,directory,m,p,fake_boundaries)
    load=lambda name:json.loads((p/(name+'.json')).read_text())
    expected={'a':[list(r)],'b':[],'c':[],'d':[['poi',0,3]]}
    assert load('agreement')['labels']==expected
    assert load('ignore')['spans']=={'a':[],'b':[list(r)],'c':[list(r),['road',1,3]],'d':[]}
    for k in texts:
        assert list(map(list,combine(texts[k],base[k],m[k],roads)))==expected[k]
    for seed in (1234,2025,42):
        for name in ('RD','RM','RX'):
            assert stats[f'{name}_{seed}']['added']==1
        assert stats[f'RX_{seed}']['encoded']==1
    assert stats==build(base,directory,m,p.parent/'again',fake_boundaries)
    print('Joint labels and direct predictions:',expected)
    print('Disagreement mask:',load('ignore')['spans'])
rows=[dict(item='x',stratum='test',gold=[],text='a')]
assert enrich(['A'],rows)[0]['near']==0 and enrich(['A'],rows,True)[0]['near']==1
print('Agreement, negative mask positions, sampling, direct inference and overlap checks passed.')

