"""Offline examples with invented strings and offsets."""
import csv, json, sys, tempfile
from pathlib import Path
import subprocess
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'code'))
from high_score import select
from road_errors import count_errors
from check_additions import check
from paired_sensitivity import read_rows
from group_influence import omit

r = ['road', 0, 3]
base = {'b': [], 'a': [], 'c': [['poi',0,3]], 'd': [], 'e': []}
scores = {'b': [[*r,2.0]], 'a': [[*r,1.0],[*r,2.00001]],
          'c': [[*r,5.0]], 'd': [[*r,4.0],['poi',0,4,1.0]],
          'e': [[*r,0.00001]]}
out, info = select(base,scores,count=1)
assert out['a']==[tuple(r)] and not out['b'] and out['c']==[('poi',0,3)]
assert info==dict(pool=2,added=1,texts=1,last=2.,next=2.)
assert select(base,scores,cutoff=2.)[1]['added']==2
try:
    select(base,scores,count=3)
except ValueError:
    pass
else:
    raise AssertionError("Impossible count accepted")

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p/'source').write_text(json.dumps(dict(labels=base)))
    (p/'scores').write_text(json.dumps(scores))
    subprocess.run([sys.executable,root/'code/high_score.py','--source',p/'source',
                    '--scores',p/'scores','--count','1','--output',p/'selected'],check=True)
    assert json.loads((p/'selected').read_text())['labels']['a']==[r]

rows = [dict(item='a',text='甲乙路口',gold=[r]),dict(item='b',text='丙丁巷口',gold=[['road',0,4]])]
z = check(rows,base,scores,{'甲乙路'},2.)
assert z['agreement']['correct']==z['matched']['both']['correct']==1
assert z['fixed']['high_only']['errors']=={'road_boundary':1}
y = count_errors([dict(item='a',gold=[r,['road',4,6],['poi',7,10],['town',11,15],['poi',16,18]])],
                 {'a':[r,['road',4,5],['road',8,10],['road',12,14],['road',16,18],['road',18,20]]})
assert y['road_tp']==1 and y['road_fp']==5 and y['road_fn']==1
assert all(y[k]==1 for k in ['wrong_type_exact','road_boundary','poi_overlap','other_overlap','no_overlap'])
with (root/'examples/paired_counts.csv').open(encoding='utf-8-sig',newline='') as stream:
    delta = omit(read_rows(csv.DictReader(stream)), 'D','C')
    assert delta['minimum'] <= delta['omit_largest'] <= delta['maximum']
print("Score ranking, agreement diagnostics, boundary counts and group exclusions passed.")

