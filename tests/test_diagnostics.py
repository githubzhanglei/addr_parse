"""Offline checks with invented strings and two independent strata."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from selection_audit import selection, paired, errors

r = ('road', 0, 3)
long = ('road', 0, 4)
texts = dict(a='ABCD', b='XYZ', c='ABC', d='ABC')
source = dict(a=[], b=[], c=[], d=[('poi', 0, 1)])
model = {k: [r] for k in texts}
roads = {'ABC', 'ABCD'}
high = dict(source, a=[r])
train = selection(texts, source, model, roads, high=high)
assert train['n'] == [3, 2, 1]
assert train['high_only'] == dict(n=1, literal=1)
ev = selection(texts, source, model, roads, gold=dict(source, a=[long], c=[r]))
assert ev['n'] == train['n'] and ev['hit'] == [1, 1, 1]
assert errors({long}, [r]) == [1, 1, 1, 0]
assert errors({('poi', 0, 3)}, [r]) == [0, 1, 0, 0]
rows = [dict(item=k, stratum=k, gold=[long]) for k in 'ab']
good = {k: [long] for k in 'ab'}
bad = {k: [r] for k in 'ab'}
result = paired(rows, [(good, bad), (good, good)])
assert result['delta'] == [-1, -1, -1, 1]
assert result['paired95'] == [result['delta']]*2
print('Diagnostics passed')
