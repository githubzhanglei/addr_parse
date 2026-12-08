"""Offline fictional-input checks; these are not paper-result reproduction tests."""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from annot_common import to_annotation,MAP_GTBERT,score
from parse_hotline_spans import fill,road_candidates
from silver_metrics import windows
from e_calibrated import platt,sigmoid,fit,fixed_point,decode,load_items
import numpy as np
def main():
    roads=set(json.loads((ROOT/'examples/fictional_roads.json').read_text(encoding='utf-8'))['roads'])
    rows=[json.loads(x) for x in (ROOT/'examples/fictional_work_orders.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows)==15 and len(roads)==30
    for row in rows:
        result=fill(set(),road_candidates(row['text'],roads))
        assert result==set(map(tuple,row['gold']))
    assert fill({('poi',0,4)},{('road',0,3),('road',5,8),('road',5,7)})=={('poi',0,4),('road',5,8)}
    assert to_annotation({('subpoi',0,2),('poi',2,4)},MAP_GTBERT)=={('poi',0,4)}
    assert [o for o,_ in windows('x'*180)]==[0,50,100]
    x=np.linspace(-3,3,4000); y=(np.random.default_rng(0).random(4000)<sigmoid(2*x-1)).astype(float)
    assert np.allclose(platt(x,y),[2,-1],atol=0.3)
    scores=json.loads((ROOT/'examples/fictional_scores.json').read_text())
    calibration=load_items(ROOT/'examples/calibration.json')
    params,_=fit(scores,calibration); tau,trace=fixed_point(scores,params,calibration)
    assert 0<=tau<=0.5 and len(trace)<=10
    for row in load_items(ROOT/'examples/evaluation.json'):
        assert decode(scores,row['key'],params,tau)==row['gold']
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)/'calibration.json'
        subprocess.run([sys.executable,str(ROOT/'code/e_calibrated.py'),'--scores',str(ROOT/'examples/fictional_scores.json'),
                        '--calibration',str(ROOT/'examples/calibration.json'),'--evaluate',str(ROOT/'examples/evaluation.json'),
                        '--output',str(out)],check=True)
        assert json.loads(out.read_text())['all_f1']==100.0
        subprocess.run([sys.executable,str(ROOT/'code/evaluate.py'),'--input',str(ROOT/'examples/metrics.json')],check=True)
    print('FICTIONAL_SMOKE_OK: windows, type mapping, B1 road fill, Platt fit, F1/2 iteration, metrics, bootstrap')
if __name__=='__main__':main()
