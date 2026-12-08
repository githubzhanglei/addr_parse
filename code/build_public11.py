"""Map author-prepared public corpora to the eleven evaluation types; data are not distributed."""
import argparse,json
from pathlib import Path
from annot_common import MAP_GTBERT,to_annotation
MAP={**MAP_GTBERT,'subroad':'road','subroadno':'roadno'}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for split in ('train','dev'):
        out=[]
        for ds in ('CADD','GeoETA'):
            for r in json.loads((a.source/ds/(split+'.json')).read_text(encoding='utf-8')):
                spans=to_annotation({(l['type'],l['start_idx'],l['end_idx']+1) for l in r['labels']},MAP)
                out.append({'text':r['text'],'admin':r['admin'],'source':ds,'labels':[
                    {'start_idx':s,'end_idx':e-1,'type':t} for t,s,e in sorted(spans,key=lambda x:x[1])]})
        (a.output/(split+'.json')).write_text(json.dumps(out,ensure_ascii=False),encoding='utf-8')
        print(split,len(out))
if __name__=='__main__':main()
