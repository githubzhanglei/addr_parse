"""Assign exact-span agreement labels and matched random controls."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from decode_archive import decode
from matched_lookup import read
from parse_hotline_spans import fill

def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()

def dump(path, obj):
    with path.open('xb') as stream:
        stream.write(pack(obj))

def encoded_counts(train, candidates):
    """Count windows in which each candidate is representable by the actual tokenizer."""
    from runtime_resources import enable_upstream, TOKENIZER
    enable_upstream()
    from transformers import BertTokenizerFast
    from data_processing.span_alignment_v2 import (tokenize_with_native_offsets,
        encode_half_open_span, CoordinateStabilityError)
    from silver_metrics import windows
    tokenizer = BertTokenizerFast.from_pretrained(str(TOKENIZER),do_lower_case=True,local_files_only=True)
    counts = Counter()
    for ident,text in train.items():
        k = hashlib.sha1(ident.encode()).hexdigest()[:10]
        if not candidates[k]:
            continue
        for off,w in windows(text):
            try:
                _,_,starts,ends = tokenize_with_native_offsets(tokenizer,w,128)
            except CoordinateStabilityError:
                continue
            for t,i,j in candidates[k]:
                if off<=i<j<=off+len(w) and encode_half_open_span(i-off,j-off,starts,ends) is not None:
                    counts[k,(t,i,j)] += 1
    return counts

def build(source, directory, original, out, counts_fn=None, seeds=(1234,2025,42)):
    if not source or source.keys()!=directory.keys() or source.keys()!=original.keys():
        raise ValueError('Training keys differ or empty')
    base = {k:set(map(tuple,x)) for k,x in source.items()}
    d,m = set(),set()
    for k,b in base.items():
        filled = set(map(tuple,directory[k]))
        if not b<=filled or any(x[0]!='road' for x in filled-b):
            raise ValueError('Expected source labels plus road gaps')
        roads = [tuple(x) for x in original[k] if x[0]=='road']
        d.update((k,x) for x in filled-b)
        m.update((k,x) for x in fill(b,roads)-b)
    agreed = d&m
    if not agreed:
        raise ValueError('No shared additions')
    def split(items,keep=False):
        y = {k:set(v) if keep else set() for k,v in base.items()}
        for k,x in items:
            y[k].add(x)
        return {k:sorted(v) for k,v in y.items()}
    counts = counts_fn(split(d|m)) if counts_fn else None
    if counts is not None and not agreed<=counts.keys():
        raise ValueError('The paper matched all agreed additions. Define a new target for non-encodable agreement labels.')
    out.mkdir(parents=True,exist_ok=False)
    stats = {}
    def describe(name,items):
        info = stats[name] = dict(added=len(items),shared=len(items&agreed),texts=len({k for k,x in items}))
        if counts is not None:
            info.update(encoded=len(items&counts.keys()),window_cells=sum(counts.get(x,0) for x in items))
            info['encoded_texts'] = len({k for k, x in items if counts.get((k, x), 0)})
    def emit(name,items):
        dump(out/(name+'.json'),dict(labels=split(items,True)))
        describe(name,items)
    emit('agreement',agreed)
    emit('model',m)
    dump(out/'ignore.json',dict(spans=split(d^m)))
    describe('directory',d)
    stats['disagreement'] = dict(directory_only=len(d-m),model_only=len(m-d))
    for seed in seeds:
        for code,pool in [('RD',d),('RM',m)]:
            order = sorted(pool,key=lambda v:hashlib.sha256(pack(['equal-count-v1',code,seed,v])).digest())
            sample = set(order[:len(agreed)])
            emit(f'{code}_{seed}',sample)
            if counts is not None:
                eligible = [x for x in order if counts.get(x,0)]
                strict = set(eligible[:len(agreed)])
                suffix = 'RX' if code=='RD' else 'RM_strict'
                if code=='RD' or sample!=strict:
                    emit(f'{suffix}_{seed}',strict)
    dump(out/'counts.json',stats)
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','directory','pool-scores','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--payload',type=Path,help='With model dependencies, check token boundaries and produce strict controls')
    args=p.parse_args()
    b=read(args.source)['labels']
    d=read(args.directory)['labels']
    m=decode(read(args.pool_scores))
    fn=None
    if args.payload:
        train=read(args.payload)['train']
        if len(train)!=len(b) or {hashlib.sha1(k.encode()).hexdigest()[:10] for k in train}!=b.keys():
            raise ValueError('Training payload keys differ')
        fn=lambda candidates:encoded_counts(train,candidates)
    print(json.dumps(build(b,d,m,args.out,fn),indent=2))

if __name__=='__main__':
    main()

