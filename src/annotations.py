"""Agreement between the two human annotators on 216 answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def agreement(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError('Expected equally sized nonempty label sets')
    n=len(a); same=sum(x==y for x,y in zip(a,b));ca,cb=Counter(a),Counter(b)
    observed=same/n;chance=sum(ca[k]*cb[k] for k in ca.keys()|cb.keys())/n**2
    return dict(n=n,agree=same,agreement_percent=100*observed,
                kappa=(observed-chance)/(1-chance) if chance<1 else None,
                rater_a_counts=dict(ca),rater_b_counts=dict(cb))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('outputs/annotations.json'))
    args=p.parse_args()
    folder=args.root/'data/annotations'
    provenance=json.loads((args.root/'manifests/annotation_export.json').read_text())
    for name,digest in provenance['outputs'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Annotation file changed: {name}')
    rows=json.loads((folder/'labels.json').read_text()); results={}
    for metric in ('correctness','relevance','extras'):
        a=[r['rater_a'][metric] for r in rows]
        b=[r['rater_b'][metric] for r in rows]
        if None in a+b:
            raise ValueError('Missing annotation label')
        results[metric]=agreement(a,b)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({m:round(v['agreement_percent'],2) for m,v in results.items()}))


if __name__=='__main__':
    main()
