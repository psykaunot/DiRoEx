"""Compute BERTScore for native answers against teacher references on GPU.

Uses English RoBERTa-large, layer 17, with baseline rescaling. Inputs are
truncated at 512 tokens; the script reports how many answers exceed this limit.

Input: <work>/native_test.jsonl, where <work> is the launcher --work directory.
Generate it with src/experiments/student_answers.py, using the native command:
    python -m diroex.run launch --work <work> --data-root <data> student_answers native --split test
This requires the prepared dataset, tokenizer length checks and exposure registry.
Use the same --work directory when launching bertscore_native.

References come from this file's teacher_answer field (Qwen3-8B), or from
--reference-answers for another teacher, such as Llama-3.1-8B. The native file
is required in both cases to identify the test answers.
"""
import argparse
import json
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

import numpy as np

from diroex.experiments.evaluation import PREFIX, ROOT, standardised_slope


def answers_of(path, teacher):
    rows = {}
    for line in path.open():
        r = json.loads(line)
        rows[r['id']] = PREFIX.sub('', r['answer']).strip() if teacher else r['answer']
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--answers', type=Path, required=True)
    p.add_argument('--reference-answers', type=Path)
    p.add_argument('--sizes', type=Path, default=ROOT/'model_sizes.json')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    from bert_score import BERTScorer
    native = {r['id']: r for r in map(json.loads, (ROOT/'native_test.jsonl').open())}
    if args.reference_answers:
        reference = answers_of(args.reference_answers, teacher=True)
    else:
        reference = {i: r['teacher_answer'] for i, r in native.items()}
    params = {m['model_id']: m['parameters'] for m in json.loads(args.sizes.read_text())}
    scorer = BERTScorer(lang='en', rescale_with_baseline=True)
    report = dict(settings=dict(lang='en', model=scorer.model_type, num_layers=scorer.num_layers, rescale_with_baseline=True,
                                reference=str(args.reference_answers or 'native_test.jsonl teacher_answer')), models={})
    for path in sorted(args.answers.glob('*/answers.jsonl')):
        first = json.loads(path.open().readline())
        role = 'teacher' if 'adapter' not in first else 'base' if first['adapter'] == 'none' else 'student'
        answers = answers_of(path, role == 'teacher')
        ids = [i for i in native if i in answers and i in reference]
        if not ids:
            continue
        cands, refs = [answers[i] for i in ids], [reference[i] for i in ids]
        f1 = scorer.score(cands, refs)[2].numpy()
        long = sum(len(scorer._tokenizer(t)['input_ids']) > 512 for t in cands+refs)
        report['models'][path.parent.name] = dict(role=role, model_id=first['model_id'], answers=len(ids),
                                                  bertscore_f1=float(np.mean(f1)), over_512_tokens=long)
        print(path.parent.name, len(ids), round(float(np.mean(f1)), 4), long, flush=True)
    families = {'qwen': 'Qwen/Qwen3-', 'falcon': 'tiiuae/Falcon-H1-', 'llama': 'meta-llama/Llama-3.2-'}
    report['H3_bertscore'] = {}
    for fam, prefix in families.items():
        points = [(params[m['model_id']], m['bertscore_f1']) for n, m in report['models'].items()
                  if m['role'] == 'student' and m['model_id'].startswith(prefix) and 'Deep' not in m['model_id'] and n != 'qwen06_20k']
        report['H3_bertscore'][fam] = standardised_slope(points)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report['H3_bertscore']))


if __name__ == '__main__':
    main()
