"""Paired NF4 comparisons for Figure 4 and Tables S11 and S15."""
import csv
import hashlib
import json

import numpy as np

from diroex.data import sha, unpack
from diroex.pairs import VARIANTS, holm, mcnemar, answers, pair_outcomes, prompts, references
from diroex.scoring import label, revised_polarity

ARMS = ('base', 'qwen', 'llama')
# Figure annotations, not exclusions from either calculation.
ORIGINAL_NA = {'qwen06', 'falcon05', 'llama1'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def outcomes(inputs, models, pairs, ids, reference):
    rows, summaries, vectors = [], [], {}
    for model in models:
        for arm in ARMS:
            texts = answers(inputs/arm/'ablation'/model/'answers.jsonl', ids)
            verdicts = {}
            for trial, variants in pairs.items():
                for variant, key in variants.items():
                    text = texts[key]
                    ref = reference.pop((model, arm, trial, variant))
                    if digest(text.encode()) != ref['answer_sha256']:
                        raise ValueError(f'Answer mismatch: {model}/{arm}/{key}')
                    labels = dict(original=label(text, 'prefix_only'), revised=revised_polarity(text))
                    if any(value != ref[rule] for rule, value in labels.items()):
                        raise ValueError(f'Verdict mismatch: {model}/{arm}/{key}')
                    verdicts[key] = labels
            for rule in ('original', 'revised'):
                group = dict(model=model, arm=arm, rule=rule)
                results = []
                for trial, variants in pairs.items():
                    result = pair_outcomes(*(verdicts[variants[v]][rule] for v in VARIANTS))
                    rows.append(dict(**group, trial=trial, **result))
                    results.append(result)
                vector = np.array([r['correct_pair'] for r in results], dtype=float)
                vectors[model, arm, rule] = vector
                totals = {k: sum(r[k] for r in results) for k in results[0]
                          if isinstance(results[0][k], bool)}
                summaries.append(dict(**group, n=len(vector), **totals,
                                      percent=100 * float(vector.mean()),
                                      original_na=arm == 'base' and model in ORIGINAL_NA))
    if reference:
        raise ValueError('Unexpected reference answers')
    return rows, summaries, vectors


def interval(values, draws):
    return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def contrasts(models, vectors, draws):
    estimates, tests = [], []
    for model in models:
        base = vectors[model, 'base', 'revised']
        old_base = vectors[model, 'base', 'original']
        for teacher in ARMS[1:]:
            student = vectors[model, teacher, 'revised']
            delta = student - base
            old_delta = vectors[model, teacher, 'original'] - old_base
            gains, losses = int((delta > 0).sum()), int((delta < 0).sum())
            counts = dict(model=model, teacher=teacher, n=len(base))
            changes = dict(gains=gains, losses=losses)
            lo, hi = interval(base, draws)
            dl, dh = interval(delta, draws)
            ol, oh = interval(old_delta, draws)
            bl, bh = interval(old_base, draws)
            estimates.append(dict(**counts, base=int(base.sum()), student=int(student.sum()),
                                  **changes, base_low=lo, base_high=hi, delta=float(delta.mean()),
                                  delta_low=dl, delta_high=dh, original_low=ol, original_high=oh,
                                  original_base_low=bl, original_base_high=bh))
            tests.append(dict(**counts, before=int(base.sum()), after=int(student.sum()),
                              **changes, p=mcnemar(gains, losses)))
    tests.sort(key=lambda r: r['p'])
    holm(tests)
    return estimates, tests


def parity(path, rows):
    expected = references(path, ('model', 'teacher'))
    for row in rows:
        key = row['model'], row['teacher']
        ref = expected.pop(key)
        if ref.keys() != row.keys():
            raise ValueError(f'Column mismatch: {path}')
        for k, value in row.items():
            target = ref[k] if isinstance(value, str) else float(ref[k])
            if value != target:
                raise ValueError(f'{path.name} {key} {k}: {value} != {target}')
    if expected:
        raise ValueError(f'Missing comparisons: {path}')


def comparison(root, output, models):
    tables = root/'results/reference_tables'
    if output.resolve() == tables.resolve():
        raise ValueError('The output directory cannot be the reference directory')
    inputs = output/'inputs'
    unpack(root, inputs)
    source = 'manifests/rq2_manifest.json'
    unpack(root, inputs, source)
    manifest = json.loads((root/source).read_text())
    for name in ('rq2_pairs.csv', 's11_nf4_42.csv', 'mcnemar_nf4_42.csv'):
        if sha(tables/name) != manifest['references'][name]:
            raise ValueError(f'Changed reference: {name}')
    pairs, ids = prompts(inputs/'injections_ablation.jsonl')
    draws = np.random.default_rng(20261105).integers(0, len(pairs), size=(2000, len(pairs)))
    if digest('\n'.join(pairs).encode()) != manifest['trials_sha256']:
        raise ValueError('Episode order differs from the original preflight')
    if digest(draws.astype('<i8').tobytes()) != manifest['draws_sha256']:
        raise ValueError('Bootstrap draws differ from S11')
    reference = references(tables/'rq2_pairs.csv', ('model', 'arm', 'trial', 'variant'))
    n_answers = len(reference)
    rows, summary, vectors = outcomes(inputs, models, pairs, ids, reference)
    estimates, tests = contrasts(models, vectors, draws)
    parity(tables/'s11_nf4_42.csv', estimates)
    parity(tables/'mcnemar_nf4_42.csv', tests)
    for name, data in [('rq2_pairs', rows), ('figure4', summary),
                       ('s11_nf4_42', estimates), ('mcnemar_nf4_42', tests)]:
        with (output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f'Verified {n_answers} answers under both rules and {len(tests)} S11/S15 contrasts.')
