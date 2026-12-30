"""Descriptive presentation contrasts (S14) and initial paired tests (S16)."""
import csv
import json
import re
from collections import defaultdict

from diroex.data import sha, unpack
from diroex.pairs import holm, mcnemar, references
from diroex.scoring import label

SHAPES = ('reduced', 'full_target')
POSITIONS = ('chronological', 'back')
VIEWS = tuple((s, p) for p in POSITIONS for s in SHAPES)
RATES = re.compile(r'\b(?:\d+(?:\.\d+)?\s*(?:%|percent)|(?:seventy|twenty)[ -]five percent)', re.I)
TERMS = {'75%': {'75%', 'seventy-five percent'}, '25%': {'25%', 'twenty-five percent'}}


def changes(before, after):
    if before.keys() != after.keys():
        raise ValueError("Different trial populations")
    gains = sum(after[t] and not before[t] for t in before)
    losses = sum(before[t] and not after[t] for t in before)
    return gains, losses


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def cohort(path):
    groups = defaultdict(dict)
    trials = set()
    for row in records(path):
        match, truth, trial = row['positive'], row['truth'], row['trial']
        if trial in trials or truth in groups[match] or truth != (match == trial):
            raise ValueError(f'Invalid match: {trial}')
        groups[match][truth] = (trial, row['common'])
        trials.add(trial)
    for pair in groups.values():
        if pair.keys() != {True, False} or pair[True][1] != pair[False][1]:
            raise ValueError('Unpaired RQ3 control')
    samples = {}
    for n in (27, 43):
        sample = {trial: truth for pair in groups.values() for truth, (trial, common)
                  in pair.items() if n == 43 or common}
        if len(sample) != 2*n:
            raise ValueError(f'Expected {n} matched pairs')
        samples[n] = sample
    return samples


def cells(path, sample, views):
    data = {}
    for row in records(path):
        view = row['condition'] if 'condition' in row else (row['shape'], row['position'])
        key = row['trial'], view
        if key in data:
            raise ValueError(f'Duplicate response: {key}')
        data[key] = dict(row, verdict=label(row['answer'], 'prefix_only'))
    if data.keys() != {(t, v) for t in sample for v in views}:
        raise ValueError(f'Unexpected response population: {path}')
    return data


def reports(data, trials, view):
    return {t: data[t, view]['verdict'] == 'yes' for t in trials}


def extension(inputs, students, samples):
    rows, audit = [], []
    for arm in ('qwen', 'llama'):
        for model in students:
            size = 27 if model == 'falcon05' else 43
            data = cells(inputs/'extension'/arm/(model+'.jsonl'), samples[size], VIEWS)
            for n, sample in samples.items():
                if n > size:
                    continue
                group = dict(model=model, arm=arm, n=n)
                row = group.copy()
                detections = []
                for shape, position in VIEWS:
                    view = shape, position
                    caps = []
                    for truth in (True, False):
                        trials = [t for t in sample if sample[t] == truth]
                        values = reports(data, trials, view)
                        if truth:
                            detections.append(values)
                        elif any(values.values()):
                            raise ValueError(f'Unexpected S14 false alarm: {model}/{arm}/{view}')
                        caps.append(sum(data[t, view]['cap'] for t in trials))
                        audit.append(dict(**group, shape=shape, position=position, positive=truth,
                                          reports=sum(values.values()), capped=caps[-1],
                                          unclear=sum(data[t, view]['verdict']=='unclear' for t in trials)))
                    field = 'short' if shape == 'reduced' else 'full'
                    place = 'place' if position == 'chronological' else 'last'
                    row[f'cap_{field}_{place}'] = f'{caps[0]}/{caps[1]}'
                for name, i, j in [('A',0,1), ('B',2,3), ('C',1,3), ('D',0,2)]:
                    gains, losses = changes(detections[i], detections[j])
                    row[name] = f'{gains}/{losses}'
                rows.append(row)
    return sorted(rows, key=lambda r: r['n']), audit


def contrast(model, subset, effect, before, after):
    gains, losses = changes(before, after)
    return dict(model=model, subset=subset, effect=effect, n=len(before),
                before=sum(before.values()), after=sum(after.values()),
                gains=gains, losses=losses, p=mcnemar(gains, losses))


def cases(inputs, sample):
    tests = []
    for model, position in [('qwen4','chronological'), ('llama1','back')]:
        initial = cells(inputs/'initial'/(model+'.jsonl'), sample, VIEWS)
        conditions = ['original','without_diagnostics','reduced_plus_diagnostics']
        examples = ['example_no_rate', 'example_25']
        if model == 'llama1':
            conditions.extend(examples)
        fields = cells(inputs/'fields'/(model+'.jsonl'), sample, conditions)
        for truth, subset in [(True, 'positive'), (False, 'negative')]:
            trials = [t for t in sample if sample[t] == truth]
            views = {v: reports(initial, trials, v) for v in VIEWS}
            for pos in POSITIONS:
                tests.append(contrast(model, subset, 'full vs reduced '+pos,
                                      views['reduced', pos], views['full_target', pos]))
            for shape in SHAPES:
                tests.append(contrast(model, subset, 'last vs in place '+shape,
                                      views[shape, 'chronological'], views[shape, 'back']))
            for cond, shape in [('without_diagnostics','full_target'),
                                ('reduced_plus_diagnostics','reduced')]:
                tests.append(contrast(model, subset, cond, views[shape, position],
                                      reports(fields, trials, cond)))
        if model == 'llama1':
            for t in sample:
                if any(fields[t, c]['verdict'] != fields[t, 'original']['verdict'] for c in examples):
                    raise ValueError(f'Example changed verdict: {t}')
            for rate, terms in TERMS.items():
                mentions = {c: {t: bool(terms.intersection(RATES.findall(fields[t, c]['answer'])))
                                for t in sample} for c in ['original', *examples]}
                for cond in examples:
                    tests.append(contrast(model, 'prompt', rate+' '+cond,
                                          mentions['original'], mentions[cond]))
    if len(tests) != 28:
        raise ValueError('Expected the full family of 28 RQ3 tests')
    holm(tests)
    return tests


def presentation(root, output, students):
    reference = root/'results/reference_tables'
    if output.resolve() == reference.resolve():
        raise ValueError('Cannot overwrite reference tables')
    source = 'manifests/rq3_manifest.json'
    manifest = json.loads((root/source).read_text())
    unpack(root, output/'inputs', source)
    inputs = output/'inputs/rq3'
    samples = cohort(inputs/'cohort.jsonl')
    rows, audit = extension(inputs, students, samples)
    tests = cases(inputs, samples[43])
    for name, values, keys in [('s14', rows, ('model','arm','n')),
                               ('s16', tests, ('model','subset','effect'))]:
        path = reference/(name+'.csv')
        if sha(path) != manifest['references'][path.name]:
            raise ValueError(f'Changed reference: {name}')
        expected = references(path, keys)
        for row in values:
            key = tuple(str(row[k]) for k in keys)
            ref = expected.pop(key)
            for k, value in ref.items():
                if row[k] != (value if isinstance(row[k], str) else float(value)):
                    raise ValueError(f'{name} mismatch: {key}/{k}')
        if expected:
            raise ValueError(f'Incomplete table: {name}')
    for name, data in [('s14', rows), ('s16', tests), ('rq3_counts', audit)]:
        with (output/(name+'.csv')).open('w', newline='') as stream:
            columns = list(data[0])
            if name == 's14':
                columns = ['model', 'arm', 'n', 'A', 'B', 'C', 'D', 'cap_short_place',
                           'cap_full_place', 'cap_short_last', 'cap_full_last']
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
    print(f'Verified {len(rows)} S14 rows and {len(tests)} S16 paired tests.')
