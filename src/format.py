"""Fixed-target training format comparison for Qwen3-0.6B."""
import csv
import hashlib
import json
from collections import Counter
from itertools import product

from diroex.data import sha, unpack
from diroex.pairs import references
from diroex.rq1 import cohort, INSERTED, REMOVED, rq1_outcomes
from diroex.scoring import label

ENGINES = ('transformers_nf4', 'transformers_bf16', 'vllm_bf16')
SEEDS = (42, 43, 44)
ARMS = ('context', 'steps')
SIZES = {INSERTED: 117, REMOVED: 66}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def records(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def training(folder, plan, manifest):
    rows = plan['train_rows']
    if digest(rows) != manifest['train'] or digest(plan['eval_rows']) != manifest['validation']:
        raise ValueError('Unexpected training or validation order')
    slots = records(folder/'positions.jsonl')
    positions = {s['position'] for s in slots}
    if (len(slots) != 28 or len(positions) != 28 or not positions <= set(range(10000))
            or Counter(s['truth'] for s in slots) != {'yes': 14, 'no': 14}):
        raise ValueError('Invalid fixed-target selection')
    selected = rows[:10000]
    for s in slots:
        i, rank = s['position'], s['rank']
        if not 0 <= rank < len(rows) or rows[i]['key'] != s['previous'] or rows[rank]['key'] != s['source']:
            raise ValueError(f'Unexpected training source at {i}')
        selected[i] = rows[rank]
    if (len({selected[i]['trial'] for i in positions}) != 28 or
            sum(s['previous'] != s['source'] for s in slots) != 24):
        raise ValueError('Unexpected number of episodes or replacements')
    traces = {arm: records(folder/f'trace_{arm}.jsonl') for arm in ARMS}
    if any([x[0] for x in trace] != [r['row'] for r in selected] for trace in traces.values()):
        raise ValueError('Training order differs from the fixed plan')
    if [x[1] for x in traces['context']] != [x[1] for x in traces['steps']]:
        raise ValueError('Training targets differ')
    changed = {i for i, (a, b) in enumerate(zip(*traces.values(), strict=True)) if a[2] != b[2]}
    if changed != positions:
        raise ValueError('Unexpected training input changes')
    hashes = {arm: digest(trace) for arm, trace in traces.items()}
    adapters = {}
    for run in manifest['training']:
        key = run['seed'], run['arm']
        if (key in adapters or run['trace'] != hashes[run['arm']] or
                run['order'] != digest([r['row'] for r in selected])):
            raise ValueError(f'Training trace mismatch: {key}')
        adapters[key] = run['adapter']
    if set(adapters) != set(product(SEEDS, ARMS)) or len(set(adapters.values())) != 6:
        raise ValueError('Expected six distinct adapters')
    return adapters


def outcomes(folder, manifest, adapters, pairs):
    ids = {pid for variants in pairs.values() for pid in variants.values()}
    events, solved = [], {}
    for engine, seed, arm in product(ENGINES, SEEDS, ARMS):
        key = f'{engine}/{arm}_{seed}'
        if manifest['outputs'][key]['adapter'] != adapters[seed, arm]:
            raise ValueError(f'Adapter mismatch: {key}')
        rows = records(folder/(key+'.jsonl'))
        by_id = {r['id']: r for r in rows}
        if len(rows) != len(ids) or by_id.keys() != ids:
            raise ValueError(f'Unexpected answer population: {key}')
        for (kind, trial), variants in pairs.items():
            original, injected = (by_id[variants[v]] for v in ('original', 'injected'))
            a, b = (label(r['answer'], 'prefix_only') for r in (original, injected))
            outcome = rq1_outcomes(a, b, kind)
            if outcome['false_alarm']:
                raise ValueError(f'Unexpected false alarm: {key}/{trial}')
            solved[engine, seed, arm, kind, trial] = outcome['correct_pair']
            events.append(dict(engine=engine, seed=seed, arm=arm, kind=kind, trial=trial,
                               original=a, injected=b, cap_original=original['cap'],
                               cap_injected=injected['cap'], false_alarm=outcome['false_alarm'],
                               detection=outcome['detection'], correct=outcome['correct_pair']))
    return events, solved


def comparisons(pairs, solved):
    groups = {kind: [t for k, t in pairs if k == kind] for kind in SIZES}
    scores, agreement = [], []
    for engine, seed, kind in product(ENGINES, SEEDS, SIZES):
        before, after = ({t for t in groups[kind] if solved[engine, seed, arm, kind, t]}
                         for arm in ARMS)
        scores.append(dict(engine=engine, seed=seed, kind=kind, n=len(groups[kind]),
                           context=len(before), steps=len(after), gains=len(after-before),
                           losses=len(before-after)))
    for seed, arm, kind in product(SEEDS, ARMS, SIZES):
        counts = Counter()
        for trial in groups[kind]:
            nf, bf, vl = (solved[e, seed, arm, kind, trial] for e in ENGINES)
            if nf != vl:
                counts['disagreements'] += 1
                counts['bf16_like_nf4' if bf == nf else 'bf16_like_vllm'] += 1
            elif bf != nf:
                counts['changed_agreements'] += 1
        fields = ('disagreements', 'bf16_like_nf4', 'bf16_like_vllm', 'changed_agreements')
        agreement.append(dict(seed=seed, arm=arm, kind=kind, n=len(groups[kind]),
                              **{k: counts[k] for k in fields}))
    return scores, agreement


def comparison(root, output):
    reference = root/'results/reference_tables'
    if output.resolve() == reference.resolve():
        raise ValueError('Cannot overwrite reference tables')
    inputs = output/'inputs'
    source = 'manifests/format_manifest.json'
    manifest = json.loads((root/source).read_text())
    unpack(root, inputs, source)
    unpack(root, inputs, 'manifests/generation_inputs_manifest.json')
    plan = json.loads((inputs/'tmp/train_v3_20261017/plan.json').read_text())
    adapters = training(inputs/'format', plan, manifest)
    all_pairs, groups, _ = cohort(inputs/'tmp/eval_v3_20261019/injections_ablation.jsonl')
    pairs = {key: v for key, v in all_pairs.items()
             if groups[key] in ('shortened_navigation', 'shortened_manipulation', 'all_shortened')}
    if Counter(k for k, t in pairs) != SIZES:
        raise ValueError('Expected 117 insertion and 66 removal pairs')
    events, solved = outcomes(inputs/'format', manifest, adapters, pairs)
    scores, agreement = comparisons(pairs, solved)
    for name, rows, keys in [('format', scores, ('engine','seed','kind')),
                             ('format_agreement', agreement, ('seed','arm','kind'))]:
        path = reference/(name+'.csv')
        if sha(path) != manifest['references'][path.name]:
            raise ValueError(f'Changed reference: {name}')
        expected = references(path, keys)
        for row in rows:
            key = tuple(str(row[k]) for k in keys)
            if expected.pop(key) != {k: str(v) for k, v in row.items()}:
                raise ValueError(f'{name} mismatch: {key}')
        if expected:
            raise ValueError(f'Incomplete table: {name}')
    for name, rows in [('format', scores), ('format_agreement', agreement), ('format_pairs', events)]:
        with (output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Verified six traces, 28 changed inputs and {len(events)} paired outcomes.')
