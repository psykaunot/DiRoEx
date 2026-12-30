"""Table 9 and S13: archived 10,000-update runs on steps-only insertion pairs."""
import csv
import json
from diroex.data import sha, unpack
from diroex.pairs import answers, pair_outcomes, prompts, references
from diroex.scoring import revised_polarity

SEEDS = (42, 43, 44)
COMBINATIONS = (
    ('falcon3', 'qwen'),
    ('falcon3', 'llama'),
    ('qwen17', 'qwen'),
    ('llama1', 'llama'),
    ('qwen06', 'qwen'),
)


def seed_outcomes(pairs, texts):
    results = {}
    for trial, variants in pairs.items():
        negative = revised_polarity(texts[variants['original']])
        positive = revised_polarity(texts[variants['injected']])
        results[trial] = pair_outcomes(negative, positive)
    return results


def stability(runs):
    if set(runs) != set(SEEDS):
        raise ValueError('Expected training seeds 42, 43 and 44')
    trials = runs[42].keys()
    if len(trials) != 149 or any(run.keys() != trials for run in runs.values()):
        raise ValueError('Expected the same 149 trials at each seed')
    successes = misses = 0
    for trial in trials:
        outcomes = [runs[seed][trial]['correct_pair'] for seed in SEEDS]
        successes += all(outcomes)
        misses += not any(outcomes)
    return dict(always_correct=successes, always_incorrect=misses,
                stable=successes + misses, variable=len(trials) - successes - misses)


def sources(inputs, model, arm):
    paths = {'base': inputs/'base'/'ablation'/model, 42: inputs/arm/'ablation'/model}
    for seed in (43, 44):
        if (model, arm) == ('qwen06', 'qwen'):
            paths[seed] = inputs/'controls'/'ablation'/f'seed{seed}'
        else:
            paths[seed] = inputs/'seeds'/arm/model/str(seed)
    return {run: path/'answers.jsonl' for run, path in paths.items()}


def tables(inputs):
    pairs, ids = prompts(inputs/'injections_ablation.jsonl')
    main, supplement, details, summary, events = [], [], [], [], []
    for model, arm in COMBINATIONS:
        key = dict(model=model, arm=arm)
        runs = {}
        scores = dict(key)
        for run, path in sources(inputs, model, arm).items():
            outcomes = seed_outcomes(pairs, answers(path, ids))
            totals = {metric: sum(row[metric] for row in outcomes.values())
                      for metric in ('correct_pair', 'detection', 'false_alarm',
                                     'unclear_original', 'unclear_injected')}
            summary.append(dict(**key, run=run, n=len(outcomes), **totals))
            for trial, result in outcomes.items():
                events.append(dict(**key, run=run, trial=trial, **result))
            if run == 'base':
                scores['base'] = totals['correct_pair']
            else:
                if totals['false_alarm']:
                    raise ValueError(f'Unexpected student alarm: {model}/{arm}/{run}')
                runs[run] = outcomes
                scores[f'seed{run}'] = totals['correct_pair']
        counts = stability(runs)
        main.append(scores)
        supplement.append(dict(**scores, stable=counts['stable']))
        details.append(dict(**key, **counts))
    return dict(table9=main, s13=supplement, seed_stability=details,
                seed_summary=summary, seed_pairs=events)


def repetitions(root, output):
    reference = root/'results/reference_tables'
    if output.resolve() == reference.resolve():
        raise ValueError('Cannot overwrite reference tables')
    manifest = json.loads((root/'manifests/seeds_manifest.json').read_text())
    inputs = output/'inputs'
    for name in ('replay_manifest.json', 'rq2_manifest.json'):
        if sha(root/'manifests'/name) != manifest['sources'][name]:
            raise ValueError(f'Changed input manifest: {name}')
        unpack(root, inputs, 'manifests/'+name)
    unpack(root, inputs, 'manifests/seeds_manifest.json')
    results = tables(inputs)
    for name in ('table9', 's13'):
        path = reference/(name+'.csv')
        if sha(path) != manifest['references'][path.name]:
            raise ValueError(f'Changed reference: {name}')
        expected = references(path, ('model', 'arm'))
        for row in results[name]:
            key = row['model'], row['arm']
            if expected.pop(key) != {k: str(v) for k, v in row.items()}:
                raise ValueError(f'{name} mismatch: {key} {row}')
        if expected:
            raise ValueError(f'Incomplete table: {name}')
    for name, rows in results.items():
        with (output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Verified Table 9 and S13 for {len(COMBINATIONS)} combinations and {len(SEEDS)} seeds.')
