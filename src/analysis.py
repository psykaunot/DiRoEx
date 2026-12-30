"""Recompute DiRoEx result tables and verify their archived reference values."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from diroex.scoring import judged
from diroex.pairs import TEACHER_PREFIX
from diroex.data import unpack

STUDENTS = ('qwen06', 'qwen17', 'qwen4', 'falcon05', 'falcon15',
            'falcon15deep', 'falcon3', 'llama1', 'llama3')


def count(rate, n):
    value = rate * n
    if not 0 <= rate <= 1 or abs(value - round(value)) > 1e-7:
        raise ValueError(f'Cannot recover an integer count: rate={rate}, n={n}')
    return round(value)


def verify(root):
    manifest = json.loads((root / 'manifests/import_manifest.json').read_text())
    for entry in manifest['files']:
        path = root / entry['destination']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Imported file changed: {entry["destination"]}')
    return len(manifest['files'])


def rows(root):
    output = []
    for arm in ('qwen', 'llama'):
        source = f'results/source/{arm}_exploration.json'
        data = json.loads((root / source).read_text())['ablation']
        for model in (*STUDENTS, 'teacher'):
            for condition in ('steps_only', 'summary_only', 'irrelevant'):
                stats = data[model][condition]
                for kind, expected_n in (('failure_inserted', 149), ('failure_removed', 74)):
                    detection = stats['detection'][kind]
                    n = detection['n']
                    if n != expected_n:
                        raise ValueError(f'Unexpected denominator: {arm}/{model}/{kind}: {n}')
                    prefix = f'ablation.{model}.{condition}'
                    for metric, rate, key in (
                        ('detection', detection['hit_rate'], f'{prefix}.detection.{kind}.hit_rate'),
                        ('false_alarm', detection['false_alarm_rate'], f'{prefix}.detection.{kind}.false_alarm_rate'),
                        ('pair_accuracy', stats['pair_accuracy'][kind], f'{prefix}.pair_accuracy.{kind}'),
                    ):
                        hits = count(rate, n)
                        output.append(dict(arm=arm, model=model, condition=condition,
                            change=kind, metric=metric, count=hits, denominator=n,
                            percent=100*hits/n, source_file=source, source_key=key))
                if condition == 'irrelevant':
                    changed = stats['label_changed']
                    if changed['n'] != 446:
                        raise ValueError('Unexpected label-change denominator')
                    hits = count(changed['rate'], changed['n'])
                    output.append(dict(arm=arm,model=model,condition=condition,
                        change='both_failure_types',metric='label_changed',count=hits,
                        denominator=446,percent=100*hits/446,source_file=source,
                        source_key=f'ablation.{model}.{condition}.label_changed.rate'))
    return output


def compare(reference, actual):
    def load(path):
        with path.open() as stream:
            records = list(csv.DictReader(stream))
        keys = [(x['arm'], x['model']) for x in records]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate table row')
        return dict(zip(keys, records))
    a, b = load(reference), load(actual)
    if a.keys() != b.keys():
        raise ValueError('Table populations differ')
    cells, mismatches = 0, []
    for key, row in a.items():
        if row.keys() != b[key].keys():
            raise ValueError('Table columns differ')
        for col, value in row.items():
            if col in ('arm', 'model'):
                continue
            cells += 1
            if float(value) != float(b[key][col]):
                mismatches.append(dict(row=key,column=col,expected=value,actual=b[key][col]))
    return dict(numeric_cells=cells,mismatches=mismatches)


def replay_tables(inputs, output):
    ROOT, OUT = Path(inputs), Path(output)
    OUT.mkdir(parents=True, exist_ok=True)
    DRAWS, rng = 2000, random.Random(20261102)
    load = lambda f: {r['id']: r for r in map(json.loads, (ROOT/f).open())}
    main = {**load('injections.jsonl'), **load('injections_stale.jsonl')}
    ablation = load('injections_ablation.jsonl')
    STUD = ['qwen06', 'qwen17', 'qwen4', 'falcon05', 'falcon15', 'falcon15deep', 'falcon3', 'llama1', 'llama3']
    MODELS = [('Qwen teacher', 'qwen', n) for n in STUD+['qwen06_20k', 'teacher']] + \
             [('Llama teacher', 'llama', n) for n in STUD+['teacher']] + \
             [('Qwen teacher, qwen06 control', 'controls', n) for n in ['seed43', 'seed44', 'cause_steps_only', 'cause_marked']]
    COLUMNS = [  # name, description
        ('pair_failure_inserted', 'pair accuracy, failure inserted (149 pairs)'),
        ('pair_failure_removed', 'pair accuracy, failure removed (74 pairs)'),
        ('summary_not_updated', 'inserted failure reported, summary not updated (149 logs)'),
        ('summary_removed_inserted', 'inserted failure reported, summary removed (149 edited logs)'),
        ('summary_removed_original_failures', 'real failures reported, summary removed (74 original logs of the failure-removed pairs)'),
        ('summary_removed_false_alarm', 'failure reported on a failure-free log, summary removed (149 + 74 logs)'),
        ('summary_only_inserted', 'inserted failure reported, steps removed (149 edited logs)'),
        ('location_union', 'failed step number cited or failed object named (149 edited logs, full log)'),
        ('location_step_number', 'failed step number cited (149 edited logs, full log)')]


    def answers(arm, part, name):
        path = ROOT/arm/part/name/'answers.jsonl'
        strip = name == 'teacher'
        return {r['id']: (TEACHER_PREFIX.sub('', r['answer']).strip() if strip else r['answer']) for r in map(json.loads, path.open())}


    def reported(v):
        return v['label']['reported'] if isinstance(v['label'], dict) else v['label'] == 'yes'


    def values(arm, name):
        out = defaultdict(dict)
        got, pairs = answers(arm, 'main', name), defaultdict(dict)
        for pid, p in main.items():
            if pid in got:
                pairs[(p['kind'], p['trial'])][p['variant']] = judged(p, got[pid])
        for (kind, trial), v in pairs.items():
            if kind == 'steps_omitted':
                continue
            out[f'pair_{kind}'][trial] = float(v['original']['correct'] and v['injected']['correct'])
            if 'stale' in v:
                out['summary_not_updated'][trial] = float(v['stale']['correct'])
            if kind == 'failure_inserted':
                out['location_union'][trial] = float(v['injected']['located'] or v['injected']['action_named'])
                out['location_step_number'][trial] = float(v['injected']['located'])
        got = answers(arm, 'ablation', name)
        for pid, p in ablation.items():
            if pid not in got or p['kind'] == 'steps_omitted' or p['condition'] == 'irrelevant':
                continue
            hit = float(reported(judged(p, got[pid])))
            carries = p['variant'] == ('original' if p['kind'] == 'failure_removed' else 'injected')
            if p['condition'] == 'summary_only':
                if p['kind'] == 'failure_inserted' and carries:
                    out['summary_only_inserted'][p['trial']] = hit
            elif carries:
                out['summary_removed_inserted' if p['kind'] == 'failure_inserted' else 'summary_removed_original_failures'][p['trial']] = hit
            else:
                out['summary_removed_false_alarm'][(p['kind'], p['trial'])] = hit
        return out


    def estimate(v):
        keys = list(v)
        trials = defaultdict(list)
        for k in keys:
            trials[k[1] if isinstance(k, tuple) else k].append(v[k])
        units = list(trials.values())
        mean = lambda us: sum(sum(u) for u in us)/sum(len(u) for u in us)
        draws = sorted(mean([rng.choice(units) for _ in units]) for _ in range(DRAWS))
        return len(keys), mean(units), draws[int(0.025*DRAWS)], draws[int(0.975*DRAWS)-1]


    rows = []
    for arm_label, arm, name in MODELS:
        v = values(arm, name)
        row = dict(arm=arm_label, model=name)
        for col, _ in COLUMNS:
            n, m, lo, hi = estimate(v[col])
            row.update({col: round(m, 3), f'{col}_lo': round(lo, 3), f'{col}_hi': round(hi, 3), f'{col}_n': n})
        rows.append(row)
        print(arm_label, name, {c: row[c] for c, _ in COLUMNS}, flush=True)
    with (OUT/'non_omission_measures.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ['| Arm | Model | ' + ' | '.join(c for c, _ in COLUMNS) + ' |', '|' + '---|'*(len(COLUMNS)+2)]
    for r in rows:
        md.append(f"| {r['arm']} | {r['model']} | " + ' | '.join(f"{r[c]:.2f} [{r[c+'_lo']:.2f}, {r[c+'_hi']:.2f}]" for c, _ in COLUMNS) + ' |')
    md += ['', 'Columns:'] + [f'- `{c}`: {d}.' for c, d in COLUMNS] + ['', '95% percentile bootstrap, 2,000 draws, episodes resampled (seed 20261102).']
    (OUT/'non_omission_measures.md').write_text('\n'.join(md)+'\n')

def write_tables(root, output):
    verified = verify(root)
    records = rows(root)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'failure_ablations.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    lines = ['# Steps-only detection on recorded failures', '',
             '| Arm | Model | Detected / 74 | False alarms / 74 |',
             '|---|---|---:|---:|']
    for arm in ('qwen', 'llama'):
        for model in (*STUDENTS, 'teacher'):
            r = {x['metric']: x['count'] for x in records if x['arm'] == arm
                 and x['model'] == model and x['condition'] == 'steps_only'
                 and x['change'] == 'failure_removed'}
            lines.append(f'| {arm} | {model} | {r["detection"]} | {r["false_alarm"]} |')
    lines.extend(['', 'Counts reconstructed from archived analyses; see CSV for source keys.',
                  'No omission scores or new confidence intervals are produced.', ''])
    (output / 'recorded_failures.md').write_text('\n'.join(lines))
    print(f'Verified {verified} imported files; wrote {len(records)} rows to {output}')


def replay_results(root, output):
    verify(root)
    count = unpack(root, output/'inputs')
    replay_tables(output/'inputs', output)
    result = compare(root/'results/reference_tables/non_omission_measures.csv',
                     output/'non_omission_measures.csv')
    result['archive_members_verified'] = count
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    if result['mismatches']:
        raise ValueError(f'Table parity failed: {result}')
    print(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['replay', 'tables', 'rq1', 'rq2', 'rq3', 'seeds', 'format', 'controls'])
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = (args.output or Path('outputs')/args.command).resolve()
    root = args.root.resolve()
    if args.command == 'replay':
        replay_results(root, output)
    elif args.command == 'controls':
        from diroex.controls import controls
        verify(root)
        controls(root, output)
    elif args.command == 'format':
        from diroex.format import comparison
        verify(root)
        comparison(root, output)
    elif args.command == 'rq1':
        from diroex.rq1 import evidence
        verify(root)
        evidence(root, output, STUDENTS)
    elif args.command == 'rq3':
        from diroex.rq3 import presentation
        verify(root)
        presentation(root, output, STUDENTS)
    elif args.command == 'seeds':
        from diroex.seeds import repetitions
        verify(root)
        repetitions(root, output)
    elif args.command == 'rq2':
        from diroex.rq2 import comparison
        verify(root)
        comparison(root, output, STUDENTS)
    else:
        write_tables(root, output)


if __name__ == '__main__':
    main()
