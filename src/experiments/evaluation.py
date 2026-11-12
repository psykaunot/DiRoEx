"""Statistical evaluation of saved answers and field-ablation diagnostics.

The historical mode reproduces the original statistical analysis, including
unqualified omission scores and standardized slopes. It is not the published
result-table command; use diroex.analysis for those tables.
The diagnostics mode computes detection, false alarms, teacher-relative scores,
answer-length covariates and ablation measures.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from statistics import NormalDist
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

import numpy as np

from diroex.scoring import gap, judged, polarity, visible_failures

ROOT = WORK
PREFIX = re.compile(r'^\s*(?:ANSWER:\s*)+', re.IGNORECASE)
FAMILIES = {'Qwen/Qwen3-': 'qwen', 'tiiuae/Falcon-H1-': 'falcon', 'meta-llama/Llama-3.2-': 'llama'}
DRAWS = 2000


def family_of(model_id):
    return next((f for p, f in FAMILIES.items() if model_id.startswith(p)), None)


def models(answers_dir, sizes):
    """One entry per answers_v3/<name>: role, family, parameter count, answers by prompt id."""
    params = {m['model_id']: m['parameters'] for m in sizes}
    table = {}
    for path in sorted(answers_dir.glob('*/answers.jsonl')):
        rows = [json.loads(line) for line in path.open()]
        role = 'teacher' if 'adapter' not in rows[0] else 'base' if rows[0]['adapter'] == 'none' else 'student'
        stripped = 0
        answers = {}
        for r in rows:
            text = r['answer']
            if role == 'teacher':
                clean = PREFIX.sub('', text).strip()
                stripped += clean != text.strip()
                text = clean
            answers[r['id']] = text
        table[path.parent.name] = dict(role=role, model_id=rows[0]['model_id'], family=family_of(rows[0]['model_id']),
                                       parameters=params[rows[0]['model_id']], answers=answers, prefix_stripped=stripped)
    return table


def pairs_of(model, prompts):
    """Per (kind, trial): verdict of every variant answered."""
    by_trial = defaultdict(dict)
    for pid, p in prompts.items():
        if pid in model['answers']:
            by_trial[(p['kind'], p['trial'])][p['variant']] = judged(p, model['answers'][pid])
    return {k: v for k, v in by_trial.items() if {'original', 'injected'} <= v.keys()}


def summary(pairs, keep=None):
    """Measures of Section 6 over the pairs whose trial is in keep (all if None)."""
    out = {}
    for kind in sorted({k for k, _ in pairs}):
        chosen = [v for (k, t), v in pairs.items() if k == kind and (keep is None or t in keep)]
        n = len(chosen)
        sens = sum(v['injected']['correct'] for v in chosen)/n
        spec = sum(v['original']['correct'] for v in chosen)/n
        clear = [v for v in chosen if not any(x.get('unclear') for x in v.values())]
        out[kind] = dict(pairs=n, pair_accuracy=sum(v['original']['correct'] and v['injected']['correct'] for v in chosen)/n,
                         answer_accuracy=(sens+spec)/2, sensitivity=sens, specificity=spec, balanced_accuracy=(sens+spec)/2,
                         unclear_rate=sum(x.get('unclear', False) for v in chosen for k2, x in v.items() if k2 != 'stale')/(2*n),
                         pair_accuracy_unclear_excluded=(sum(v['original']['correct'] and v['injected']['correct'] for v in clear)/len(clear))
                         if clear else None, pairs_without_unclear=len(clear))
        steps = [x for v in chosen for k2, x in v.items() if k2 != 'stale' and 'located' in x]
        if steps:
            out[kind].update(step_answers=len(steps), location_rate=sum(x['located'] or x['action_named'] for x in steps)/len(steps),
                             step_cited_rate=sum(x['located'] for x in steps)/len(steps),
                             wrong_step_rate=sum(x['blamed'] for x in steps)/len(steps))
        stale = [v for v in chosen if 'stale' in v]
        if stale:
            out[kind].update(stale_trials=len(stale), edited_detected=sum(v['injected']['correct'] for v in stale)/len(stale),
                             stale_detected=sum(v['stale']['correct'] for v in stale)/len(stale),
                             stale_located=sum(v['stale'].get('located', False) for v in stale)/len(stale))
        if kind == 'steps_omitted':
            out[kind]['span_cited'] = sum(v['injected'].get('span_cited', False) for v in chosen)/n
    return out


def logistic(X, y, w, iterations=30):
    """Weighted logistic regression by Newton steps; tiny ridge keeps it defined under separation."""
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1/(1+np.exp(-X @ beta))
        grad = X.T @ (w*(y-p)) - 1e-6*beta
        hess = (X*(w*p*(1-p))[:, None]).T @ X + 1e-6*np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def design(table, names, pairs, interaction):
    """Rows: one pair per model; columns 1, log10(parameters) [, omission, log10 x omission]; trial of each row."""
    X, y, trials = [], [], []
    for name in names:
        x = np.log10(table[name]['parameters'])
        for (kind, trial), v in pairs[name].items():
            omission = float(kind == 'steps_omitted')
            X.append([1, x, omission, x*omission] if interaction else [1, x])
            y.append(float(v['original']['correct'] and v['injected']['correct']))
            trials.append(trial)
    return np.array(X), np.array(y), trials


def slope_test(table, names, pairs, interaction, rng):
    """Point estimate and bootstrap interval of the size slope (H1) or the size x omission term (H2)."""
    X, y, trials = design(table, names, pairs, interaction)
    column = 3 if interaction else 1
    point = logistic(X, y, np.ones(len(y)))[column]
    units = sorted(set(trials))
    index = {t: i for i, t in enumerate(units)}
    row_unit = np.array([index[t] for t in trials])
    draws = []
    for _ in range(DRAWS):
        counts = np.bincount([rng.randrange(len(units)) for _ in units], minlength=len(units))
        draws.append(logistic(X, y, counts[row_unit].astype(float))[column])
    draws.sort()
    low, high = draws[int(0.025*DRAWS)], draws[int(0.975*DRAWS)-1]
    return dict(models=names, coefficient=float(point), ci95=[float(low), float(high)], rows=len(y), episodes=len(units))


def difference(pairs_a, pairs_b, rng):
    """Pair accuracy b - a over shared pairs, episodes resampled (H4, 20k check)."""
    shared = sorted(set(pairs_a) & set(pairs_b))
    ok = lambda v: float(v['original']['correct'] and v['injected']['correct'])
    by_trial = defaultdict(list)
    for key in shared:
        by_trial[key[1]].append(ok(pairs_b[key])-ok(pairs_a[key]))
    units = list(by_trial.values())
    mean = lambda us: sum(sum(u) for u in us)/sum(len(u) for u in us)
    draws = sorted(mean([rng.choice(units) for _ in units]) for _ in range(DRAWS))
    return dict(pairs=len(shared), difference=mean(units), ci95=[draws[int(0.025*DRAWS)], draws[int(0.975*DRAWS)-1]])


def rouge_l(candidate, reference):
    """ROUGE-L F1 on lower-cased word tokens (Lin 2004)."""
    a, b = re.findall(r"\w+", candidate.lower()), re.findall(r"\w+", reference.lower())
    if not a or not b:
        return 0.0
    row = [0]*(len(b)+1)
    for x in a:
        prev = 0
        for j, z in enumerate(b, 1):
            prev, row[j] = row[j], prev+1 if x == z else max(row[j], row[j-1])
    lcs = row[-1]
    return 0.0 if lcs == 0 else 2*lcs/(len(a)+len(b))


def native_scores(model, native):
    """Closed native questions vs the visible log (same rules), and ROUGE-L to the teacher reference."""
    closed, rouge = defaultdict(list), []
    for pid, p in native.items():
        if pid not in model['answers']:
            continue
        answer = model['answers'][pid]
        rouge.append(rouge_l(answer, p['teacher_answer']))
        user = p['messages'][1]['content']
        episode = json.loads(user[len('EPISODE DATA:\n'):user.index('\n\nQUESTION: ')])
        if p['question'] == 'Were there any execution failures?':
            closed['failures'].append(polarity(answer) == ('yes' if visible_failures(episode) else 'no'))
        if p['question'] == 'What information was missing?':
            marked = any(s.get('_omitted') for s in episode.get('steps') or []) or bool(episode.get('_omitted'))
            closed['missing'].append(gap(answer)['reported'] == marked)
    return dict(answers=len(rouge), rouge_l=sum(rouge)/len(rouge) if rouge else None,
                closed={k: dict(n=len(v), accuracy=sum(v)/len(v)) for k, v in closed.items()})


def standardised_slope(points):
    """OLS slope of z-scored values on log10(parameters) (H3, descriptive)."""
    x = np.log10([p for p, _ in points])
    v = np.array([m for _, m in points], dtype=float)
    if len(points) < 2 or v.std() == 0:
        return None
    return float(np.polyfit(x, (v-v.mean())/v.std(), 1)[0])


def detectable(n, p, seed=0, power=0.8, reps=4000):
    """Smallest drop in pair accuracy from p detected at the given power (two-sided 5%, normal approximation,
    independent samples of n pairs; conservative for the paired design)."""
    rng = np.random.default_rng(seed)
    for d in np.arange(0.01, p+0.005, 0.01):
        a, b = rng.binomial(n, p, reps)/n, rng.binomial(n, p-d, reps)/n
        se = np.sqrt((a*(1-a)+b*(1-b))/n)
        if np.mean((se > 0) & ((a-b) > 1.96*se)) >= power:
            return round(float(d), 2)
    return None


def analyse(args):
    rng = random.Random(20261022)
    sizes = json.loads((ROOT/'model_sizes.json').read_text())
    load = lambda f: {r['id']: r for r in map(json.loads, (ROOT/f).open())}
    prompts = {**load('injections.jsonl'), **load('injections_stale.jsonl')}
    native = load('native_test.jsonl')
    table = models(args.answers, sizes)
    pairs = {name: pairs_of(m, prompts) for name, m in table.items()}
    report = dict(models={}, baselines=dict(always_yes_or_no=dict(answer_accuracy=0.5, pair_accuracy=0.0)),
                  deviations=['2026-10-22: leading ANSWER: stripped from teacher answers (see docstring)'])
    for name, m in table.items():
        report['models'][name] = dict(role=m['role'], model_id=m['model_id'], parameters=m['parameters'],
                                      prefix_stripped=m['prefix_stripped'], edited=summary(pairs[name]),
                                      native=native_scores(m, native))
    students = {n: m for n, m in table.items() if m['role'] == 'student' and n != 'qwen06_20k'}
    ladder = lambda fam, deep=False: sorted((n for n, m in students.items() if m['family'] == fam and (deep or 'Deep' not in m['model_id'])),
                                           key=lambda n: table[n]['parameters'])
    tests = dict(H1={}, H2={}, H3={}, H4=None, sensitivity={})
    for fam in ('qwen', 'falcon', 'llama'):
        names = ladder(fam)
        if len(names) < 2:
            continue
        tests['H1'][fam] = dict(slope_test(table, names, pairs, False, rng), status='descriptive' if fam == 'llama' else 'confirmatory')
        tests['H2'][fam] = slope_test(table, names, pairs, True, rng)
        pooled = lambda n: np.mean([float(v['original']['correct'] and v['injected']['correct']) for v in pairs[n].values()])
        accuracy = [(table[n]['parameters'], pooled(n)) for n in names]
        rouge = [(table[n]['parameters'], report['models'][n]['native']['rouge_l']) for n in names
                 if report['models'][n]['native']['rouge_l'] is not None]
        tests['H3'][fam] = dict(pair_accuracy=standardised_slope(accuracy), rouge_l=standardised_slope(rouge),
                                bertscore='not computed here (GPU step)')
    if len(ladder('falcon', deep=True)) > len(ladder('falcon')):
        tests['sensitivity']['H1_falcon_with_deep'] = slope_test(table, ladder('falcon', deep=True), pairs, False, rng)
    deep = [n for n in students if 'Deep' in table[n]['model_id']]
    wide = [n for n in students if table[n]['model_id'] == 'tiiuae/Falcon-H1-1.5B-Instruct']
    if deep and wide:
        tests['H4'] = dict(difference(pairs[wide[0]], pairs[deep[0]], rng), order='Deep minus 1.5B')
    if 'qwen06_20k' in table and 'qwen06' in table:
        tests['training_length'] = dict(difference(pairs['qwen06'], pairs['qwen06_20k'], rng), order='20k minus 10k')
    tests['minimum_detectable_drop'] = {str(n): detectable(n, 0.7) for n in (74, 149, 150, 373)}
    report['tests'] = tests
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(tests=tests, prefix_stripped={n: m['prefix_stripped'] for n, m in table.items() if m['role'] == 'teacher'}), indent=2))


SIGNAL = dict(failure_inserted='injected', failure_removed='original', steps_omitted='injected')


def reported(verdict):
    """Did the answer report the edited property (a failure, or missing steps)?"""
    label = verdict['label']
    return label['reported'] if isinstance(label, dict) else label == 'yes'


def detection(pairs):
    """Per edit type: hits on the variant carrying the property, false alarms on the other one."""
    out = {}
    z = NormalDist().inv_cdf
    for kind in sorted({k for k, _ in pairs}):
        chosen = [v for (k, _), v in pairs.items() if k == kind]
        signal, noise = SIGNAL[kind], 'original' if SIGNAL[kind] == 'injected' else 'injected'
        n = len(chosen)
        hits = sum(reported(v[signal]) for v in chosen)
        alarms = sum(reported(v[noise]) for v in chosen)
        h, f = (hits+0.5)/(n+1), (alarms+0.5)/(n+1)
        out[kind] = dict(n=n, hit_rate=hits/n, false_alarm_rate=alarms/n, d_prime=z(h)-z(f), criterion=-(z(h)+z(f))/2)
    return out


def correct_pairs(pairs):
    return {key: v['original']['correct'] and v['injected']['correct'] for key, v in pairs.items()}


def teacher_relative(pairs, teacher):
    """Pair accuracy on the pairs the teacher answers correctly, overall and per edit type."""
    good = {key for key, ok in correct_pairs(teacher).items() if ok}
    out = {}
    for kind in sorted({k for k, _ in pairs}):
        kept = [ok for key, ok in correct_pairs(pairs).items() if key[0] == kind and key in good]
        ceiling = sum(ok for key, ok in correct_pairs(teacher).items() if key[0] == kind)/sum(key[0] == kind for key in teacher)
        accuracy = sum(kept)/len(kept) if kept else None
        out[kind] = dict(pairs_teacher_correct=len(kept), pair_accuracy=accuracy, teacher_pair_accuracy=ceiling,
                         fraction_of_teacher=None if accuracy is None else accuracy/ceiling)
    return out


def lengths(path, prompts):
    """Mean generated tokens per edit type for one answers.jsonl, and per answer id."""
    per_id = {}
    for line in path.open():
        r = json.loads(line)
        per_id[r['id']] = r.get('generated_tokens')
    means = defaultdict(list)
    for pid, n in per_id.items():
        if pid in prompts and n is not None:
            means[prompts[pid]['kind']].append(n)
    return {k: float(np.mean(v)) for k, v in sorted(means.items())}, per_id


def slope_with_length(table, names, pairs, tokens, rng):
    """H1 slope with the pair's mean answer length (z-scored over the rows) as covariate; episodes resampled."""
    X, y, trials = [], [], []
    for name in names:
        x = np.log10(table[name]['parameters'])
        for (kind, trial), v in pairs[name].items():
            n = np.mean([tokens[name].get(f'{kind}:{trial}:{variant}') or 0 for variant in ('original', 'injected')])
            X.append([1, x, n])
            y.append(float(v['original']['correct'] and v['injected']['correct']))
            trials.append(trial)
    X, y = np.array(X, dtype=float), np.array(y)
    X[:, 2] = (X[:, 2]-X[:, 2].mean())/(X[:, 2].std() or 1)
    point = logistic(X, y, np.ones(len(y)))
    units = sorted(set(trials))
    index = np.array([units.index(t) for t in trials])
    draws = []
    for _ in range(DRAWS):
        counts = np.bincount([rng.randrange(len(units)) for _ in units], minlength=len(units))
        draws.append(logistic(X, y, counts[index].astype(float))[1])
    draws.sort()
    return dict(models=names, size_slope=float(point[1]), size_ci95=[float(draws[int(0.025*DRAWS)]), float(draws[int(0.975*DRAWS)-1])],
                length_coefficient=float(point[2]))


def ablation(table, prompts, main):
    """Per model and condition: detection measures; irrelevant edit: label changes against the main answers."""
    out = {}
    for name, m in table.items():
        grouped = defaultdict(dict)
        for pid, p in prompts.items():
            if pid in m['answers']:
                grouped[(p['condition'], p['kind'], p['trial'])][p['variant']] = judged(p, m['answers'][pid])
        result = {}
        for condition in sorted({c for c, _, _ in grouped}):
            pairs = {(k, t): v for (c, k, t), v in grouped.items() if c == condition and {'original', 'injected'} <= v.keys()}
            result[condition] = dict(detection=detection(pairs),
                                     pair_accuracy={k: float(np.mean([ok for key, ok in correct_pairs(pairs).items() if key[0] == k]))
                                                    for k in sorted({k for k, _ in pairs})})
            if condition == 'irrelevant':
                changed = [reported(v[x]) != reported(main[name][key][x]) for key, v in pairs.items() if key in main.get(name, {}) for x in v]
                result[condition]['label_changed'] = dict(n=len(changed), rate=sum(changed)/len(changed) if changed else None)
        out[name] = result
    return out


def explore(args):
    rng = random.Random(20261024)
    sizes = json.loads((ROOT/'model_sizes.json').read_text())
    load = lambda f: {r['id']: r for r in map(json.loads, (ROOT/f).open())}
    prompts = load('injections.jsonl')
    table = models(args.answers, sizes)
    pairs = {name: pairs_of(m, prompts) for name, m in table.items()}
    teacher = next(n for n, m in table.items() if m['role'] == 'teacher')
    tokens, report = {}, dict(status='exploratory, added 2026-10-24 after the preregistered results were read', models={})
    for name, m in table.items():
        means, tokens[name] = lengths(args.answers/name/'answers.jsonl', prompts)
        report['models'][name] = dict(role=m['role'], parameters=m['parameters'], detection=detection(pairs[name]),
                                      teacher=teacher_relative(pairs[name], pairs[teacher]), mean_tokens=means)
    students = {n: m for n, m in table.items() if m['role'] == 'student' and n != 'qwen06_20k'}
    report['length_covariate'] = {}
    for fam in ('qwen', 'falcon', 'llama'):
        names = sorted((n for n, m in students.items() if m['family'] == fam and 'Deep' not in m['model_id']), key=lambda n: table[n]['parameters'])
        if len(names) >= 2:
            report['length_covariate'][fam] = slope_with_length(table, names, pairs, tokens, rng)
    if args.ablation.exists():  # answers to injections_ablation.jsonl, kept apart from the frozen answers
        report['ablation'] = ablation(models(args.ablation, sizes), load('injections_ablation.jsonl'), pairs)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'models'}, indent=2)[:6000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['historical', 'diagnostics'])
    parser.add_argument('--answers', type=Path, default=ROOT/'answers_v3')
    parser.add_argument('--ablation', type=Path, default=ROOT/'answers_ablation')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT/('fidelity_analysis.json' if args.command == 'historical' else 'fidelity_exploration.json')
    (analyse if args.command == 'historical' else explore)(args)


if __name__ == '__main__':
    main()
