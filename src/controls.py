"""CPU replay of additional inference, training duration and sampling controls."""
import csv
import json
import re
from collections import Counter, defaultdict
from statistics import mean

from diroex.data import sha, unpack
from diroex.pairs import answers, pair_outcomes, TEACHER_PREFIX
from diroex.prompting.format_dataset import balanced_indices
from diroex.rq1 import cohort, INSERTED
from diroex.scoring import label, polarity, revised_polarity


def document(path):
    return json.loads(path.read_text())


def initial(text):
    return polarity(TEACHER_PREFIX.sub('', text.strip()).strip())


def extended(text):
    return initial(re.sub(r'^A:\s*', '', text, count=1, flags=re.I))


def opening(text):
    return label(text, 'prefix_only')


def outcomes(texts, pairs, reader):
    if set(texts) != {pid for pair in pairs.values() for pid in pair.values()}:
        raise ValueError('Unexpected answer population')
    return {t: pair_outcomes(reader(texts[p['original']]), reader(texts[p['injected']]))
            for t, p in pairs.items()}


def metrics(events):
    rows = list(events.values())
    return dict(n=len(rows), hits=sum(r['detection'] for r in rows),
                false_alarms=sum(r['false_alarm'] for r in rows),
                unclear_pos=sum(r['unclear_injected'] for r in rows),
                unclear_neg=sum(r['unclear_original'] for r in rows),
                pairs=sum(r['correct_pair'] for r in rows))


def change(before, after):
    if before.keys() != after.keys():
        raise ValueError('Mismatched trials')
    left, right = [{t for t in d if d[t]['correct_pair']} for d in (before, after)]
    return dict(gains=len(right-left), losses=len(left-right))


def inference(inputs, extra, pairs, groups, ids, results):
    teacher = document(extra/'teacher.json')
    for setting in 'ABCDEFG':
        for name, reader in [('initial', initial), ('extended', extended)]:
            results[f'teacher/{name}/{setting}'] = metrics(outcomes(teacher[setting], pairs, reader))
    budget = {}
    for level in ('off','0','64','128','256','512','1024','free'):
        setting = {'off':'B', 'free':'A'}.get(level, level)
        budget[level] = outcomes(teacher[setting], pairs, initial)
        for group, prefix in [('all',''), ('full','full_'), ('reduced','shortened_')]:
            selected = {t:r for t,r in budget[level].items() if groups[t].startswith(prefix)}
            results[f'budget/{level}/{group}'] = metrics(selected)

    probes = document(extra/'step_mentions.json')
    lost = {t for t in pairs if budget['free'][t]['detection'] and not budget['off'][t]['detection']}
    mentioned = {t for t in lost if probes[pairs[t]['injected']][0]}
    llama = answers(inputs/'llama/ablation/teacher/answers.jsonl', ids)
    other = outcomes(llama, pairs, initial)
    results['budget/step_reference'] = dict(
        with_reference=len(mentioned), without_reference=len(lost-mentioned),
        hits_with=sum(budget['128'][t]['detection'] for t in mentioned),
        hits_without=sum(budget['128'][t]['detection'] for t in lost-mentioned),
        unclear=sum(budget['128'][t]['unclear_injected'] for t in lost),
        llama_hits=sum(other[t]['detection'] for t in lost))
    shortened = sorted((t for t in pairs if groups[t].startswith('shortened_')),
                       key=lambda t: (probes[pairs[t]['injected']][1], t))
    for name, trials in [('shortest',shortened[:39]), ('longest',shortened[-39:])]:
        results['llama/'+name] = metrics({t:other[t] for t in trials})
    for model, texts in document(extra/'bf16.json').items():
        original = answers(inputs/'qwen/ablation'/model/'answers.jsonl', ids)
        for mode, data in [('nf4',original), ('bf16',texts)]:
            results[f'precision/{model}/{mode}'] = metrics(outcomes(data, pairs, opening))


def messages(inputs, extra, pairs, groups, ids, results):
    common = set()
    for model, records in document(extra/'messages.json').items():
        if not common:
            common = set(records)
        if records.keys() != common or len(common) != 25 or any(
                groups[t] != 'shortened_manipulation' for t in common):
            raise ValueError('Unexpected matched message controls')
        for condition in ('error_removed','error_present'):
            events = {t:pair_outcomes(opening(r['no_failure_control']), opening(r[condition]))
                      for t,r in records.items()}
            results[f'message/{model}/{condition}'] = metrics(events)
    selected = document(extra/'pilot.json')
    results['pilot/selection'] = dict(selected=len(selected), accepted=sum(x[1] for x in selected),
                                     exact_accepted=sum(x[1] and x[2] for x in selected))
    for name, path in [('pilot','controls/ablation/cause_steps_only'),
                       ('original','qwen/ablation/qwen06')]:
        events = outcomes(answers(inputs/path/'answers.jsonl', ids), pairs, polarity)
        for group in sorted(set(groups.values())):
            results[name+'/'+group.replace('shortened','reduced')] = metrics(
                {t:r for t,r in events.items() if groups[t] == group})


def duration(inputs, extra, pairs, groups, ids, results):
    runs = document(extra/'checkpoints.json')
    for arm in ('llama', 'qwen'):
        for seed in ('43','44'):
            series = {}
            for step in ('6000','8000','10000'):
                key = f'{arm}_{seed}_{step}'
                if step == '10000':
                    texts = answers(inputs/'seeds'/arm/'falcon3'/seed/'answers.jsonl', ids)
                else:
                    texts = runs[key]
                events = series[step] = outcomes(texts, pairs, revised_polarity)
                scores = metrics(events)
                for size in ('full','shortened'):
                    scores[size] = sum(r['correct_pair'] for t,r in events.items()
                                       if groups[t].startswith(size+'_'))
                results['falcon/'+key] = scores
            results[f'falcon/change_{arm}_{seed}'] = change(series['6000'],series['10000'])
    runs = document(extra/'continuations.json')
    for seed in ('42','43','44'):
        series = {}
        for arm in ('B','C','D'):
            run = runs[arm+seed]
            events = series[arm] = outcomes(run['answers'], pairs, opening)
            results['continuation/'+arm+seed] = dict(metrics(events), loss=run['loss'])
        results['next_vs_repeat/'+seed] = change(series['C'],series['D'])
    original = answers(inputs/'qwen/ablation/qwen06_20k/answers.jsonl', ids)
    results['historical/20000'] = metrics(outcomes(original, pairs, opening))
    for r in document(extra/'ranks.json'):
        results[f"rank/{r['rank']}/{r['step']}"] = dict(loss=r['loss'],alpha=r['alpha'])


def sampling(inputs, extra, results):
    raw = document(extra/'population.json')
    q = document(inputs/'tmp/train_v3_20261017/plan.json')
    l = document(inputs/'tmp/train_llama_20261027/plan.json')
    order = balanced_indices(list(range(len(raw))), [x[1] for x in raw], q['seed'])
    source = {k:(category, exact) for k,category,exact in raw}
    if len(raw) != len(source):
        raise ValueError('Duplicate source before sampling')
    full = [raw[i][0] for i in order]
    if any(full[r['row']] != r['key'] for r in q['train_rows']):
        raise ValueError('Training order mismatch')
    fit = [r['key'] for r in q['train_rows']]
    main = fit[:10000]
    second = [r['key'] for r in l['train_rows'][:10000]]
    for name, keys in [('before', list(source)), ('oversampled', full), ('common_fit',fit),
                       ('qwen_10k',main), ('llama_10k',second), ('qwen_20k',fit[:20000])]:
        categories = defaultdict(list)
        for k in keys:
            category, exact = source[k]
            categories[category].append(k)
            if exact:
                categories['Were there any execution failures?'].append(k)
        categories['all'] = keys
        for category, subset in categories.items():
            distinct = len(set(subset))
            results[f'sampling/{name}/{category}'] = dict(rows=len(subset),sources=distinct,
                                                          repeated=len(subset)-distinct)
    training = document(extra/'training.json')
    results['training/qwen'] = dict(hours=round(sum(r['seconds'] for r in training.values())/3600),
                                    repeated_sources=sum(v>1 for v in Counter(main).values()),
                                    tasks=len({r['trial'] for r in q['train_rows'][:10000]}),
                                    new_sources=len(set(fit[10000:20000])-set(main)))
    results['training/llama'] = dict(exact=sum(source[k][1] for k in second))
    positions = defaultdict(list)
    for i,k in enumerate(main):
        if source[k][0] == 'max_failures':
            positions[k].append(i)
    for model, report in training.items():
        loss = report['loss']
        first, repeated = [], []
        for key, indices in positions.items():
            if len(indices) < 2:
                continue
            i = indices[1]
            controls = [loss[p[0]] for k,p in positions.items() if k != key and abs(p[0]-i)<=1000]
            if len(controls) >= 5:
                first.append(mean(controls))
                repeated.append(loss[i])
        results['repeat_loss/'+model] = dict(n=len(first),first=mean(first),second=mean(repeated),
                                             relative_drop=1-mean(repeated)/mean(first))


def controls(root, output):
    source = 'manifests/controls_manifest.json'
    manifest = document(root/source)
    references = root/'results/reference_tables'
    if output.resolve() == references.resolve():
        raise ValueError('Cannot overwrite references')
    path = references/'controls.json'
    if sha(path) != manifest['reference_sha256']:
        raise ValueError('Changed control references')
    inputs = output/'inputs'
    for name, expected in manifest['sources'].items():
        if sha(root/'manifests'/name) != expected:
            raise ValueError('Changed input manifest: '+name)
        unpack(root, inputs, 'manifests/'+name)
    unpack(root, inputs, source)
    extra = inputs/'controls_extra'
    all_pairs, groups, _ = cohort(inputs/'tmp/eval_v3_20261019/injections_ablation.jsonl')
    pairs = {t:v for (kind,t),v in all_pairs.items() if kind == INSERTED}
    strata = {t:groups[INSERTED,t] for t in pairs}
    ids = {pid for pair in pairs.values() for pid in pair.values()}
    results = {}
    inference(inputs,extra,pairs,strata,ids,results)
    messages(inputs,extra,pairs,strata,ids,results)
    duration(inputs,extra,pairs,strata,ids,results)
    sampling(inputs,extra,results)
    ref = document(path)
    for key, row in ref.items():
        for field, value in row.items():
            if results[key][field] != value:
                raise ValueError(f'{key}/{field}: {results[key][field]} != {value}')
    with (output/'controls.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['comparison','measure','value','reference_checked'])
        for key,row in results.items():
            for field,value in row.items():
                writer.writerow([key,field,value,key in ref and field in ref[key]])
    print(f'Verified {sum(map(len,ref.values()))} control reference values.')
