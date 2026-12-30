"""Steps-only failure detection in Table 8 and Table S10."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

from diroex.data import sha, unpack
from diroex.pairs import TEACHER_PREFIX, answers, pair_outcomes, references
from diroex.scoring import polarity

SHORTENED_FIELDS = frozenset("""
action_success action_symbolic error_message is_recovery_attempt llm_confidence
llm_rationale step_index subgoal_id
""".split())
FULL_FIELDS = SHORTENED_FIELDS.union("""
episode_id timestamp simulator action_domains skill_id planner_source
pre_agent_pose pre_held_objects pre_visible_objects pre_relations low_level_status
failure_code failure_category failure_details post_agent_pose post_held_objects
post_visible_objects post_relations collision_detected emergency_stop pose_unchanged
""".split())
INSERTED = 'failure_inserted'
REMOVED = 'failure_removed'
STRATA = {'full_navigation': 12, 'full_manipulation': 20,
          'shortened_navigation': 86, 'shortened_manipulation': 31}
NATIVE = {'all_shortened': 66, 'at_least_one_full': 8}


def step_format(step, *, native):
    fields = frozenset(step)
    if fields == SHORTENED_FIELDS:
        return 'shortened'
    if fields == FULL_FIELDS or (native and fields == FULL_FIELDS - {'error_message'}):
        return 'full'
    raise ValueError(f'Unexpected failed step schema: {sorted(fields)}')


def insertion_group(prompt, failed):
    step, = failed
    if step['step_index'] != prompt['truth']['step_index']:
        raise ValueError(f"Inserted index mismatch: {prompt['id']}")
    category = prompt['injection']['template']['failure_category']
    if category not in ('navigation', 'manipulation'):
        raise ValueError(f'Unexpected failure category: {category}')
    return step_format(step, native=False) + '_' + category


def native_group(prompt, failed):
    if not failed or sorted(s['step_index'] for s in failed) != sorted(prompt['truth']['step_index']):
        raise ValueError(f"Native failure mismatch: {prompt['id']}")
    formats = {step_format(s, native=True) for s in failed}
    return 'all_shortened' if formats == {'shortened'} else 'at_least_one_full'


def cohort(path):
    pairs, groups, ids = defaultdict(dict), {}, set()
    with path.open() as stream:
        for prompt in map(json.loads, stream):
            kind = prompt['kind']
            if prompt['condition'] != 'steps_only' or kind not in (INSERTED, REMOVED):
                continue
            key = kind, prompt['trial']
            variant, pid = prompt['variant'], prompt['id']
            if variant not in ('original', 'injected') or variant in pairs[key] or pid in ids:
                raise ValueError(f'Invalid member: {pid}')
            pairs[key][variant] = pid
            ids.add(pid)
            message = prompt['messages'][-1]['content']
            if not message.startswith('EPISODE DATA:\n'):
                raise ValueError(f'Unexpected episode prefix: {pid}')
            episode, _ = json.JSONDecoder().raw_decode(message.removeprefix('EPISODE DATA:\n'))
            steps = episode['steps']
            if not steps or any(type(s['action_success']) is not bool for s in steps):
                raise ValueError(f'Invalid action outcomes: {pid}')
            failed = [s for s in steps if not s['action_success']]
            positive = variant == ('injected' if kind == INSERTED else 'original')
            if bool(failed) != positive or prompt['truth']['failures'] is not positive:
                raise ValueError(f'Incorrect ground truth: {pid}')
            if positive:
                groups[key] = (insertion_group(prompt, failed) if kind == INSERTED
                               else native_group(prompt, failed))
    if pairs.keys() != groups.keys() or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError('Incomplete paired cohort')
    if Counter(groups.values()) != {**STRATA, **NATIVE}:
        raise ValueError('Unexpected Table 8 or S10 denominators')
    return pairs, groups, ids


def rq1_outcomes(original, injected, kind):
    if kind == INSERTED:
        return pair_outcomes(original, injected)
    if kind == REMOVED:
        return pair_outcomes(injected, original)
    raise ValueError(f'Unexpected change: {kind}')


def counts(rows):
    return dict(n=len(rows), detections=sum(r['detection'] for r in rows),
                false_alarms=sum(r['false_alarm'] for r in rows),
                correct_pairs=sum(r['correct_pair'] for r in rows),
                unclear_negative=sum(r['unclear_original'] for r in rows),
                unclear_positive=sum(r['unclear_injected'] for r in rows))


def tables(inputs, students, pairs, groups, ids):
    inserted, native, pooled, details, events, records = [], [], [], [], [], []
    for arm in ('qwen', 'llama'):
        pool = defaultdict(list)
        for model in (*students, 'teacher'):
            texts = answers(inputs/arm/'ablation'/model/'answers.jsonl', ids)
            labels = {}
            for pid, raw in texts.items():
                text = TEACHER_PREFIX.sub('', raw).strip() if model == 'teacher' else raw
                labels[pid] = polarity(text)
                records.append([arm, model, pid, hashlib.sha256(raw.encode()).hexdigest(), labels[pid]])
            subsets = defaultdict(list)
            for key, pair in pairs.items():
                kind, trial = key
                group = groups[key]
                original, injected = labels[pair['original']], labels[pair['injected']]
                result = rq1_outcomes(original, injected, kind)
                subsets[group].append(result)
                subsets[kind].append(result)
                if kind == REMOVED and model != 'teacher':
                    pool[group].append(result)
                events.append(dict(arm=arm, model=model, trial=trial, kind=kind, group=group,
                                   original=original, injected=injected, correct_pair=result['correct_pair'],
                                   detection=result['detection'], false_alarm=result['false_alarm']))
            for group, rows in subsets.items():
                totals = counts(rows)
                if totals['false_alarms']:
                    raise ValueError(f'Unexpected alarm: {arm}/{model}/{group}')
                details.append(dict(arm=arm, model=model, group=group, **totals))
            inserted.append(dict(arm=arm, model=model,
                                 **{g: counts(subsets[g])['detections'] for g in STRATA}))
            native.append(dict(arm=arm, model=model, detections=counts(subsets[REMOVED])['detections']))
        for group, logs in NATIVE.items():
            total = counts(pool[group])
            pooled.append(dict(arm=arm, group=group, logs=logs,
                               detections=total['detections'], answers=total['n']))
    fingerprint = hashlib.sha256(json.dumps(sorted(records), separators=(',', ':')).encode()).hexdigest()
    return dict(table8=inserted, s10=native, s10_groups=pooled,
                rq1_summary=details, rq1_pairs=events), fingerprint


def evidence(root, output, students):
    reference = root/'results/reference_tables'
    if output.resolve() == reference.resolve():
        raise ValueError('Cannot overwrite reference tables')
    manifest = json.loads((root/'manifests/rq1_manifest.json').read_text())
    inputs = output/'inputs'
    for name in ('generation_inputs_manifest.json', 'replay_manifest.json'):
        if sha(root/'manifests'/name) != manifest['sources'][name]:
            raise ValueError(f'Changed input manifest: {name}')
        unpack(root, inputs, 'manifests/'+name)
    pairs, groups, ids = cohort(inputs/'tmp/eval_v3_20261019/injections_ablation.jsonl')
    results, fingerprint = tables(inputs, students, pairs, groups, ids)
    if fingerprint != manifest['verdicts_sha256']:
        raise ValueError('Answers or verdicts differ from the RQ1 archive')
    for name in ('table8', 's10', 's10_groups'):
        path = reference/(name+'.csv')
        if sha(path) != manifest['references'][path.name]:
            raise ValueError(f'Changed reference: {name}')
        keys = ('arm', 'group' if name == 's10_groups' else 'model')
        expected = references(path, keys)
        for row in results[name]:
            key = tuple(row[k] for k in keys)
            if expected.pop(key) != {k: str(v) for k, v in row.items()}:
                raise ValueError(f'{name} mismatch: {key}')
        if expected:
            raise ValueError(f'Incomplete table: {name}')
    for name, rows in results.items():
        with (output/(name+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified Table 8 and S10 across {len(results['rq1_pairs'])} paired responses.")
