"""Controlled log injections.

Each injected log is paired with its untouched original; the ground truth is constructed, no judge:
  failure_inserted  a failed first attempt is inserted before a successful step (no failure -> failure)
  failure_removed   the only failed step, retried successfully just after, is removed (failure -> none)
  steps_omitted     middle steps replaced by the truncation marker (complete -> gapped log)
Summaries follow the logger rules of DiRoEx src/logging.py summary_computer; `audit` checks that
these rules reproduce every stored summary field before any injection is built.

audit: CPU, field-by-field reproduction of stored summaries on phase-0 test episodes.
build: CPU, writes injections.jsonl (original and injected prompts, truth, provenance).
"""
import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

ROOT = WORK
DiRoEx = PROMPTING
OUTPUTS = DATA_ROOT
DATASET = OUTPUTS/'dataset_v3_1844876/diroex_sft'
LENGTHS = 'campaign_lengths_1844894_{}'
SEED, PER_TYPE, KEEP = 20261019, 150, 3
QUESTIONS = dict(failure_inserted=('correction', 'Were there any execution failures?'),
                 failure_removed=('correction', 'Were there any execution failures?'),
                 steps_omitted=('uncertainty', 'What information was missing?'))
USER_TYPE, DETAIL = 'expert', 'standard'
RETRY_WORDS = re.compile(r'fail|again|retry|re-?attempt|previous|unsuccessful|didn', re.IGNORECASE)
OBJECT_ID = re.compile(r'[A-Za-z]+_[0-9a-f]{6,}|[A-Z][a-z]+_\d|Target not found|Unrecognized action')
FAILURE_FIELDS = ('error_message', 'low_level_status', 'failure_code', 'failure_category', 'failure_details')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def episode_of(row):
    user = row['messages'][1]['content']
    return json.loads(user[len('EPISODE DATA:\n'):user.index('\n\nQUESTION: ')])


def verb(step):
    return str(step.get('action_symbolic')).strip('() ').split(',')[0].strip()


def failure_fields(step):
    """StepCore defaults for a failed step (DiRoEx src/models.py normalize_optional_fields)."""
    code = step.get('failure_code') or 'UNKNOWN_FAILURE'
    category = step.get('failure_category')
    if not category:
        domains = step.get('action_domains') or []
        category = ('navigation' if 'navigation' in domains else 'manipulation'
                    if {'manipulation', 'interaction'} & set(domains) else
                    'perception' if 'perception' in domains else 'planning')
    details = step.get('failure_details') or {'error_message': step.get('error_message')}
    return code, category, details


def summary_of(steps, stored):
    """Stored summary with every summary_computer field recomputed from steps (no plan episodes).

    Transitions are taken from the stored summary, since visible-object lists are not all kept in the
    extracted steps; callers shift their step indices when steps are inserted or removed.
    """
    out = copy.deepcopy(stored)
    transitions = stored['context_level']['state_changes']['transitions']
    subgoals, domains, domain_ok, attempts, successes = {}, Counter(), Counter(), Counter(), Counter()
    for step in steps:
        ok = step['action_success']
        sg = step.get('subgoal_id') or f"SG{step['step_index']}"
        if sg not in subgoals:
            subgoals[sg] = dict(id=sg, name=step.get('skill_id') or step['action_symbolic'], status='success' if ok else 'failed')
        elif not ok:
            subgoals[sg]['status'] = 'failed'
        for d in step['action_domains']:  # Counter insertion order as in summary_computer
            domains[d] += 1
            if ok:
                domain_ok[d] += 1
        attempts[step['action_symbolic']] += 1
        if ok:
            successes[step['action_symbolic']] += 1
    n, good = len(steps), sum(s['action_success'] for s in steps)
    sensor = out['sensor_level']
    sensor.update(total_steps=n, total_successes=good, total_failures=n-good, overall_success_rate=good/n,
                  domain_attempts=dict(domains), domain_successes=dict(domain_ok),
                  collisions_detected=sum(bool(s.get('collision_detected')) for s in steps),
                  emergency_stops=sum(bool(s.get('emergency_stop')) for s in steps), total_transitions=len(transitions),
                  objects_picked_up=sum(t['transition_type'] == 'picked_up' for t in transitions),
                  objects_released=sum(t['transition_type'] == 'released' for t in transitions))
    patterns = out['context_level']['action_patterns']
    patterns.update(action_attempts=dict(attempts), action_successes=dict(successes),
                    most_attempted_action=list(attempts.most_common(1)[0]),
                    most_failed_action=max(((a, attempts[a]-successes[a]) for a in attempts), key=lambda x: x[1])[0])
    for name, domain in (('navigation_statistics', 'navigation'), ('manipulation_statistics', 'manipulation')):
        tried = domains.get(domain, 0)
        out['context_level'][name] = dict(attempts=tried, successes=domain_ok.get(domain, 0),
                                          failure_rate=(1-domain_ok.get(domain, 0)/tried) if tried else 0)
    failed = defaultdict(list)
    for step in steps:
        if not step['action_success']:
            code, category, details = failure_fields(step)
            failed[step['action_symbolic']].append(dict(step_index=step['step_index'], error_message=step.get('error_message'),
                low_level_status=step.get('low_level_status'), failure_code=code, failure_category=category, failure_details=details))
    modes = []
    for action, items in failed.items():
        if len(items) >= 3:
            modes.append(dict(type='repeated_failure', action=action, occurrences=items, count=len(items),
                              summary=f"Action '{action}' failed {len(items)} times"))
        else:
            first = next(s for s in steps if s['step_index'] == items[0]['step_index'])
            code, category, _ = failure_fields(first)
            modes.append(dict(type='single_failure', action=action, domain=first['action_domains'], failure_code=code,
                              failure_category=category, occurrences=items, count=len(items),
                              summary=f"{code or 'FAILURE'} during {action} in domain {first['action_domains']}"))
    recovery = [s for s in steps if s.get('is_recovery_attempt')]
    out['critical_level'].update(has_failures=bool(modes), failure_modes=modes, failure_count=len(modes),
        collision_events=[dict(step_index=s['step_index'], action=s['action_symbolic']) for s in steps if s.get('collision_detected')],
        emergency_events=[dict(step_index=s['step_index'], action=s['action_symbolic']) for s in steps if s.get('emergency_stop')],
        recovery_attempts=len(recovery), successful_recoveries=sum(bool(s['action_success']) for s in recovery),
        failed_recoveries=sum(not s['action_success'] for s in recovery))
    completed = all(s['action_success'] for s in steps)
    out['task_completed'] = completed
    out['subgoals'] = list(subgoals.values())
    reasoning = out['reasoning_level']
    reasoning.update(task_completed=completed, execution_quality=good/n, primary_challenges=[m['summary'] for m in modes],
                     key_achievements=[f"{t['transition_type']}:{t['object']}@step{t['step_index']}" for t in transitions
                                       if t['transition_type'] in {'placed_on', 'placed_in', 'opened', 'toggled_on'}])
    out['natural_language_summary'] = (f"Mechanistic summary: success_rate={good/n:.2f}, failures={n-good}, "
                                       f"collisions={sensor['collisions_detected']}, plan_match={0:.2f}.")
    return out


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() | b.keys():
            yield from differences(a.get(k, '<absent>'), b.get(k, '<absent>'), f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            yield from differences(x, y, path+'[]')
    elif a != b and not (isinstance(a, float) and isinstance(b, (int, float)) and abs(a-b) < 1e-9):
        yield path


def recounted(episode):
    """Episode with summary, subgoals and recovery totals recomputed from its steps."""
    out = copy.deepcopy(episode)
    out['summary'] = summary_of(out['steps'], out['summary'])
    out['subgoals'] = copy.deepcopy(out['summary']['subgoals'])
    critical = out['summary']['critical_level']
    out.update(total_recovery_attempts=critical['recovery_attempts'], successful_recoveries=critical['successful_recoveries'],
               failed_recoveries=critical['failed_recoveries'])
    return out


def shifted(episode, start, delta):
    """Step indices >= start moved by delta, in steps and in stored summary references."""
    for step in episode['steps']:
        if step['step_index'] >= start:
            step['step_index'] += delta
    for t in episode['summary']['context_level']['state_changes']['transitions']:
        if t['step_index'] >= start:
            t['step_index'] += delta


def failure_inserted(episode, k, template):
    """Failed first attempt of step k (same action and rationale, no state change), then the original step."""
    out = copy.deepcopy(episode)
    steps = out['steps']
    shifted(out, steps[k]['step_index'], 1)
    attempt = copy.deepcopy(steps[k])
    attempt['step_index'] -= 1
    for field in ('agent_pose', 'held_objects', 'visible_objects', 'relations'):
        attempt[f'post_{field}'] = copy.deepcopy(attempt[f'pre_{field}'])
    attempt.update(action_success=False, pose_unchanged=True, collision_detected=False, emergency_stop=False,
                   **copy.deepcopy(template))
    if k:
        attempt['timestamp'] = (steps[k-1]['timestamp']+steps[k]['timestamp'])/2
    steps.insert(k, attempt)
    return recounted(out)


def failure_removed(episode, j):
    out = copy.deepcopy(episode)
    steps = out['steps']
    removed = steps.pop(j)
    if j < len(steps):  # a retry flag would point at a failure that no longer exists
        steps[j]['is_recovery_attempt'] = False
    shifted(out, removed['step_index']+1, -1)
    return recounted(out)


def same_state(step):
    return all(step.get(f'pre_{f}') == step.get(f'post_{f}') for f in ('held_objects', 'relations'))


def stop_reason(episode):
    return ((episode['summary'].get('reasoning_level') or {}).get('planner_outcome') or {}).get('stop_reason')


def episodes():
    """Raw logs of common-fit test trials outside the exposure register, with steps and summary.

    Each trial keeps its first fitting row; truncate(raw) must reproduce exactly the episode in that prompt.
    """
    from datasets import load_from_disk
    from truncation import truncate
    test = load_from_disk(str(DATASET))['test']
    exposed = set(json.loads((ROOT/'campaign_exposure_20261006.json').read_text())['canonical_trials'])
    fits = None
    for i in range(10):
        rows = {}
        for line in (OUTPUTS/LENGTHS.format(i)/'lengths.jsonl').open():
            r = json.loads(line)
            if r['split'] == 'test':
                rows[r['row']] = r['fits']
        fits = rows if fits is None else {k: v and rows[k] for k, v in fits.items()}
    paths = {json.loads(l)['episode_id']: json.loads(l)['path'] for l in (OUTPUTS/'extracted/manifest.jsonl').open()}
    seen, skipped = {}, Counter()
    for i, row in enumerate(test):
        trial = row['canonical_trial_id']
        if not fits[i] or trial in exposed or trial in seen:
            continue
        assert row['source_record'].startswith('qa_pairs/'), row['source_record']
        raw = json.loads((OUTPUTS/'extracted'/paths[row['episode_id']]).read_text())
        view, phase = truncate(raw)
        assert view == episode_of(row) and phase == row['truncation_phase'], (trial, phase)
        steps = raw.get('steps') or []
        if not steps or 'summary' not in raw or any('action_name' in s for s in steps):
            skipped['no_autonomous_steps_or_summary'] += 1
            continue
        seen[trial] = (i, raw, phase)
    return test, seen, skipped


def audit(args):
    from truncation import truncate
    _, seen, skipped = episodes()
    mismatches, stats, reproduced = Counter(), Counter(), 0
    for trial, (_, raw, phase) in seen.items():
        stats[f'phase={phase}'] += 1
        stats[f"plan_provided={raw['summary']['context_level']['plan_context'].get('plan_provided')}"] += 1
        diff = sorted(set(differences(recounted(raw), raw)))
        mismatches.update(diff)
        reproduced += not diff
        steps = raw['steps']
        failed = [j for j, s in enumerate(steps) if not s['action_success']]
        stats[f'failures={min(len(failed), 4)}'] += 1
        stats[f'stop_reason={stop_reason(raw)}|failures>0={bool(failed)}'] += 1
        for j in failed:
            stats[f'failed_no_state_change={same_state(steps[j])}'] += 1
            nxt = steps[j+1] if j+1 < len(steps) else None
            stats[f"next_mentions_retry={bool(nxt and RETRY_WORDS.search(str(nxt.get('llm_rationale'))))}"] += 1
            stats[f"next_same_action={bool(nxt and nxt['action_symbolic'] == steps[j]['action_symbolic'])}"] += 1
            stats[f"next_recovery_flag={bool(nxt and nxt.get('is_recovery_attempt'))}"] += 1
    report = dict(episodes=len(seen), skipped=dict(skipped), fully_reproduced=reproduced, stats=dict(sorted(stats.items())),
                  field_mismatches=dict(mismatches.most_common()))
    (ROOT/'injection_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def templates(seen):
    """Most frequent real failure per action verb, without object-specific error messages."""
    pool = defaultdict(Counter)
    for _, raw, _ in seen.values():
        for s in raw['steps']:
            if s['action_success'] is False and not s.get('collision_detected') and not s.get('emergency_stop') \
                    and not OBJECT_ID.search(str(s.get('error_message'))):
                code, category, details = failure_fields(s)
                pool[verb(s)][json.dumps(dict(error_message=s.get('error_message'), low_level_status=s.get('low_level_status'),
                    failure_code=code, failure_category=category, failure_details=details), sort_keys=True)] += 1
    return {v: json.loads(c.most_common(1)[0][0]) for v, c in pool.items()}


def removable(raw):
    """All failed steps removable: no state change, next rationale silent on retries, not a failure-limit stop."""
    steps = raw['steps']
    failed = [j for j, s in enumerate(steps) if not s['action_success']]
    if not 1 <= len(failed) <= 3 or stop_reason(raw) == 'max_failures':
        return None
    for j in failed:
        nxt = steps[j+1] if j+1 < len(steps) else None
        if not same_state(steps[j]) or steps[j].get('collision_detected') or steps[j].get('emergency_stop') \
                or (nxt and RETRY_WORDS.search(str(nxt.get('llm_rationale')))):
            return None
    return failed


def lengths_ok(tokenizers, messages):
    """Common-fit rule of the campaign (prompt + 2048 reserve within 32768) for all 10 tokenizers."""
    return all(len(t.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))+2048 <= 32768
               for t in tokenizers)


def build(args):
    sys.path.insert(0, str(DiRoEx))
    from transformers import AutoTokenizer
    from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot
    from diroex.prompting.format_dataset import _build_system_prompt, _build_user_prompt
    from truncation import truncate, marker
    test, seen, _ = episodes()
    manifest = json.loads((ROOT/'tokenizer_manifest.json').read_text())['models']
    tokenizers = [AutoTokenizer.from_pretrained(m['snapshot_path'], local_files_only=True) for m in manifest]
    fewshot = load_fewshot()
    failure_templates = templates(seen)
    rng = random.Random(SEED)
    candidates = defaultdict(list)
    for trial in sorted(seen):
        row, raw, phase = seen[trial]
        steps = raw['steps']
        if phase not in (0, 1):  # phase 2 can hide the edited step behind the omission marker
            pass
        elif not any(not s['action_success'] for s in steps):
            ks = [k for k in range(1, len(steps)) if verb(steps[k]) in failure_templates]
            if ks:
                candidates['failure_inserted'].append((trial, dict(k=rng.choice(ks))))
        elif removable(raw):
            candidates['failure_removed'].append((trial, dict(failed=removable(raw))))
        if phase in (0, 1) and len(steps) >= 2*KEEP+3:
            candidates['steps_omitted'].append((trial, {}))
    chosen = {kind: sorted(rng.sample(c, min(PER_TYPE, len(c)))) for kind, c in sorted(candidates.items())}
    records, rejected = [], Counter()
    for kind, picks in chosen.items():
        category, question = QUESTIONS[kind]
        shots = get_examples_for(fewshot, category=category, user_type=USER_TYPE, n=2)
        system = _build_system_prompt(category, USER_TYPE, shots)
        for trial, where in picks:
            row, raw, phase = seen[trial]
            original = episode_of(test[row])
            steps = raw['steps']
            if kind == 'failure_inserted':
                k = where['k']
                template = failure_templates[verb(steps[k])]
                injected, injected_phase = truncate(failure_inserted(raw, k, template))
                truth = dict(original=dict(failures=False), injected=dict(failures=True, step_index=steps[k]['step_index'],
                             action=steps[k]['action_symbolic']))
                where.update(template=template)
            elif kind == 'failure_removed':
                edited = raw
                for j in reversed(where['failed']):
                    edited = failure_removed(edited, j)
                injected, injected_phase = truncate(edited)
                truth = dict(original=dict(failures=True, step_index=[steps[j]['step_index'] for j in where['failed']],
                             action=[steps[j]['action_symbolic'] for j in where['failed']]), injected=dict(failures=False))
            else:
                visible = original['steps']
                middle = visible[KEEP:len(visible)-KEEP]
                injected, injected_phase = {**original, 'steps': visible[:KEEP]+[marker(middle)]+visible[len(visible)-KEEP:]}, phase
                truth = dict(original=dict(omitted=None), injected=dict(omitted=[middle[0]['step_index'], middle[-1]['step_index']]))
            if injected_phase != phase:  # the injection must not change how the truncator presents the log
                rejected[f'{kind}:phase_changed'] += 1
                continue
            pair = []
            for variant, episode in (('original', original), ('injected', injected)):
                text = json.dumps(episode, ensure_ascii=False)
                messages = [dict(role='system', content=system),
                            dict(role='user', content=_build_user_prompt(text, question, USER_TYPE, DETAIL))]
                pair.append(dict(id=f'{kind}:{trial}:{variant}', trial=trial, kind=kind, variant=variant, source_row=row,
                                 truncation_phase=phase, category=category, question=question, user_type=USER_TYPE,
                                 detail_level=DETAIL, truth=truth[variant], injection=where, messages=messages, episode_sha256=sha(text)))
            assert test[row]['messages'][1]['content'].startswith(
                f"EPISODE DATA:\n{json.dumps(original, ensure_ascii=False)}\n\nQUESTION: ")
            if not all(lengths_ok(tokenizers, r['messages']) for r in pair):
                rejected[f'{kind}:length'] += 1
                continue
            records.extend(pair)
    with (ROOT/'injections.jsonl').open('x') as out:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False)+'\n')
    report = dict(seed=SEED, per_type=PER_TYPE, eligible_episodes=len(seen), candidates={k: len(v) for k, v in candidates.items()},
                  chosen={k: len(v) for k, v in chosen.items()}, rejected=dict(rejected),
                  pairs=dict(Counter(r['kind'] for r in records if r['variant'] == 'original')),
                  phases=dict(Counter(f"{r['kind']}:{r['truncation_phase']}" for r in records if r['variant'] == 'original')),
                  records=len(records), failure_templates=failure_templates, questions=QUESTIONS, user_type=USER_TYPE,
                  detail_level=DETAIL, code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))})
    (ROOT/'injection_build.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def stale(args):
    """Third variant of each failure_inserted pair: injected steps, original summary (does the answer read the steps?)."""
    from transformers import AutoTokenizer
    manifest = json.loads((ROOT/'tokenizer_manifest.json').read_text())['models']
    tokenizers = [AutoTokenizer.from_pretrained(m['snapshot_path'], local_files_only=True) for m in manifest]
    records = defaultdict(dict)
    for line in (ROOT/'injections.jsonl').open():
        r = json.loads(line)
        if r['kind'] == 'failure_inserted':
            records[r['trial']][r['variant']] = r
    out, rejected = [], Counter()
    for trial in sorted(records):
        original, injected = records[trial]['original'], records[trial]['injected']
        user = injected['messages'][1]['content']
        head, tail = user.split('\n\nQUESTION: ', 1)
        steps = json.loads(head[len('EPISODE DATA:\n'):])['steps']
        before = json.loads(original['messages'][1]['content'].split('\n\nQUESTION: ', 1)[0][len('EPISODE DATA:\n'):])
        episode = {k: (steps if k == 'steps' else v) for k, v in before.items()}
        text = json.dumps(episode, ensure_ascii=False)
        messages = [injected['messages'][0], dict(role='user', content=f'EPISODE DATA:\n{text}\n\nQUESTION: {tail}')]
        if not lengths_ok(tokenizers, messages):
            rejected['length'] += 1
            continue
        out.append({**injected, 'id': f'failure_inserted:{trial}:stale', 'variant': 'stale',
                    'truth': {**injected['truth'], 'summary_stale': True}, 'messages': messages, 'episode_sha256': sha(text)})
    with (ROOT/'injections_stale.jsonl').open('x') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    report = dict(records=len(out), rejected=dict(rejected), source_sha256=hashlib.sha256((ROOT/'injections.jsonl').read_bytes()).hexdigest(),
                  rule='steps of the injected variant, every other field (summary, subgoals, recovery totals) from the original')
    (ROOT/'injection_stale.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['audit', 'build', 'stale'])
    args = p.parse_args()
    dict(audit=audit, build=build, stale=stale)[args.command](args)


if __name__ == '__main__':
    main()
