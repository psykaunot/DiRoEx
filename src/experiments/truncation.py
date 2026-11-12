"""Shorten episode logs to an estimated 25,000-token budget.

Length is estimated as the JSON character count divided by three.
- Keep the first and last three steps complete; reduce middle-step fields.
- Clear replay failure reasons when the recorded action succeeded.
- Mark omitted steps explicitly when reducing fields is insufficient.
- Remove visibility-only summary transitions when over budget and record their count.
- Fall back to a summary-only record if the shortened steps still exceed the budget.
"""
import json

MAX_TOKENS, KEEP = 25000, 3
AUTONOMOUS = ['step_index', 'action_symbolic', 'action_success', 'error_message', 'llm_rationale',
              'llm_confidence', 'subgoal_id', 'is_recovery_attempt']
REPLAY = ['step_id', 'action_name', 'action_args', 'target_object', 'action_success', 'failure_reason']


def estimate(data):
    return len(json.dumps(data, ensure_ascii=False)) // 3


def replay(step):
    return 'action_name' in step


def cleaned(step):
    """Replay steps keep failure_reason only when the action failed."""
    if replay(step) and step.get('action_success') and step.get('failure_reason'):
        return {**step, 'failure_reason': None}
    return step


def minimal(step):
    if not replay(step):
        return {k: step.get(k) for k in AUTONOMOUS}
    out = {k: step.get(k) for k in REPLAY}
    changes = {o: c for o, c in (step.get('scene_changes') or {}).items() if set(c) - {'visible'}}
    out['scene_changes'] = {o: {k: v for k, v in c.items() if k != 'visible'} for o, c in changes.items()}
    return out


def slim_summary(episode):
    """Drop visibility-only transitions from summary.context_level.state_changes, counting them."""
    changes = ((episode.get('summary') or {}).get('context_level') or {}).get('state_changes')
    if not isinstance(changes, dict) or not isinstance(changes.get('transitions'), list):
        return episode
    kept = [x for x in changes['transitions'] if x.get('transition_type') not in ('appeared', 'disappeared')]
    dropped = len(changes['transitions']) - len(kept)
    if not dropped:
        return episode
    changes = {**changes, 'transitions': kept, 'visibility_transitions_omitted': dropped}
    context = {**episode['summary']['context_level'], 'state_changes': changes}
    return {**episode, 'summary': {**episode['summary'], 'context_level': context}}


def marker(steps):
    key = 'step_id' if replay(steps[0]) else 'step_index'
    first, last = steps[0].get(key), steps[-1].get(key)
    return dict(_omitted=True, description=f'Steps {first} to {last} ({len(steps)} steps) are not '
                'available in this log.')


def truncate(episode, max_tokens=MAX_TOKENS):
    """Return (episode, phase): phase 0 untouched, 1 slim middle, 2 marked middle, 3 summary only."""
    steps = [cleaned(s) for s in episode.get('steps') or []]
    full = {**episode, 'steps': steps} if 'steps' in episode else episode
    if estimate(full) <= max_tokens:
        return full, 0
    head, middle, tail = steps[:KEEP], steps[KEEP:max(KEEP, len(steps) - KEEP)], steps[max(KEEP, len(steps) - KEEP):]
    slim = slim_summary({**full, 'steps': head + [minimal(s) for s in middle] + tail})
    full = slim_summary(full)
    if estimate(slim) <= max_tokens:
        return slim, 1
    if middle:
        marked = {**full, 'steps': head + [marker(middle)] + tail}
        if estimate(marked) <= max_tokens:
            return marked, 2
    keys = ['episode_id', 'task_goal', 'task_description', 'goal_context', 'subgoals', 'summary',
            'episode_success', 'episode_failure_reason', 'total_recovery_attempts',
            'successful_recoveries', 'failed_recoveries']
    summary = {k: full[k] for k in keys if k in full}
    summary['_omitted'] = True
    summary['description'] = f'All {len(steps)} steps are not available in this log; only the summary is.'
    return summary, 3
