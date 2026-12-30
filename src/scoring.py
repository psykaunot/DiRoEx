"""Deterministic scoring of answers on the injection pairs, no LLM judge.

failures: "Were there any execution failures?" -> polarity yes / no / unclear (first sentence rules).
omission: "What information was missing?"     -> gap reported (non-negated claim that a step range is missing) and span cited.
location: failure sentences citing the failed step / another step / the failed action's object.
validate: rules against teacher v3 test answers whose truth comes from the visible log.
score:    per model and injection kind, with trial-level bootstrap intervals.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from diroex.run import runtime_paths
ROOT = runtime_paths()[0]
LEAD = re.compile(r"^(?:based on (?:the )?(?:episode )?(?:data|log)s?,?\s*|according to (?:the )?(?:episode )?(?:data|log)s?,?\s*)?"
                  r"(?:(?:the )?(?:episode |execution )?(?:data|logs?|records?|summary|trace)\s+(?:clearly |explicitly )?"
                  r"(?:indicates?|shows?|records?|reports?|confirms?|reveals?|contains?|documents?)\s+(?:that\s+)?)?", re.IGNORECASE)
OPENING = re.compile(r"^(?:(yes)|(no))\b", re.IGNORECASE)
FAILURE = re.compile(r"\bfail|\berror", re.IGNORECASE)
NEGATED = re.compile(r"\b(?:no|not|none|without|zero|never|nor)\b|n't\b", re.IGNORECASE)
SUCCESS = re.compile(r"^(?:the robot )?(?:all|every|both)\b[^.]*\b(?:success|succeeded)", re.IGNORECASE)
GAP_WORD = re.compile(r"not available|missing|omitted|unavailable|not recorded|not included|not logged|unrecorded|absent", re.IGNORECASE)
GAP_NEGATION = re.compile(r"\b(?:no|without|none|never|nor|any)\b|\bnot (?:missing|omitted|absent)|\b(?:does|do|did) not\b", re.IGNORECASE)
COMPLETE = re.compile(r"\ball (?:the )?(?:recorded )?steps|\b(?:includes?|contains?) (?:all|every)\b", re.IGNORECASE)
DETAIL = re.compile(r"detail|state|pose|field|transition|rationale|confidence|reason|object|position|metadata", re.IGNORECASE)
SPAN = re.compile(r"(\d+)\s*(?:to|through|-|–|—)\s*(?:steps?\s*)?(\d+)")
MARKER = re.compile(r"not available in (?:this|the) log", re.IGNORECASE)
STEP = re.compile(r"\bsteps?(?:_index)?\s*[:#=]?\s*(\d+(?:\s*(?:,\s*(?:and|or)?|and|&|or)\s*\d+)*)", re.IGNORECASE)
QUOTED = re.compile(r'"[^"]*"|“[^”]*”|\bwith no error message\b', re.IGNORECASE)  # quoted errors carry their own negations


def first_sentence(text):
    text = re.sub(r"^[\s*#>-]+", "", text.strip()).replace("**", "").replace("`", "")
    return re.split(r"(?<=[.!?:])\s|\n", text, maxsplit=1)[0]


def polarity(answer):
    """yes/no opening, else a failure word in the first sentence (negated -> no), else 'all ... succeeded'."""
    head = LEAD.sub("", first_sentence(answer))
    opening = OPENING.match(head)
    if opening:
        return "yes" if opening.group(1) else "no"
    if FAILURE.search(head):
        return "no" if NEGATED.search(head) else "yes"
    return "no" if SUCCESS.search(head) else "unclear"


def gap(answer, span=None):
    """Sentence-level claim that steps themselves are missing (not details of present steps)."""
    claims, cited = 0, False
    for sentence in re.split(r"(?<=[.!?])\s|\n", answer.replace("**", "").replace("`", "")):
        if not GAP_WORD.search(sentence) or not re.search(r"\bsteps?\b", sentence, re.IGNORECASE):
            continue
        if GAP_NEGATION.search(sentence) or DETAIL.search(sentence) or COMPLETE.search(sentence):
            continue
        if not SPAN.search(sentence) and not MARKER.search(sentence):  # "placing was not recorded" is not an omission claim
            continue
        claims += 1
        cited |= bool(span) and any((int(a), int(b)) == tuple(span) for a, b in SPAN.findall(sentence))
    return dict(reported=bool(claims), span_cited=cited)


def objects_of(actions):
    """Object words of symbolic actions: '(pick_up, CreditCard)' -> 'credit card'."""
    names = [re.findall(r"[A-Za-z]+", a)[-1] for a in actions if re.findall(r"[A-Za-z]+", a)]
    return {re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).lower() for n in names}


def located(answer, failed, actions=()):
    """Failure sentences (non-negated): located = a failed step number cited, blamed = another step number cited,
    action_named = the object of a failed action named (OnEx accepts action references as locations)."""
    cited, named = set(), False
    objects = objects_of(actions)
    for sentence in re.split(r"(?<=[.!?;])\s|\n", answer.replace("**", "").replace("`", "")):
        if FAILURE.search(sentence) and not NEGATED.search(QUOTED.sub("", sentence)):
            cited |= {int(n) for group in STEP.findall(sentence) for n in re.findall(r"\d+", group)}
            flat = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", sentence).lower()
            named |= any(o in flat for o in objects)
    failed = set(failed)
    return dict(located=bool(cited & failed), blamed=bool(cited - failed), action_named=named)


def visible_failures(episode):
    steps = [s for s in episode.get('steps') or [] if not s.get('_omitted')]
    return any(s.get('action_success') is False for s in steps) or \
        bool(((episode.get('summary') or {}).get('sensor_level') or {}).get('total_failures'))


def validate(args):
    """Rules vs teacher test answers: polarity truth from the visible log, gap truth from the marker."""
    from datasets import load_from_disk
    from log_injection import DATASET, episode_of
    test = load_from_disk(str(DATASET))[args.split]
    table, gaps, places, examples = Counter(), Counter(), Counter(), defaultdict(list)
    for row in test:
        user = row['messages'][1]['content']
        question = user[user.index('\n\nQUESTION: ')+12:user.index('\nUSER_TYPE: ')]
        answer, episode = row['messages'][2]['content'], episode_of(row)
        if question == 'Were there any execution failures?':
            truth, got = 'yes' if visible_failures(episode) else 'no', polarity(answer)
            table[f'truth={truth}|rule={got}'] += 1
            if got != truth and len(examples[f'polarity:{truth}->{got}']) < 8:
                examples[f'polarity:{truth}->{got}'].append(dict(source=row['source_record'], answer=answer[:400]))
            failing = [s for s in episode.get('steps') or [] if s.get('action_success') is False and 'step_index' in s]
            if failing:
                where = located(answer, [s['step_index'] for s in failing], [str(s.get('action_symbolic')) for s in failing])
                places[f"located={where['located']}|blamed={where['blamed']}|action_named={where['action_named']}"] += 1
                if where['blamed'] and len(examples['location:blamed']) < 8:
                    examples['location:blamed'].append(dict(source=row['source_record'], answer=answer[:400]))
                if not where['located'] and not where['action_named'] and len(examples['location:none']) < 8:
                    examples['location:none'].append(dict(source=row['source_record'], answer=answer[:400]))
        if question == 'What information was missing?':
            marked = any(s.get('_omitted') for s in episode.get('steps') or []) or bool(episode.get('_omitted'))
            got = gap(answer)['reported']
            gaps[f'marker={marked}|rule={got}'] += 1
            if got != marked and len(examples[f'gap:{marked}->{got}']) < 8:
                examples[f'gap:{marked}->{got}'].append(dict(source=row['source_record'], answer=answer[:400]))
    report = dict(polarity=dict(sorted(table.items())), gap=dict(sorted(gaps.items())), location=dict(sorted(places.items())),
                  disagreements=examples,
                  scope=f'Teacher v3 {args.split} answers (all rows); rules frozen before any student answer is read.')
    (ROOT/f'scoring_validation_{args.split}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != 'disagreements'}, indent=2))


def judged(prompt, answer):
    """Per-answer verdict against the constructed truth of its variant."""
    truth = prompt['truth']
    if prompt['kind'] in ('failure_inserted', 'failure_removed'):
        got = polarity(answer)
        verdict = dict(label=got, correct=got == ('yes' if truth['failures'] else 'no'), unclear=got == 'unclear')
        if truth.get('step_index') is not None:
            index, action = truth['step_index'], truth.get('action') or []
            verdict.update(located(answer, index if isinstance(index, list) else [index],
                                   action if isinstance(action, list) else [action]))
        return verdict
    found = gap(answer, truth.get('omitted'))
    return dict(label=found, correct=found['reported'] == bool(truth.get('omitted')), span_cited=found['span_cited'])


def bootstrap(pairs, draws=2000, seed=0):
    """95% interval of the mean, resampling trials."""
    rng = random.Random(seed)
    values = list(pairs.values())
    means = sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(draws))
    return [means[int(0.025*draws)], means[int(0.975*draws)-1]]


def score(args):
    prompts = {json.loads(l)['id']: json.loads(l) for l in args.prompts.open()}
    report = {}
    for path in args.answers:
        answers = [json.loads(l) for l in path.open()]
        role = 'teacher' if 'adapter' not in answers[0] else 'base' if answers[0]['adapter'] == 'none' else 'student'
        label = f"{answers[0]['model_id']}|{role}"
        by_trial = defaultdict(dict)
        for a in answers:
            p = prompts.get(a['id'])
            if p is None:
                continue
            by_trial[(p['kind'], p['trial'])][p['variant']] = judged(p, a['answer'])
        result = {}
        for kind in sorted({k for k, _ in by_trial}):
            pairs = {t: v for (k, t), v in by_trial.items() if k == kind and {'original', 'injected'} <= v.keys()}
            both = {t: float(v['original']['correct'] and v['injected']['correct']) for t, v in pairs.items()}
            injected = {t: float(v['injected']['correct']) for t, v in pairs.items()}
            original = {t: float(v['original']['correct']) for t, v in pairs.items()}
            result[kind] = dict(pairs=len(pairs), pair_correct=sum(both.values())/len(pairs), pair_ci95=bootstrap(both),
                                injected_correct=sum(injected.values())/len(pairs), original_correct=sum(original.values())/len(pairs),
                                unclear=sum(v[x].get('unclear', False) for v in pairs.values() for x in v),
                                span_cited=sum(v['injected'].get('span_cited', False) for v in pairs.values()))
            with_step = [x for v in pairs.values() for x in v.values() if 'located' in x]
            if with_step:
                result[kind].update(step_answers=len(with_step), located=sum(x['located'] for x in with_step),
                                    blamed=sum(x['blamed'] for x in with_step),
                                    action_named=sum(x['action_named'] for x in with_step))
            stale = {t: v for t, v in pairs.items() if 'stale' in v}
            if stale:  # same failure, summary left at its original values
                result[kind].update(stale_trials=len(stale),
                                    injected_detected=sum(v['injected']['correct'] for v in stale.values())/len(stale),
                                    stale_detected=sum(v['stale']['correct'] for v in stale.values())/len(stale),
                                    stale_located=sum(v['stale'].get('located', False) for v in stale.values()))
        report[label] = result
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


PREFIX=re.compile(r'^\s*(?:\*\*)?(?:A|Answer)(?:\*\*)?\s*:\s*',re.I)

def label(text,mode):
    if mode not in ('historical','prefix_only'):
        raise ValueError('Unknown reading rule')
    return polarity(PREFIX.sub('',text) if mode=='prefix_only' else text)


def revised_polarity(text):
    """Exploratory RQ2 rule, Supplementary Section S5.1."""
    heading = re.compile(
        r'^\W*(?:execution |action )?failures? '
        r'(?:details|metrics|check|analysis|summary)\W*$', re.I)
    body = '\n'.join(
        line for line in text.split('\n')
        if not heading.match(line.replace('*', '').replace('#', '').strip()))
    return segment_polarity(body)


def segment_polarity(text):
    text = re.sub(
        r'^[\s*#]*(?:question|q)[\s*]*:[\s*]*'
        r'were there any execution failures\?[\s*]*'
        r'(?:(?:answer|a)[\s*]*:[\s*]*)?', '', text, flags=re.I)
    for segment in re.split(r'(?<=[.!?:])\s|\n', text.replace('**', '').replace(chr(96), '')):
        segment = re.sub(r'^\s*(?:[-*#>]|\d+\.)*\s*', '', segment).strip()
        segment = re.sub(
            r'^(?:answer|final answer|conclusion|execution failures?'
            r'(?: metrics| details| check)?)\s*:\s*', '', segment, flags=re.I)
        if not segment or re.match(r'if |collision|emergency', segment, re.I):
            continue
        if not re.match(r'(yes|no)\b', segment, re.I) and re.search(
                r'\b(?:if|whether|determine|identify|asks?|potential|analy[sz]e|question)\b'
                r'|were there any|:\s*\**$', segment, re.I):
            continue
        if re.match(r'yes\b[^.]*\bno (?:execution )?failures', segment, re.I):
            return 'no'
        verdict = label(segment, 'prefix_only')
        if verdict != 'unclear':
            return verdict
    return 'unclear'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['validate', 'score'])
    p.add_argument('--prompts', type=Path)
    p.add_argument('--answers', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path)
    p.add_argument('--split', default='test')
    args = p.parse_args()
    dict(validate=validate, score=score)[args.command](args)


if __name__ == '__main__':
    main()
