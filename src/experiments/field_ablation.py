"""Field ablation of the frozen edited pairs.

Which part of the log does an answer depend on? Each variant (original, edited) of every pair is re-presented with
one change, the truth of that variant unchanged:
  steps_only    summary, subgoals and recovery totals removed: the answer can only come from the steps
  summary_only  steps removed (failure pairs only): the answer can only come from the summary and subgoals
  irrelevant    the rationale of one successful, non-edited step replaced by another step's rationale of the
                same episode (failure pairs only): a correct answer must not change (invariance test)
Inputs and rules of log_injection.py and diroex.scoring are used unchanged; output injections_ablation.jsonl.
CPU (tokenizers for the common-fit length rule).
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

from log_injection import RETRY_WORDS, lengths_ok, sha

ROOT = WORK
SEED = 20261024
SUMMARY_KEYS = ('summary', 'subgoals', 'total_recovery_attempts', 'successful_recoveries', 'failed_recoveries')


def split(record):
    user = record['messages'][1]['content']
    head, tail = user.split('\n\nQUESTION: ', 1)
    return json.loads(head[len('EPISODE DATA:\n'):]), tail


def steps_only(episode, rng):
    return {k: v for k, v in episode.items() if k not in SUMMARY_KEYS}


def summary_only(episode, rng):
    return {**episode, 'steps': []}


def irrelevant(episode, rng, edited=()):
    """Swap in another step's rationale on a successful step outside the edit; None if no clean pair exists."""
    steps = [dict(s) for s in episode.get('steps') or []]
    clean = lambda s: isinstance(s.get('llm_rationale'), str) and s['llm_rationale'] != 'forced_action' \
        and not RETRY_WORDS.search(s['llm_rationale'])
    targets = [i for i, s in enumerate(steps) if s.get('action_success') and s.get('step_index') not in edited and clean(s)]
    for i in rng.sample(targets, len(targets)):
        donors = [s['llm_rationale'] for s in steps if clean(s) and s['llm_rationale'] != steps[i]['llm_rationale']]
        if donors:
            steps[i]['llm_rationale'] = rng.choice(donors)
            return {**episode, 'steps': steps}
    return None


def edited_steps(record):
    """Step indices touched by the edit, kept out of the irrelevant swap."""
    truth = record['truth'].get('step_index')
    return set(truth if isinstance(truth, list) else [truth] if truth is not None else [])


def main():
    from transformers import AutoTokenizer
    manifest = json.loads((ROOT/'tokenizer_manifest.json').read_text())['models']
    tokenizers = [AutoTokenizer.from_pretrained(m['snapshot_path'], local_files_only=True) for m in manifest]
    pairs = {}
    for line in (ROOT/'injections.jsonl').open():
        r = json.loads(line)
        pairs.setdefault((r['kind'], r['trial']), {})[r['variant']] = r
    rng = random.Random(SEED)
    out, rejected = [], Counter()
    conditions = dict(steps_only=steps_only, summary_only=summary_only, irrelevant=irrelevant)
    for (kind, trial), variants in sorted(pairs.items()):
        names = ['steps_only'] if kind == 'steps_omitted' else list(conditions)
        protected = edited_steps(variants['original']) | edited_steps(variants['injected'])
        for condition in names:
            built = []
            for variant in ('original', 'injected'):
                record = variants[variant]
                episode, tail = split(record)
                changed = irrelevant(episode, rng, protected) if condition == 'irrelevant' else conditions[condition](episode, rng)
                if changed is None:
                    break
                text = json.dumps(changed, ensure_ascii=False)
                messages = [record['messages'][0], dict(role='user', content=f'EPISODE DATA:\n{text}\n\nQUESTION: {tail}')]
                built.append({**record, 'id': f'{kind}:{trial}:{condition}:{variant}', 'variant': variant, 'condition': condition,
                              'messages': messages, 'episode_sha256': sha(text)})
            if len(built) < 2:
                rejected[f'{kind}:{condition}:no_clean_step'] += 1
            elif not all(lengths_ok(tokenizers, r['messages']) for r in built):
                rejected[f'{kind}:{condition}:length'] += 1
            else:
                out.extend(built)
    with (ROOT/'injections_ablation.jsonl').open('x') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    report = dict(records=len(out), seed=SEED, rejected=dict(rejected),
                  pairs=dict(Counter(f"{r['kind']}:{r['condition']}" for r in out if r['variant'] == 'original')),
                  source_sha256=hashlib.sha256((ROOT/'injections.jsonl').read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'injection_ablation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
