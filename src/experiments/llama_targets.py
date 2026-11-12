"""Generate and build targets for the second teacher, Llama-3.1-8B-Instruct.

Uses the selected training/evaluation rows and the same student-visible prompts.
Commands generate targets, resample example-range leakage, extend replacement
rows, check outputs and build the resulting dataset and training plan.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

ROOT = WORK
DiRoEx = PROMPTING
sys.path[:0] = [str(DiRoEx), str(DiRoEx/'tmp/teacher_regeneration_20261014')]
PLAN = WORK/'plan.json'
STEPS = 10000
SAMPLING = dict(temperature=0.3, top_p=0.95, max_tokens=8192, seeds=[42, 43], context=40960)
PREFIX = re.compile(r'^\s*(?:ANSWER:\s*)+', re.IGNORECASE)
LEAK = re.compile(r'steps?\s+2\s*(?:to|-|\u2013|through)\s*40', re.IGNORECASE)  # teacher_targets_v3/exclusions.json
RESAMPLE_SEEDS = [44, 45]


def selected():
    """(split, row) of every row a student trains or validates on, in plan order, without repeats."""
    plan = json.loads(PLAN.read_text())
    keys = {}
    for split, refs in (('train', plan['train_rows'][:STEPS]), ('eval', plan['eval_rows'])):
        for ref in refs:
            keys.setdefault((split, ref['row']), None)
    return plan, list(keys)


def teacher_messages(row, fewshot):
    from diroex.prompting.generate_qa import _build_prompt
    from diroex.prompting.fewshot_loader import get_examples_for
    from diroex.prompting.generate_qa import ANCHOR, GAP_RULE_V3
    user = row['messages'][1]['content']
    episode = user[len('EPISODE DATA:\n'):user.index('\n\nQUESTION: ')]
    question = user[user.index('\n\nQUESTION: ')+12:user.index('\nUSER_TYPE: ')]
    shots = get_examples_for(fewshot, category=row['category'], user_type=row['user_type'], n=2)
    built = _build_prompt(episode_json=episode, question=question, user_type=row['user_type'],
                          detail_level=row['detail_level'], fewshot_examples=shots)
    assert ANCHOR in built['system']
    return [dict(role='system', content=built['system'].replace(ANCHOR, ANCHOR+GAP_RULE_V3, 1)),
            dict(role='user', content=built['user'])]


def generate(args, keys=None):
    from datasets import load_from_disk
    from diroex.prompting.fewshot_loader import load_fewshot
    from vllm import LLM, SamplingParams
    plan, selection = selected()
    keys = keys or selection
    dataset = load_from_disk(plan['dataset'])
    fewshot = load_fewshot()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/f'shard_{args.shard:02d}_of_{args.shards:02d}.jsonl'
    done = {(r['split'], r['row']) for r in map(json.loads, path.open())} if path.exists() else set()
    mine = [k for i, k in enumerate(keys) if i % args.shards == args.shard and k not in done]
    mine = mine[:args.limit] if args.limit else mine
    llm = LLM(model=str(args.model_path), dtype='bfloat16', max_model_len=SAMPLING['context'], seed=42,
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    (args.output/'contract.json').write_text(json.dumps(dict(SAMPLING, teacher=str(args.model_path), engine='vllm offline',
        prompt='generate_qa._build_prompt + diroex.prompting.generate_qa.GAP_RULE_V3', rows=len(keys), plan=str(PLAN)), indent=2))
    tick = time.monotonic()
    for start in range(0, len(mine), args.batch):
        chunk = mine[start:start+args.batch]
        prompts = [teacher_messages(dataset[split][row], fewshot) for split, row in chunk]
        pending, outputs = list(range(len(chunk))), {}
        for attempt, seed in enumerate(SAMPLING['seeds']):
            params = SamplingParams(temperature=SAMPLING['temperature'], top_p=SAMPLING['top_p'],
                                    max_tokens=SAMPLING['max_tokens'], seed=seed)
            results = llm.chat([prompts[i] for i in pending], params, use_tqdm=False)
            for i, r in zip(pending, results):
                outputs[i] = (r.outputs[0], attempt, len(r.prompt_token_ids))
            pending = [i for i in pending if outputs[i][0].finish_reason == 'length']
            if not pending:
                break
        with path.open('a') as out:
            for i, (split, row) in enumerate(chunk):
                o, attempt, n = outputs[i]
                out.write(json.dumps(dict(split=split, row=row, source=dataset[split][row]['source_record'], raw_output=o.text,
                    finish_reason=o.finish_reason, attempt=attempt, prompt_tokens=n, generated_tokens=len(o.token_ids)),
                    ensure_ascii=False)+'\n')
        print(json.dumps(dict(done=start+len(chunk), of=len(mine), seconds=round(time.monotonic()-tick))), flush=True)


def targets(folder, resampled=None):
    rows = {}
    for path in sorted(folder.glob('shard_*.jsonl')):
        for r in map(json.loads, path.open()):
            rows[r['split'], r['row']] = r
    if resampled:
        for r in map(json.loads, (resampled/'resample.jsonl').open()):
            rows[r['split'], r['row']] = r
    return rows


def resample(args):
    from datasets import load_from_disk
    from diroex.prompting.fewshot_loader import load_fewshot
    from vllm import LLM, SamplingParams
    plan, keys = selected()
    rows = targets(args.targets)
    leaked = [k for k in keys if LEAK.search(rows[k]['raw_output'])]
    dataset = load_from_disk(plan['dataset'])
    fewshot = load_fewshot()
    args.output.mkdir(parents=True, exist_ok=False)
    prompts = {k: teacher_messages(dataset[k[0]][k[1]], fewshot) for k in leaked}
    llm = LLM(model=str(args.model_path), dtype='bfloat16', max_model_len=SAMPLING['context'], seed=42,
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    kept, pending = {}, list(leaked)
    for seed in RESAMPLE_SEEDS:
        params = SamplingParams(temperature=SAMPLING['temperature'], top_p=SAMPLING['top_p'], max_tokens=SAMPLING['max_tokens'], seed=seed)
        for k, r in zip(pending, llm.chat([prompts[k] for k in pending], params, use_tqdm=False)):
            o = r.outputs[0]
            kept[k] = dict(split=k[0], row=k[1], source=rows[k]['source'], raw_output=o.text, finish_reason=o.finish_reason,
                           attempt=rows[k]['attempt'], seed=seed, prompt_tokens=len(r.prompt_token_ids), generated_tokens=len(o.token_ids),
                           replaced_raw_sha256=hashlib.sha256(rows[k]['raw_output'].encode()).hexdigest())
        pending = [k for k in pending if kept[k]['finish_reason'] == 'length' or LEAK.search(kept[k]['raw_output'])]
        if not pending:
            break
    with (args.output/'resample.jsonl').open('x') as out:
        for k in leaked:
            out.write(json.dumps(kept[k], ensure_ascii=False)+'\n')
    report = dict(leaked=dict(Counter(k[0] for k in leaked)), seed_used=dict(Counter(kept[k]['seed'] for k in leaked)),
                  still_leaking=dict(Counter(k[0] for k in pending)), length_cut=sum(kept[k]['finish_reason'] == 'length' for k in leaked),
                  sampling=SAMPLING, seeds=RESAMPLE_SEEDS, targets=str(args.targets))
    (args.output/'resample_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def excluded(rows):
    """Targets quoting the GAP_RULE_V3 example, and resampled targets cut at the token limit (degenerate loops)."""
    return {k for k, r in rows.items() if LEAK.search(r['raw_output']) or (r.get('seed') in RESAMPLE_SEEDS and r['finish_reason'] == 'length')}


def extend(args):
    plan, _ = selected()
    rows = targets(args.targets, args.resampled)
    dropped = excluded(rows)
    kept = [r for r in plan['train_rows'][:STEPS] if ('train', r['row']) not in dropped]
    need = STEPS-len(kept)
    keys = list(dict.fromkeys(('train', r['row']) for r in plan['train_rows'][STEPS:] if ('train', r['row']) not in rows))
    keys = keys[:need+max(20, need//5)]
    print(json.dumps(dict(dropped_train_refs=need, generated=len(keys))), flush=True)
    generate(args, keys)


def check(args):
    _, keys = selected()
    rows = targets(args.output)
    answers = {k: PREFIX.sub('', r['raw_output']).strip() for k, r in rows.items()}
    report = dict(expected=len(keys), written=len(rows), missing=len(set(keys)-rows.keys()),
                  finish=Counter(r['finish_reason'] for r in rows.values()), attempt=Counter(r['attempt'] for r in rows.values()),
                  empty=sum(not a for a in answers.values()), answer_prefix=sum(PREFIX.match(r['raw_output']) is not None for r in rows.values()),
                  prompt_echo=sum('EPISODE DATA' in a for a in answers.values()),
                  generated_tokens_mean=sum(r['generated_tokens'] for r in rows.values())/max(len(rows), 1),
                  generated_tokens_max=max((r['generated_tokens'] for r in rows.values()), default=0))
    (args.output/'check_report.json').write_text(json.dumps(report, indent=2, default=dict))
    print(json.dumps(report, indent=2, default=dict))


def digest(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build(args):
    from datasets import DatasetDict, load_from_disk
    plan, keys = selected()
    first = set(keys)
    rows = targets(args.targets, args.resampled)
    assert set(keys) <= rows.keys(), f'{len(set(keys)-rows.keys())} targets missing'
    if args.extended:
        rows.update(targets(args.extended))
    dropped = excluded(rows) if args.resampled else set()  # still leaking or cut after resample
    train = [r for r in plan['train_rows'] if ('train', r['row']) in rows and ('train', r['row']) not in dropped][:STEPS]
    assert not args.extended or len(train) == STEPS, f'{len(train)} train rows'
    plan = {**plan, 'train_rows': train, 'eval_rows': [r for r in plan['eval_rows'] if ('eval', r['row']) not in dropped]}
    keys = list(dict.fromkeys([('train', r['row']) for r in train]+[('eval', r['row']) for r in plan['eval_rows']]))
    answers = {k: PREFIX.sub('', rows[k]['raw_output']).strip() for k in keys}
    assert all(answers.values()), 'empty target'
    dataset = load_from_disk(plan['dataset'])

    def replaced(split):
        def swap(row, index):
            key = (split, index)
            if key in answers:
                assert row['source_record'] == rows[key]['source']
                row['messages'] = row['messages'][:2]+[dict(role='assistant', content=answers[key])]
                row['teacher_thinking'] = ''
                row['teacher_raw_sha256'] = hashlib.sha256(rows[key]['raw_output'].encode()).hexdigest()
                row['conversation_sha256'] = digest(row['messages'])
            return row
        return dataset[split].map(swap, with_indices=True)

    out = DatasetDict({s: replaced(s) for s in dataset})
    args.output.mkdir(parents=True, exist_ok=False)
    out.save_to_disk(str(args.output/'diroex_sft'))
    reloaded = load_from_disk(str(args.output/'diroex_sft'))
    refresh = lambda split, refs: [{**ref, 'messages_sha256': digest(reloaded[split][ref['row']]['messages'])} for ref in refs]
    new_plan = {**plan, 'dataset': str(args.output/'diroex_sft'), 'train_rows': refresh('train', plan['train_rows'][:STEPS]),
                'longest_train_rows': [], 'eval_rows': refresh('eval', plan['eval_rows']),
                'teacher': 'meta-llama/Llama-3.1-8B-Instruct', 'targets': str(args.targets),
                'selection': plan['selection']+' Teacher replaced by Llama-3.1-8B-Instruct on these rows only (llama_targets.py).'
                + (' Rows still quoting the GAP_RULE_V3 example or cut at the token limit after resample dropped, train topped up with the next plan rows.'
                   if args.resampled else '')}
    args.plan.write_text(json.dumps(new_plan))
    report = dict(rows_replaced=len(answers), splits={s: len(d) for s, d in out.items()}, plan=str(args.plan),
                  resampled=str(args.resampled), extended=str(args.extended),
                  dropped_after_resample=dict(Counter(k[0] for k in dropped)),
                  train_rows_after_10000=sum(('train', r['row']) not in first for r in train),
                  train_rows=len(new_plan['train_rows']), eval_rows=len(new_plan['eval_rows']),
                  prefix_stripped=sum(PREFIX.match(rows[k]['raw_output']) is not None for k in keys),
                  builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'dataset_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['generate', 'resample', 'extend', 'check', 'build'])
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--targets', type=Path)
    p.add_argument('--plan', type=Path)
    p.add_argument('--resampled', type=Path)
    p.add_argument('--extended', type=Path)
    args = p.parse_args()
    dict(generate=generate, resample=resample, extend=extend, check=check, build=build)[args.command](args)


if __name__ == '__main__':
    main()
