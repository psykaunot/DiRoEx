"""Generate and audit primary-teacher targets, then build split SFT datasets.

Commands: audit input lengths, smoke-test generation, generate targets, check
outputs and build training data from the retained answers.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

from truncation import MAX_TOKENS, estimate, truncate

DATA = DATA_ROOT
CONTEXT, MAX_NEW = 40960, 8192
FAMILIES = {'extracted': 'qa_pairs', 'extracted_replay': 'qa_pairs_replay'}


def blank(step):
    return isinstance(step, dict) and not step.get('_omitted') and step.get('action_symbolic') is None \
        and not step.get('action_name')


def audit(args):
    report = dict(budget=MAX_TOKENS, families={})
    for extracted, qa in FAMILIES.items():
        phases, splits, blanks, over, stale = Counter(), Counter(), 0, 0, 0
        largest = 0
        for line in (DATA / extracted / 'manifest.jsonl').open():
            entry = json.loads(line)
            episode = json.loads((DATA / extracted / entry['path']).read_text())
            stale += sum(1 for s in episode.get('steps') or [] if 'action_name' in s
                         and s.get('action_success') and s.get('failure_reason'))
            out, phase = truncate(episode)
            phases[f"{entry['split']}:{phase}"] += 1
            size = estimate(out)
            largest = max(largest, size)
            over += size > MAX_TOKENS
            blanks += sum(blank(s) for s in out.get('steps') or [])
        records = Counter()
        for path in sorted((DATA / qa).glob('*_qa.jsonl')):
            with path.open('rb') as f:
                records[path.name] = sum(1 for line in f if line.strip())
        report['families'][extracted] = dict(phases=dict(sorted(phases.items())), qa_records=dict(records),
                                             blank_steps_after=blanks, over_budget=over, largest_estimate=largest,
                                             stale_failure_reason_steps=stale)
    for name in ['truncation.py', 'teacher_regeneration.py']:
        report[f'{name}_sha256'] = hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def smoke(args):
    """GPU: vLLM generation on pilot prompts, thinking per case, raw output and trace kept."""
    import time
    from vllm import LLM, SamplingParams
    from diroex.prompting.generate_qa import extract_emitted_thinking
    inputs = json.loads((args.inputs / 'inputs.json').read_text())
    assert hashlib.sha256((args.inputs / 'inputs.json').read_bytes()).hexdigest() == \
        json.loads((args.inputs / 'report.json').read_text())['inputs_sha256']
    cases = inputs['cases']
    llm = LLM(model=str(args.model_path), dtype='bfloat16', max_model_len=40960, seed=42,
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    params = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=8192, seed=42)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(settings=dict(engine='vllm offline', temperature=0.3, top_p=0.95, max_tokens=8192, seed=42),
                  inputs=str(args.inputs), cases=len(cases))
    tick = time.monotonic()
    with (args.output / 'generations.jsonl').open('x') as out:
        for thinking in (True, False):
            group = [c for c in cases if c.get('thinking', True) == thinking]
            if not group:
                continue
            results = llm.chat([c['messages'] for c in group], params, use_tqdm=False,
                               chat_template_kwargs=dict(enable_thinking=thinking))
            for c, r in zip(group, results):
                o = r.outputs[0]
                trace = extract_emitted_thinking(o.text)
                out.write(json.dumps(dict(id=c['id'], condition=c['condition'], thinking_enabled=thinking,
                                          prompt_tokens=len(r.prompt_token_ids), generated_tokens=len(o.token_ids),
                                          finish_reason=o.finish_reason, raw_output=o.text, thinking=trace,
                                          answer=trace.pop('answer_region').strip()), ensure_ascii=False) + '\n')
    report['seconds'] = time.monotonic() - tick
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def records(shard, shards):
    """Every QA record in a fixed global order; yields those of this shard."""
    n = 0
    for extracted, qa in FAMILIES.items():
        for path in sorted((DATA / qa).glob('*_qa.jsonl')):
            with path.open() as f:
                for line_no, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    if n % shards == shard:
                        yield extracted, f'{qa}/{path.name}:{line_no}', json.loads(line)
                    n += 1


def generate(args):
    """GPU: v3 teacher targets for one shard; thinking on; raw output and trace kept; resumable."""
    import sys
    import time
    from diroex.prompting.generate_qa import _build_prompt
    from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot
    from diroex.prompting.generate_qa import ANCHOR, GAP_RULE_V3
    from diroex.prompting.generate_qa import extract_emitted_thinking
    from vllm import LLM, SamplingParams
    fewshot = load_fewshot()
    paths = {}
    for extracted in FAMILIES:
        for line in (DATA / extracted / 'manifest.jsonl').open():
            e = json.loads(line)
            paths[extracted, e['episode_id']] = e['path']
    args.output.mkdir(parents=True, exist_ok=True)
    out_path = args.output / f'shard_{args.shard:02d}_of_{args.shards:02d}.jsonl'
    done = set()
    if out_path.exists():
        done = {json.loads(line)['source'] for line in out_path.open()}
    llm = LLM(model=str(args.model_path), dtype='bfloat16', max_model_len=CONTEXT, seed=42,
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    settings = [SamplingParams(temperature=0.3, top_p=0.95, max_tokens=MAX_NEW, seed=seed) for seed in (42, 43)]
    contract = dict(prompt='generate_qa._build_prompt + diroex.prompting.generate_qa.GAP_RULE_V3', truncation='truncation',
                    teacher=str(args.model_path), engine='vllm offline', enable_thinking=True, temperature=0.3,
                    top_p=0.95, max_tokens=MAX_NEW, seeds=[42, 43], context=CONTEXT)
    (args.output / f'contract_{args.shard:02d}.json').write_text(json.dumps(contract, indent=2))
    episodes, batch, tick = {}, [], time.monotonic()

    def flush(batch):
        pending, outputs = batch, {}
        for attempt, params in enumerate(settings):
            results = llm.chat([b['messages'] for b in pending], params, use_tqdm=False,
                               chat_template_kwargs=dict(enable_thinking=True))
            for b, r in zip(pending, results):
                outputs[b['source']] = (r.outputs[0], attempt)
            pending = [b for b in pending if outputs[b['source']][0].finish_reason == 'length']
            if not pending:
                break
        with out_path.open('a') as out:
            for b in batch:
                o, attempt = outputs[b['source']]
                trace = extract_emitted_thinking(o.text)
                answer = trace.pop('answer_region').strip()
                out.write(json.dumps({**b['record'], 'answer': answer, 'source': b['source'],
                                      'episode_json': b['episode_json'], 'truncation_phase': b['phase'],
                                      'thinking': trace, 'raw_output': o.text, 'finish_reason': o.finish_reason,
                                      'attempt': attempt, 'prompt_tokens': b['tokens'],
                                      'generated_tokens': len(o.token_ids), 'contract': 'v3'},
                                     ensure_ascii=False) + '\n')

    count = skipped = 0
    for extracted, source, r in records(args.shard, args.shards):
        if source in done:
            continue
        key = (extracted, r['episode_id'])  # one trial can exist in both families
        record = {k: r[k] for k in ('episode_id', 'category', 'user_type', 'detail_level', 'question')}
        if key not in paths:  # 8 replay records duplicated in qa_pairs/train_qa.jsonl; kept in qa_pairs_replay
            with out_path.open('a') as out:
                out.write(json.dumps({**record, 'source': source, 'skipped': 'other_family', 'contract': 'v3'}) + '\n')
            skipped += 1
            continue
        if key not in episodes:
            log, phase = truncate(json.loads((DATA / extracted / paths[key]).read_text()))
            episodes = {key: (json.dumps(log, ensure_ascii=False), phase)}
        episode_json, phase = episodes[key]
        shots = get_examples_for(fewshot, category=r['category'], user_type=r['user_type'], n=2)
        p = _build_prompt(episode_json=episode_json, question=r['question'], user_type=r['user_type'],
                          detail_level=r['detail_level'], fewshot_examples=shots)
        assert ANCHOR in p['system']
        messages = [dict(role='system', content=p['system'].replace(ANCHOR, ANCHOR + GAP_RULE_V3, 1)),
                    dict(role='user', content=p['user'])]
        tokens = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True))
        if tokens + MAX_NEW > CONTEXT:
            with out_path.open('a') as out:
                out.write(json.dumps({**record, 'source': source, 'skipped': 'context', 'prompt_tokens': tokens,
                                      'truncation_phase': phase, 'contract': 'v3'}) + '\n')
            skipped += 1
            continue
        batch.append(dict(source=source, record=record, messages=messages, episode_json=episode_json,
                          phase=phase, tokens=tokens))
        if len(batch) >= args.batch:
            flush(batch)
            count += len(batch)
            batch = []
            print(json.dumps(dict(done=count, skipped=skipped, seconds=round(time.monotonic() - tick))), flush=True)
    if batch:
        flush(batch)
        count += len(batch)
    print(json.dumps(dict(status='complete', done=count, skipped=skipped, seconds=round(time.monotonic() - tick))))


GAP_CLAIM = re.compile(r'steps?\s+\d+\s*(?:to|through|-|–)\s*\d+[^.]{0,80}?(?:not available|missing|omitted|unavailable)'
                       r'|(?:missing|omitted|unavailable)\s+steps', re.IGNORECASE)
NEGATION = re.compile(r'\b(?:no|not|without|any|none)\b', re.IGNORECASE)  # "no missing steps" is not a claim


def check(args):
    """CPU: automatic checks on generated shards (completeness, format, gap claims per phase)."""
    expected = sum(1 for _ in records(0, 1))
    rows, seen, dup = [], set(), 0
    for path in sorted(args.output.glob(f'shard_*_of_{args.shards:02d}.jsonl')):
        for line in path.open():
            r = json.loads(line)
            dup += r['source'] in seen
            seen.add(r['source'])
            rows.append(r)
    done = [r for r in rows if 'skipped' not in r]
    claims = Counter()
    samples = {}
    for r in done:
        if any(not NEGATION.search(r['answer'][max(0, m.start() - 30):m.start()])
               for m in GAP_CLAIM.finditer(r['answer'])):
            claims[r['truncation_phase']] += 1
            samples.setdefault(r['truncation_phase'], []).append(r['source'])
    report = dict(expected=expected, written=len(rows), unique=len(seen), duplicates=dup,
                  missing=expected - len(seen), skipped=Counter(r['skipped'] for r in rows if 'skipped' in r),
                  finish=Counter(r['finish_reason'] for r in done), attempt=Counter(r['attempt'] for r in done),
                  thinking=Counter(r['thinking']['status'] for r in done),
                  empty=sum(not r['answer'] for r in done),
                  answer_prefix=sum(r['answer'].lstrip().upper().startswith('ANSWER:') for r in done),
                  prompt_echo=sum('EPISODE DATA' in r['answer'] for r in done),
                  think_tag_in_answer=sum('<think>' in r['answer'].lower() or '</think>' in r['answer'].lower() for r in done),
                  phase=Counter(r['truncation_phase'] for r in done),
                  gap_claims_by_phase=claims, gap_claim_samples={k: v[:10] for k, v in samples.items()},
                  generated_tokens_max=max(r['generated_tokens'] for r in done))
    (args.output / 'check_report.json').write_text(json.dumps(report, indent=2, default=dict))
    print(json.dumps(report, indent=2, default=dict))


PREFIX = re.compile(r'^\s*(?:ANSWER:\s*)+', re.IGNORECASE)


def build(args):
    """CPU: v3 SFT dataset; same student prompt and split rules as dataset_native_v2, v3 targets."""
    import sys
    from datasets import Dataset, DatasetDict, load_from_disk
    from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot
    from diroex.prompting.format_dataset import _build_system_prompt, _build_user_prompt
    from diroex.prompting.format_dataset import SPLITS, balanced_indices, canonical, digest
    fewshot = load_fewshot()
    excluded = set(json.loads((args.targets / 'exclusions.json').read_text())['sources'])
    counts, seen, rows = Counter(), {}, []
    for path in sorted(args.targets.glob('shard_*_of_08.jsonl')):
        for line in path.open():
            r = json.loads(line)
            if 'skipped' in r:
                counts[f"skipped_{r['skipped']}"] += 1
                continue
            if r['source'] in excluded:
                counts['excluded_example_leak'] += 1
                continue
            native = r['source'].split(':')[0].split('/')[1].removesuffix('_qa.jsonl')
            key = digest([r['episode_id'], r['question'], r['category'], r['user_type'], r['detail_level']])
            if key in seen:  # same prompt twice in the source files: keep the first in global order
                counts['duplicate_prompt'] += 1
                continue
            answer = PREFIX.sub('', r['answer']).strip()
            counts['prefix_stripped'] += answer != r['answer'].strip()
            shots = get_examples_for(fewshot, category=r['category'], user_type=r['user_type'], n=2)
            messages = [dict(role='system', content=_build_system_prompt(r['category'], r['user_type'], shots)),
                        dict(role='user', content=_build_user_prompt(r['episode_json'], r['question'],
                                                                      r['user_type'], r['detail_level'])),
                        dict(role='assistant', content=answer)]
            seen[key] = r['source']
            rows.append(dict(messages=messages, episode_id=r['episode_id'], category=r['category'],
                             user_type=r['user_type'], detail_level=r['detail_level'],
                             canonical_trial_id=canonical(r['episode_id']), native_split=native,
                             source_record=r['source'], truncation_phase=r['truncation_phase'],
                             teacher_thinking='\n'.join(b['text'] for b in r['thinking']['blocks']),
                             teacher_raw_sha256=hashlib.sha256(r['raw_output'].encode()).hexdigest(),
                             conversation_sha256=digest(messages)))
    left = sum(PREFIX.match(m['messages'][2]['content']) is not None for m in rows)
    assert left == 0 and all(m['messages'][2]['content'] for m in rows)
    unique = Dataset.from_list(rows)
    selection = {s: [] for s in ('train', 'eval', 'test')}
    trials = {s: set() for s in selection}
    for i, r in enumerate(rows):
        split = SPLITS[r['native_split']]
        selection[split].append(i)
        trials[split].add(r['canonical_trial_id'])
    overlaps = {f'{a}/{b}': len(trials[a] & trials[b]) for a, b in
                [('train', 'eval'), ('train', 'test'), ('eval', 'test')]}
    assert not any(overlaps.values()), overlaps
    before = {s: len(v) for s, v in selection.items()}
    selection['train'] = balanced_indices(selection['train'], unique['category'], 42)
    ds = DatasetDict({s: unique.select(v) for s, v in selection.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    ds.save_to_disk(str(args.output / 'diroex_sft'))
    reloaded = load_from_disk(str(args.output / 'diroex_sft'))
    assert {s: len(d) for s, d in reloaded.items()} == {s: len(v) for s, v in selection.items()}
    report = dict(status='built_length_population_pending', contract='v3', seed=42,
                  teacher_targets=str(args.targets), filters=dict(counts), rows_before_oversampling=before,
                  rows={s: len(d) for s, d in ds.items()}, trials={s: len(v) for s, v in trials.items()},
                  trial_overlaps=overlaps,
                  category_counts={s: dict(Counter(d['category'])) for s, d in ds.items()},
                  phase_counts={s: dict(Counter(d['truncation_phase'])) for s, d in ds.items()},
                  student_prompt='diroex.prompting.format_dataset _build_system_prompt/_build_user_prompt, 2 few-shot',
                  assistant='answer only (prefix ANSWER: stripped); teacher_thinking kept as a separate column',
                  builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / 'dataset_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit')
    a.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('smoke')
    s.add_argument('--inputs', type=Path, required=True)
    s.add_argument('--model-path', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    g = sub.add_parser('generate')
    g.add_argument('--shard', type=int, required=True)
    g.add_argument('--shards', type=int, required=True)
    g.add_argument('--batch', type=int, default=512)
    g.add_argument('--model-path', type=Path, required=True)
    g.add_argument('--output', type=Path, required=True)
    c = sub.add_parser('check')
    c.add_argument('--shards', type=int, required=True)
    c.add_argument('--output', type=Path, required=True)
    b = sub.add_parser('build')
    b.add_argument('--targets', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dict(audit=audit, smoke=smoke, generate=generate, check=check, build=build)[args.command](args)


if __name__ == '__main__':
    main()
