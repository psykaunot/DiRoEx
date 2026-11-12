"""Frozen answers on the evaluation prompts.

native:   CPU, one random common-fit QA per held-out trial -> native_{split}.jsonl (eval split: smoke tests only).
student:  GPU, one trained adapter (or its base with --adapter none), same NF4 loading as training,
          enable_thinking=False as in training, greedy; resumable answers.jsonl.
teacher:  GPU, Qwen3-8B under its own v3 target contract (generate_qa prompt + GAP_RULE,
          thinking on, vLLM), the ceiling reference.
sizes:    CPU, exact parameter counts (x axis of the curves).
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

ROOT = WORK
DiRoEx = PROMPTING
OUTPUTS = DATA_ROOT
SETTINGS = dict(do_sample=False, repetition_penalty=1.05, max_new_tokens=1024, enable_thinking=False, max_context=32768)
TEACHER = dict(temperature=0.3, top_p=0.95, max_tokens=8192, seeds=[42, 43], enable_thinking=True, context=40960)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompts(path):
    return [json.loads(line) for line in Path(path).open()]


def native(args):
    from datasets import load_from_disk
    from log_injection import DATASET, LENGTHS
    test = load_from_disk(str(DATASET))[args.split]
    exposed = set(json.loads((ROOT/'campaign_exposure_20261006.json').read_text())['canonical_trials'])
    fits = None
    for i in range(10):
        rows = {r['row']: r['fits'] for r in map(json.loads, (OUTPUTS/LENGTHS.format(i)/'lengths.jsonl').open()) if r['split'] == args.split}
        fits = rows if fits is None else {k: v and rows[k] for k, v in fits.items()}
    trials = {}
    for i in range(len(test)):
        trial = test[i]['canonical_trial_id']
        if fits[i] and trial not in exposed:
            trials.setdefault(trial, []).append(i)
    rng = random.Random(20261019)
    chosen = sorted(trials)[:args.limit] if args.limit else sorted(trials)
    with (ROOT/f'native_{args.split}.jsonl').open('x') as out:
        for trial in chosen:
            r = test[rng.choice(trials[trial])]
            user = r['messages'][1]['content']
            out.write(json.dumps(dict(id=f"native:{r['source_record']}", trial=trial, kind='native', category=r['category'],
                user_type=r['user_type'], detail_level=r['detail_level'], truncation_phase=r['truncation_phase'],
                question=user[user.index('\n\nQUESTION: ')+12:user.index('\nUSER_TYPE: ')], messages=r['messages'][:2],
                teacher_answer=r['messages'][2]['content']), ensure_ascii=False)+'\n')
    print('native', args.split, len(chosen))


def student(args):
    import torch
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    assert transformers.__version__ == '4.57.6' and peft.__version__ == '0.18.1' and torch.cuda.is_available()
    entry = json.loads((ROOT/'tokenizer_manifest.json').read_text())['models'][args.model_index]
    falcon = 'Falcon-H1' in entry['model_id']
    items = [p for path in args.prompts for p in prompts(path)]
    assert len({p['id'] for p in items}) == len(items)
    args.output.mkdir(parents=True, exist_ok=True)
    done = set()
    answers = args.output/'answers.jsonl'
    if answers.exists():
        done = {json.loads(line)['id'] for line in answers.open()}
    report = dict(model_id=entry['model_id'], revision=entry['revision'], adapter=str(args.adapter), settings=SETTINGS,
                  prompts={str(p): sha(p) for p in args.prompts}, code_sha256=sha(__file__),
                  versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__))
    if args.adapter != 'none':
        config = json.loads((args.adapter/'adapter_config.json').read_text())
        assert config['r'] == 32 and config['lora_alpha'] == 32
        assert Path(config['base_model_name_or_path']).name == entry['revision'], 'Adapter base revision differs from pinned model'
        report.update(adapter_sha256=sha(args.adapter/'adapter_model.safetensors'), target_modules=sorted(config['target_modules']))
    tok = AutoTokenizer.from_pretrained(entry['snapshot_path'], local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    # Same loading as student_training.py loadbase: NF4 double quant, bf16 compute, Falcon out_proj kept bf16.
    base = AutoModelForCausalLM.from_pretrained(entry['snapshot_path'], local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['lm_head', 'out_proj'] if falcon else None))
    if falcon:
        from transformers.models.falcon_h1 import modeling_falcon_h1
        assert modeling_falcon_h1.is_fast_path_available, 'Mamba kernels missing: set PYTHONPATH to mamba_kernels_v3'
        def rejected(*a, **kw):
            raise RuntimeError('Naive Mamba path forbidden')
        for module in base.modules():
            if hasattr(module, 'cuda_kernels_forward') and hasattr(module, 'torch_forward'):
                module.torch_forward = rejected
    model = (base if args.adapter == 'none' else PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False, local_files_only=True)).eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    (args.output/'report.json').write_text(json.dumps(dict(report, status='running', done_before=len(done)), indent=2))
    todo = []
    for p in items:
        if p['id'] in done:
            continue
        ids = tok.apply_chat_template(p['messages'], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert len(ids)+SETTINGS['max_new_tokens'] <= SETTINGS['max_context'], (p['id'], len(ids))
        todo.append((p, ids))
    if args.limit:
        todo = todo[:args.limit]
    torch.manual_seed(42)
    start, count = time.monotonic(), 0
    with answers.open('a') as out:
        for p, ids in todo:
            tick = time.monotonic()
            batch = torch.tensor([ids], device='cuda')
            with torch.inference_mode():
                gen = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch), do_sample=False,
                                     repetition_penalty=SETTINGS['repetition_penalty'], max_new_tokens=SETTINGS['max_new_tokens'],
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            new = gen[0, len(ids):].tolist()
            raw = tok.decode(new, skip_special_tokens=False)
            answer = tok.decode(new, skip_special_tokens=True).strip()
            out.write(json.dumps(dict(id=p['id'], model_id=entry['model_id'], adapter=str(args.adapter), answer=answer, raw_output=raw,
                prompt_tokens=len(ids), generated_tokens=len(new), ended_with_eos=bool(new and new[-1] in eos),
                hit_token_budget=len(new) >= SETTINGS['max_new_tokens'], seconds=time.monotonic()-tick), ensure_ascii=False)+'\n')
            out.flush()
            count += 1
            if count % 50 == 0:
                print(json.dumps(dict(done=count, of=len(todo), seconds=round(time.monotonic()-start))), flush=True)
    total = sum(1 for _ in answers.open())
    report.update(status='complete' if total == len(items) else 'partial', answers=total, expected=len(items),
                  seconds=time.monotonic()-start, peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
    (args.output/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def teacher(args):
    """Teacher prompt rebuilt from the student-visible episode and question, exactly as teacher_regeneration.generate."""
    sys.path.insert(0, str(DiRoEx))
    sys.path.insert(0, str(DiRoEx/'tmp/teacher_regeneration_20261014'))
    from diroex.prompting.generate_qa import _build_prompt
    from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot
    from diroex.prompting.generate_qa import ANCHOR, GAP_RULE_V3
    from diroex.prompting.generate_qa import extract_emitted_thinking
    from vllm import LLM, SamplingParams
    TEACHER['enable_thinking'] = args.teacher_model_id == 'Qwen/Qwen3-8B'
    fewshot = load_fewshot()
    items = [p for path in args.prompts for p in prompts(path)]
    items = items[:args.limit] if args.limit else items
    args.output.mkdir(parents=True, exist_ok=False)
    batch = []
    for p in items:
        user = p['messages'][1]['content']
        episode = user[len('EPISODE DATA:\n'):user.index('\n\nQUESTION: ')]
        shots = get_examples_for(fewshot, category=p['category'], user_type=p['user_type'], n=2)
        built = _build_prompt(episode_json=episode, question=p['question'], user_type=p['user_type'],
                              detail_level=p['detail_level'], fewshot_examples=shots)
        assert ANCHOR in built['system']
        batch.append([dict(role='system', content=built['system'].replace(ANCHOR, ANCHOR+GAP_RULE_V3, 1)),
                      dict(role='user', content=built['user'])])
    llm = LLM(model=str(args.model_path), dtype='bfloat16', max_model_len=TEACHER['context'], seed=42,
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    outputs, pending = {}, list(range(len(batch)))
    for attempt, seed in enumerate(TEACHER['seeds']):
        params = SamplingParams(temperature=TEACHER['temperature'], top_p=TEACHER['top_p'], max_tokens=TEACHER['max_tokens'], seed=seed)
        results = llm.chat([batch[i] for i in pending], params, use_tqdm=False, chat_template_kwargs=dict(enable_thinking=TEACHER['enable_thinking']))
        for i, r in zip(pending, results):
            outputs[i] = (r.outputs[0], attempt, len(r.prompt_token_ids))
        pending = [i for i in pending if outputs[i][0].finish_reason == 'length']
        if not pending:
            break
    with (args.output/'answers.jsonl').open('x') as out:
        for i, p in enumerate(items):
            o, attempt, n = outputs[i]
            trace = extract_emitted_thinking(o.text)
            out.write(json.dumps(dict(id=p['id'], model_id=args.teacher_model_id, answer=trace.pop('answer_region').strip(), thinking=trace,
                raw_output=o.text, finish_reason=o.finish_reason, attempt=attempt, prompt_tokens=n,
                generated_tokens=len(o.token_ids)), ensure_ascii=False)+'\n')
    (args.output/'report.json').write_text(json.dumps(dict(status='complete', answers=len(items), settings=TEACHER,
        prompts={str(p): sha(p) for p in args.prompts}, code_sha256=sha(__file__)), indent=2))


def sizes(args):
    """CPU: exact parameter counts from each pinned config (meta device, no weights loaded)."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    table = []
    for m in json.loads((ROOT/'tokenizer_manifest.json').read_text())['models']:
        config = AutoConfig.from_pretrained(m['snapshot_path'], local_files_only=True)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config)
        model.tie_weights()  # init_empty_weights skips tying; tied models must not count the head twice
        total = sum(p.numel() for p in model.parameters())
        embedding = model.get_input_embeddings().weight.numel()
        tied = model.get_output_embeddings() is not None and model.get_output_embeddings().weight is model.get_input_embeddings().weight
        head = 0 if tied else model.get_output_embeddings().weight.numel()
        table.append(dict(model_id=m['model_id'], parameters=total, non_embedding=total-embedding-head, tied_embeddings=tied,
                          layers=config.num_hidden_layers, hidden=config.hidden_size))
        print(json.dumps(table[-1]), flush=True)
    (ROOT/'model_sizes.json').write_text(json.dumps(table, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['native', 'student', 'teacher', 'sizes'])
    p.add_argument('--prompts', type=Path, nargs='*', default=[])
    p.add_argument('--model-index', type=int)
    p.add_argument('--adapter', type=lambda s: s if s == 'none' else Path(s))
    p.add_argument('--model-path', type=Path)
    p.add_argument('--teacher-model-id', choices=['Qwen/Qwen3-8B', 'meta-llama/Llama-3.1-8B-Instruct'], default='Qwen/Qwen3-8B')
    p.add_argument('--output', type=Path)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--split', default='test')
    args = p.parse_args()
    dict(native=native, student=student, teacher=teacher, sizes=sizes)[args.command](args)


if __name__ == '__main__':
    main()
