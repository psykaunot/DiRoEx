"""Plan and train students with response-only supervision and selected-position loss.

plan builds the common-fit row order from token-length audits; train loads a
pinned base model, applies LoRA and saves validation results and checkpoints.
"""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

ROOT = WORK
OUTPUTS = DATA_ROOT
DATASET = OUTPUTS/'dataset_v3_1844876/diroex_sft'
LENGTHS = 'campaign_lengths_1844894_{}'
TRANSFORMER_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
MAMBA_MODULES = ['in_proj']  # PEFT 0.18.1 rejects out_proj and conv1d on Mamba models


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan():
    manifest = json.loads((ROOT/'tokenizer_manifest.json').read_text())
    exposed = set(json.loads((ROOT/'campaign_exposure_20261006.json').read_text())['canonical_trials'])
    tables = []
    for i in range(len(manifest['models'])):
        rows = {}
        with (OUTPUTS/LENGTHS.format(i)/'lengths.jsonl').open() as stream:
            for line in stream:
                r = json.loads(line)
                rows[r['split'], r['row']] = r
        if tables:
            assert rows.keys() == tables[0].keys()
            assert all(r['messages_sha256'] == tables[0][k]['messages_sha256'] for k, r in rows.items())
        tables.append(rows)
    ref = lambda r: dict(row=r['row'], trial=r['trial'], key=r['key'], messages_sha256=r['messages_sha256'])
    common = {k: r for k, r in tables[0].items() if all(t[k]['fits'] for t in tables)}
    train = sorted((r for k, r in common.items() if k[0] == 'train'), key=lambda r: r['row'])
    order = list(range(len(train)))
    random.Random(42).shuffle(order)
    longest = sorted(train, key=lambda r: -max(t['train', r['row']]['total'] for t in tables))[:2]
    valid = [r for k, r in sorted(common.items()) if k[0] == 'eval' and r['trial'] not in exposed]
    result = dict(dataset=str(DATASET), seed=42, train_rows=[ref(train[i]) for i in order],
                  longest_train_rows=[ref(r) for r in longest], eval_rows=[ref(r) for r in valid],
                  sources={LENGTHS.format(i): sha(OUTPUTS/LENGTHS.format(i)/'lengths.jsonl') for i in range(len(tables))},
                  selection='train: random.Random(42) permutation of all common-fit train rows (10 tokenizers), '
                            'multiplicities retained; eval: common-fit rows outside the exposure register.')
    (ROOT/'plan.json').write_text(json.dumps(result))
    print('PLAN', len(result['train_rows']), len(result['eval_rows']))


def train(args):
    import os
    assert int(os.environ.get('WORLD_SIZE', '1')) == 1
    entry = json.loads((ROOT/'tokenizer_manifest.json').read_text())['models'][args.model_index]
    plan = json.loads((ROOT/'plan.json').read_text())
    import torch
    import transformers, trl, peft
    from datasets import load_from_disk, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback, TrainerCallback
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    assert transformers.__version__ == '4.57.6' and trl.__version__ == '0.24.0' and peft.__version__ == '0.18.1'
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    rows = plan['train_rows'][:args.max_steps]
    if args.stress: rows = plan['longest_train_rows']+rows[:args.max_steps-len(plan['longest_train_rows'])]
    evals = plan['eval_rows'][:args.eval_limit] if args.eval_limit else plan['eval_rows']
    modules = TRANSFORMER_MODULES+(MAMBA_MODULES if args.mamba else [])
    if args.mamba:
        # The naive PyTorch Mamba path needs >44 GiB on 31k-token rows (job 1872000).
        from transformers.models.falcon_h1 import modeling_falcon_h1
        assert modeling_falcon_h1.is_fast_path_available, 'Mamba kernels missing: set PYTHONPATH to mamba_kernels_v3'
        fused = modeling_falcon_h1.mamba_split_conv1d_scan_combined
        def aligned(zxbcdt, conv_weight, *rest, **kw):
            # The fused backward needs one dtype for x (from zxbcdt) and dout (from outproj_weight).
            if 'mamba_kernel_inputs' not in report:
                report['mamba_kernel_inputs'] = dict(zxbcdt=str(zxbcdt.dtype), conv_weight=str(conv_weight.dtype),
                    outproj_weight=str(kw['outproj_weight'].dtype), autocast=torch.is_autocast_enabled())
            if zxbcdt.dtype != conv_weight.dtype:
                report['mamba_zxbcdt_casts'] = report.get('mamba_zxbcdt_casts', 0)+1
                zxbcdt = zxbcdt.to(conv_weight.dtype)
            return fused(zxbcdt, conv_weight, *rest, **kw)
        modeling_falcon_h1.mamba_split_conv1d_scan_combined = aligned
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', model_id=entry['model_id'], revision=entry['revision'], rank=args.rank,
                  max_steps=args.max_steps, eval_steps=args.eval_steps, train_rows=len(rows), eval_rows=len(evals),
                  stress=args.stress, target_modules=modules, quantization_skipped=['lm_head', 'out_proj'] if args.mamba else 'default', plan_sha256=sha(ROOT/'plan.json'),
                  code_sha256={p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))},
                  versions=dict(torch=torch.__version__, transformers=transformers.__version__, trl=trl.__version__, peft=peft.__version__),
                  evaluations=[])
    def save(): (args.output/'report.json').write_text(json.dumps(report, indent=2))
    save()
    snapshot = entry['snapshot_path']
    dataset = load_from_disk(plan['dataset'])
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    tok.pad_token = tok.pad_token or tok.eos_token
    def prepare(split, refs):
        for ref in refs:
            row = dataset[split][ref['row']]
            assert row['canonical_trial_id'] == ref['trial'] and row['source_record'] == ref['key']
            assert hashlib.sha256(json.dumps(row['messages'], sort_keys=True, ensure_ascii=False).encode()).hexdigest() == ref['messages_sha256']
            yield encode_response(tok, row['messages'], max_length=32768)
    train_set = Dataset.from_generator(lambda: prepare('train', rows), cache_dir=str(args.output/'tokenized_train'))
    valid = Dataset.from_generator(lambda: prepare('eval', evals), cache_dir=str(args.output/'tokenized_eval'))
    assert len(train_set) == len(rows) and len(valid) == len(evals)
    report.update(train_max_tokens=max(map(len, train_set['input_ids'])), eval_max_tokens=max(map(len, valid['input_ids'])))
    # The fused Mamba kernel reads out_proj.weight directly (modeling_falcon_h1.py:686), so it stays bf16.
    skipped = ['lm_head', 'out_proj'] if args.mamba else None
    def loadbase():
        base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skipped))
        base.config.use_cache = False
        return base
    if args.mamba:
        # prepare_model_for_kbit_training upcasts the residual stream to fp32 and the fused Mamba
        # backward then fails on mixed dtypes (jobs 1893548-1893773, probe 1893848); keep native bf16.
        base = loadbase()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        base.enable_input_require_grads()
    else:
        base = prepare_model_for_kbit_training(loadbase(), use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    report.update(kbit_preparation='native bf16, no fp32 upcast' if args.mamba else 'prepare_model_for_kbit_training')
    model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM', target_modules=modules))
    wrapped = sorted({n.split('.')[-1] for n, m in model.named_modules() if hasattr(m, 'lora_A')})
    report.update(lora_wrapped_module_types=wrapped, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert set(wrapped) == set(modules), wrapped
    save()
    class Trainer(SelectedResponseLossMixin, SFTTrainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)
        def evaluate(self, *a, **kw):
            assert self.optimizer is not None and len(self.optimizer.state) > 0, 'No resident optimizer state'
            report.setdefault('peaks_before_eval_gib', []).append(torch.cuda.max_memory_allocated()/1024**3)
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.monotonic()
            result = super().evaluate(*a, **kw)
            torch.cuda.synchronize()
            report['evaluations'].append(dict(step=self.state.global_step, seconds=time.monotonic()-start,
                loss=result['eval_loss'], optimizer_state_entries=len(self.optimizer.state),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3, peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3))
            save(); return result
    config = SFTConfig(output_dir=str(args.output/'checkpoints'), max_steps=args.max_steps, num_train_epochs=1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=2e-4, lr_scheduler_type='cosine', warmup_ratio=0.03, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        max_length=32768, packing=False, completion_only_loss=True, dataset_kwargs={'skip_prepare_dataset': True},
        eval_strategy='steps', eval_steps=args.eval_steps, save_strategy='steps', save_steps=args.eval_steps, save_total_limit=3,
        prediction_loss_only=True, eval_accumulation_steps=1, load_best_model_at_end=True,
        metric_for_best_model='eval_loss', greater_is_better=False, logging_steps=1,
        report_to=[], disable_tqdm=True, remove_unused_columns=False, dataloader_pin_memory=False,
        optim='paged_adamw_8bit', average_tokens_across_devices=False, seed=42, data_seed=42)
    collator = DataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id, completion_only_loss=True)
    class StepTimer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize(); self.started = time.monotonic()
        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize(); report.setdefault('train_step_seconds', []).append(time.monotonic()-self.started)
            if state.global_step % 100 == 0: save()
    trainer = Trainer(model=model, args=config, train_dataset=train_set, eval_dataset=valid, processing_class=tok,
                      data_collator=collator, callbacks=[EarlyStoppingCallback(early_stopping_patience=3), StepTimer()])
    trainer.model_accepts_loss_kwargs = False
    try:
        torch.cuda.reset_peak_memory_stats(); start = time.monotonic(); trainer.train()
        step = trainer.state.global_step
        assert len(report['evaluations']) == step//args.eval_steps and all(math.isfinite(e['loss']) for e in report['evaluations'])
        best = Path(trainer.state.best_model_checkpoint)
        saved = load_file(str(best/'adapter_model.safetensors'))
        current = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(trainer.model).items()}
        assert saved.keys() == current.keys() and all(torch.equal(saved[k], current[k]) for k in saved)
        final = args.output/'final'; trainer.save_model(str(final)); tok.save_pretrained(str(final))
        final_weights = load_file(str(final/'adapter_model.safetensors'))
        assert final_weights.keys() == saved.keys() and all(torch.equal(v, final_weights[k]) for k, v in saved.items())
        trainer.model.eval()
        probe = collator([train_set[0]]); probe = {k: v.to('cuda') for k, v in probe.items()}
        with torch.inference_mode(): probe_loss = float(selected_response_loss(trainer.model, probe)[0])
        report.update(training_seconds=time.monotonic()-start, final_step=step, early_stopped=step < args.max_steps,
                      best_checkpoint=str(best), best_eval_loss=trainer.state.best_metric,
                      best_is_last=best.name == f'checkpoint-{step}', best_weights_restored=True, train_log_history=trainer.state.log_history)
        del trainer, model, base; gc.collect(); torch.cuda.empty_cache()
        reloaded = PeftModel.from_pretrained(loadbase(), str(final), is_trainable=False, local_files_only=True).eval()
        with torch.inference_mode(): reload_loss = float(selected_response_loss(reloaded, probe)[0])
        assert math.isfinite(reload_loss) and abs(probe_loss-reload_loss) <= 0.02, (probe_loss, reload_loss)
        report.update(status='complete', fresh_reload_verified=True, probe_loss=probe_loss, reload_loss=reload_loss,
                      reload_loss_absolute_tolerance=0.02)
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:2000]); raise
    finally: save()


def encode_response(tokenizer, messages, max_length=None, output_reserve=2048):
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Expected final assistant target")
    if not messages[-1]["content"].strip():
        raise ValueError("Empty assistant target")
    kwargs = {"tokenize": True, "enable_thinking": False}
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Training/inference token prefix mismatch")
    fits = max_length is None or (len(full) <= max_length and len(prompt) + output_reserve <= max_length)
    if not fits:
        raise ValueError("Context overflow: refusing target truncation")
    mask = [0] * len(prompt) + [1] * (len(full) - len(prompt))
    return {"input_ids": full, "attention_mask": [1] * len(full), "completion_mask": mask}


def fits_common_context(total, prompt, cap=32768, reserve=2048):
    return total <= cap and prompt + reserve <= cap


def selected_response_loss(model, inputs):
    import torch
    import torch.nn.functional as F
    labels = inputs["labels"]
    targets = labels[:, 1:]
    # Position t predicts label t+1. Union supports varying masks within a batch.
    positions = torch.nonzero((targets != -100).any(dim=0), as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("No supervised causal targets")
    forwarded = {k: v for k, v in inputs.items() if k != "labels"}
    forwarded.update(use_cache=False, logits_to_keep=positions)
    outputs = model(**forwarded)
    chosen_targets = targets.index_select(1, positions)
    logits = outputs.logits
    if logits.shape[:2] != chosen_targets.shape:
        raise ValueError("Model did not honor selected logits positions")
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), chosen_targets.reshape(-1), ignore_index=-100)
    return loss, outputs


class SelectedResponseLossMixin:
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # model_accepts_loss_kwargs=False delegates accumulation scaling to Trainer.
        # This smoke uses accumulation=1 and one process; no cross-device claim.
        loss, outputs = selected_response_loss(model, inputs)
        return (loss, outputs) if return_outputs else loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['plan', 'train'])
    p.add_argument('--output', type=Path)
    p.add_argument('--model-index', type=int)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--eval-steps', type=int, default=2000)
    p.add_argument('--eval-limit', type=int, default=0)
    p.add_argument('--mamba', action='store_true')
    p.add_argument('--stress', action='store_true')
    args = p.parse_args()
    plan() if args.command == 'plan' else train(args)


if __name__ == '__main__':
    main()
