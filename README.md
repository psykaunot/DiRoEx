# DiRoEx: Distilled Robot Explanations Under Controlled Log Changes

Data and trained adapters: [Data and adapters on Zenodo](https://doi.org/10.5281/zenodo.24166232) (3.60 GB).

DiRoEx studies how model size and distillation affect explanations grounded in robot
execution logs. It compares nine student models trained with two teachers using
controlled log changes, tests with parts of the log removed, and comparisons
before and after training on teacher-generated answers.

## Installation

For CPU analysis, Python 3.10+ is sufficient. Run from the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

For GPU training or generation, create the environment with **Python 3.12** and
install the recorded CUDA 12.8 dependency stack:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r gpu-requirements.txt
python -m pip install einops
```

[gpu-requirements.txt](gpu-requirements.txt) contains the explicit pins from the
experiment installation recipe. [gpu-constraints.txt](gpu-constraints.txt)
records the core versions corroborated by training reports. Neither is a complete
transitive dependency lock; the original recipe did not pin `einops`.

Falcon-H1 additionally requires `mamba-ssm==2.3.2.post1` and
`causal-conv1d==1.6.2.post1`, built for CPython 3.12, CUDA 12, Torch 2.10 and
CXX11 ABI TRUE. Install compatible upstream wheels or compile for this stack.
Hardware and CUDA libraries must support the selected build; package installation
alone does not establish numerical equivalence across GPU types.

For the optional BERTScore calculation, also install `bert-score`:

```bash
pip install bert-score
```

## Reproduce the analyses

After installation, these commands need no GPU or network connection:

```bash
python -m diroex.analysis replay --root . --output outputs/replay
python -m diroex.analysis tables --root . --output outputs/tables
python -m diroex.annotations --root . --output outputs/annotations.json
```

The replay rescores archived answers and verifies 900 numerical table cells,
including 2,000-draw episode-bootstrap intervals. The tables command reconstructs
380 failure-ablation rows. Annotation analysis computes agreement between the two human annotators. Commands verify input checksums and write to the ignored `outputs/`.
Install the package first; `diroex` is its Python name and maps directly to `src/`.

## Inspect the generation inputs

```bash
python -m diroex.data unpack --root . --output outputs/generation_assets
```

This extracts checksum-verified JSON/JSONL files: full main-test, ablation and
stale-summary prompts, the two training plans and nine Llama-arm training reports.
The compact scoring archive cannot replace these full generation messages.

## Models

The study uses two teachers and nine student model architectures. Each student
is adapted separately with each teacher, giving 18 trained students. The links
below point to the exact upstream revisions used, before DiRoEx adaptation.

| Role | Hugging Face model | Revision |
|---|---|---|
| Teacher (Qwen arm) | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | `b968826d` |
| Teacher (Llama arm) | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) | `0e9e39f2` |
| Student (both arms) | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | `c1899de2` |
| Student (both arms) | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | `70d244cc` |
| Student (both arms) | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | `1cfa9a72` |
| Student (both arms) | [tiiuae/Falcon-H1-0.5B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/tree/8f2587ca06bff78d8fa1adfccbe8c24d5f86b368) | `8f2587ca` |
| Student (both arms) | [tiiuae/Falcon-H1-1.5B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct/tree/80ebc50d7799a440b96c93bb6686a3924a09b0cb) | `80ebc50d` |
| Student (both arms) | [tiiuae/Falcon-H1-1.5B-Deep-Instruct](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct/tree/b6648636ddc906688974282de6e7a243395f5423) | `b6648636` |
| Student (both arms) | [tiiuae/Falcon-H1-3B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct/tree/01087ec4c132d7f186908716b3530ea187f062a1) | `01087ec4` |
| Student (both arms) | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6) | `92131767` |
| Student (both arms) | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95) | `0cb88a4f` |

Each link contains the full commit identifier. The model download and verification
command reads these revisions directly from this table. These
upstream checkpoints are distinct from the DiRoEx-trained adapters described in
[External artifacts](#external-datasets-and-adapters).

## Metrics

- **Pair accuracy:** both original and changed answers must express the expected
  opening failure verdict. A correct opening does not certify the rest of the answer.
- **Detection:** the fraction of failure-bearing logs whose answers report a failure.
  For failure insertion the positive is the changed log; for failure removal it is
  the original log. False alarms use the opposite, failure-free member.
- **Location:** cited step/object in the full log; the summary may already supply
  both. It does not prove that the model consulted individual step records.
- **Omissions:** archived historical scores are not qualified and are excluded from
  the portable tables.

`steps_only` also removes summary-level information, subgoals and recovery totals;
its label must not be interpreted as deleting only one text summary field.
`summary_only` removes step records. `irrelevant` is the historical key for replacing
one unaffected successful step's rationale with another from the same episode.

The table reconstruction uses exact integer counts recovered from denominators
and rates, checking that their products are integral. It does not compute new
confidence intervals from aggregate rates or infer whole-answer correctness.

## Training and generation

The ported pipeline uses the same training and generation logic. It replaces
machine-specific directory bindings with explicit arguments. The reading rule is in `src/scoring.py`; model revisions and the
exposure registry are in `manifests/`. The training and generation code lives in `src/experiments/`.
`truncation.py` shortens logs; `evaluation.py` computes the experimental statistics.
Tokenization and loss functions are included in `student_training.py`.
The student prompt builders and few-shot library are bundled and reproduce all
746 frozen main-test message pairs exactly.

Supply the external Arrow dataset and pinned model snapshots first. The cache
layout is the usual `models--ORG--MODEL/snapshots/COMMIT` under the supplied hub
cache directory. The prepare command checks all required snapshot directories;
it does not download weights or silently substitute model revisions.

```bash
python -m diroex.run prepare --root . --work outputs/qwen_run \
  --model-cache /PATH/TO/huggingface/hub \
  --dataset /PATH/TO/diroex_sft \
  --plan outputs/generation_assets/tmp/train_v3_20261017/plan.json

python -m diroex.run launch --work outputs/qwen_run \
  --data-root /PATH/TO/diroex_training \
  student_training train --model-index 0 --rank 32 --max-steps 10000 \
  --eval-steps 2000 --output outputs/qwen06_training

python -m diroex.run launch --work outputs/qwen_run \
  --data-root /PATH/TO/diroex_training \
  student_answers student --model-index 0 --adapter outputs/qwen06_training/final \
  --prompts outputs/generation_assets/tmp/eval_v3_20261019/injections.jsonl \
  --output outputs/qwen06_answers
```

For the second arm, use its Arrow dataset and the plan under
`tmp/train_llama_20261027/`. For Falcon-H1 training add `--mamba` and install the
compatible kernels. Do not mix an arm's plan with the other arm's targets: training
checks each selected row's trial ID, source key and complete message hash.

Available script entry points: `student_training`, `student_answers`,
`log_injection`, `field_ablation`, `teacher_regeneration`, `llama_targets`,
`evaluation`, `human_check`, `bertscore_native`.
Append `--help` for each script's arguments. `--work` supplies manifests and output
prompt files; `--data-root` supplies the original extracted/QA/length-audit tree.
Building new edits from scratch requires this tree, beyond the bundled prompts.
For Qwen teacher generation use `teacher_regeneration generate`; for Llama target
resampling/building use `llama_targets` with its frozen plan.

The `student_answers teacher` entry point accepts `--teacher-model-id` and
`--model-path`. Qwen uses thinking; Llama does not. The port writes the actual
teacher identity, correcting the historical label-only bug without changing old
answer files. The primary published experiments are not rerun by these CPU checks.

Training plans contain relative dataset and teacher-target paths, not personal
cluster locations. The prepare command replaces the dataset path with the explicit
`--dataset` argument. Selected rows, seeds and message hashes are unchanged.

## External datasets and adapters

CPU result reproduction uses the bundled data and requires no cluster access.
Training and GPU generation additionally require model weights, training data and,
for reproducing adapted outputs, the trained adapters.

The manifests in `manifests/external/` list 24 archives (3,601,391,836 compressed
bytes): two training datasets, teacher targets, extracted logs and questions,
length audits, and the 18 final student adapters with reports. They provide SHA-256
checksums for each archive and each member. Tokenization caches and base model
weights are excluded.

Extract the ZIP to obtain the `qwen/` and `llama/` archive folders, then restore
the required data with the commands below. The manifests list and verify the
archive contents; they are not download links.

```bash
python -m diroex.data restore --manifest manifests/external/qwen_manifest.json \
  --archives /PATH/TO/EXTRACTED_ZIP/qwen --output /PATH/TO/RESTORED_DATA
python -m diroex.data restore --manifest manifests/external/llama_manifest.json \
  --archives /PATH/TO/EXTRACTED_ZIP/llama --output /PATH/TO/RESTORED_DATA
python -m diroex.models --help
```

Restore checks archive/member hashes and refuses changed existing files. It normalizes
legacy dataset-directory names to the DiRoEx names used by the scripts. Archive
inventories retain the original member names so existing archives stay verifiable. The model
helper uses pinned upstream revisions; downloads require `--download` and any model
access authorization. It never substitutes a moving `main` revision.

The model helper reads the Models table in README.md (or a file supplied with
`--readme`). Archive construction specifications are maintained separately from
this reproduction repository.

## Repository contents

- `src/analysis.py`: score replay, bootstrap intervals and result tables.
- `src/scoring.py`: response reading rules.
- `src/data.py`: archive extraction and integrity checks.
- `src/annotations.py`: annotation agreement and Cohen’s kappa.
- `src/run.py`: runtime paths, preparation and experiment launcher.
- `src/models.py`: pinned model download and verification.
- `src/experiments/`: training, generation and experimental evaluation.
- `src/prompting/`: prompt construction, examples and input preparation.
- `data/`: compressed inputs and deidentified annotations.
- `results/`: reference values and aggregate analyses.
- `manifests/`: code/input checksums and external archive inventories.
- `gpu-requirements.txt`, `gpu-constraints.txt`: GPU dependency versions.

## License and upstream terms

### Original DiRoEx code

Original DiRoEx software and its documentation are covered by the repository’s MIT license.
This does not relicense model weights, model-derived adapters, upstream datasets,
or third-party code.

**Built with Llama.**

DiRoEx Falcon-H1 adapters are built using artificial intelligence technology from
the Technology Innovation Institute.

### Upstream components

Sources checked on 11 November 2026:

| Component | Upstream terms | Source |
|---|---|---|
| ALFRED repository | MIT; retain its copyright/license notices when distributing covered material | https://raw.githubusercontent.com/askforalfred/alfred/master/LICENSE |
| AI2-THOR software | Apache-2.0; separate from the DiRoEx code license | https://raw.githubusercontent.com/allenai/ai2thor/main/LICENSE |
| Qwen3-0.6B card | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-0.6B |
| Falcon-H1-0.5B-Instruct card | Falcon-LLM License, **not assumed Apache-2.0** | https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct |
| Llama 3.1 | Llama 3.1 Community License | https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE |
| Llama 3.2 | Llama 3.2 Community License | https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE |

Fetch weights from their own pinned upstream repositories so that users encounter
their actual access requirements and license files. The model download helper does
not accept a license or bypass gated access on the user's behalf. Inspect the
license at the exact pinned revision before redistribution; a current model card
is not a substitute for that check.

Llama's terms apply to distributed derivatives and models trained using its outputs.
This concerns all nine Llama-teacher students and the two Llama-3.2 students trained
with the Qwen teacher. Their public release names begin with `Llama-DiRoEx-`;
`NOTICE.txt`, supplied with the Zenodo license files, maps these names to the
archive filenames. These adapters are not covered by the DiRoEx code's MIT license.
Experimental identifiers remain the ones used in the paper.

Original prompt-construction code in `src/prompting/`, carried over from the
same author's earlier project, is also covered by the repository's MIT license.
Third-party materials retain their own terms. The code license does not extend
to the simulation datasets or human annotations.

### External artifact distribution

The Zenodo deposit linked at the top of this README contains the training data
and all 18 student adapters. Access to these files does not replace the applicable
redistribution and reuse terms. Data licenses and model licenses have separate
scopes; no single license applies automatically to the entire ZIP.
