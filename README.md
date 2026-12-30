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
```

The replay rescores archived answers and verifies 900 numerical table cells,
including 2,000-draw episode-bootstrap intervals. The tables command reconstructs
380 failure-ablation rows. Commands verify input checksums and write to the ignored `outputs/`.
Install the package first; `diroex` is its Python name and maps directly to `src/`.

## RQ1 failure detection from step records

Run the following offline command after the standard CPU installation.

```bash
python -m diroex.analysis rq1 --root . --output outputs/rq1
```

The command uses the original first-sentence rule, with the same teacher
prefix handling as the historical replay. It checks both bundled archives
and compares the 8,920 answer hashes and verdicts with a digest of the
archived steps-only inventory. Each of the 18 students and two teachers
answers both versions of all 223 logs. Teachers use their own settings.

- `table8.csv` counts detections on 149 edited logs by step format and
  failure category. The 32 full steps contain 29 fields. The other 117
  use the eight-field shortened schema. Format and position covary.
- `s10.csv` counts detections on 74 original logs with recorded failures.
  A full native step can lack the error message field. In `s10_groups.csv`,
  the 66 logs with only shortened failures and the eight with at least
  one full failure are pooled separately across nine students per teacher.
- `rq1_pairs.csv` lists both verdicts per pair. In removal pairs, the
  original log is positive and the edited log is negative. In insertion
  pairs, these roles are reversed. A pair requires both verdicts to be
  correct. An unclear negative answer is incorrect without being a false
  alarm. For example, Qwen3-8B detects 72 native failures and solves 71
  pairs, with one unclear negative and no false alarms.
- `rq1_summary.csv` includes detections, false alarms, unclear answers
  and solved pairs for each group and change type. Each row uses the
  corresponding paired negatives. Group rows overlap the change totals.

A constant verdict solves no pairs. Reading the action outcomes directly
solves all 223 pairs with no false alarms. The three table outputs are
checked against the manuscript and supplement reference CSVs before writing.

## RQ2 before and after training

Install the NumPy extra for the paired bootstrap, then run the offline comparison.

```bash
python -m pip install -e '.[rq2]'
python -m diroex.analysis rq2 --root . --output outputs/rq2
```

This command compares nine NF4 base models with 18 students trained at seed 42.
It reads 2,682 base answers from `data/base_answers.tar.gz` and 5,364 student
answers from the existing scoring archive. Both rules score the same 149
steps-only insertion pairs per configuration. A pair requires “no” on the
original log and “yes” after insertion. An unclear answer is incorrect.
A constant verdict solves 0 of 149 pairs. Direct inspection of the action flags
solves 149 of 149 with no false alarms on the 149 originals.

The original RQ2 rule uses `label(text, 'prefix_only')`. The revised rule
(S5.1) was developed on these answers, including a review of 108 responses.
The comparison is exploratory and provides no independent validation.
The command checks each answer hash and both verdicts against
`results/reference_tables/rq2_pairs.csv`, an answer-level reference built from
the original inventory and the archived revised rule. It verifies the order
of episodes, bootstrap draws and all cells in the S11 and S15 references.

- `rq2_pairs.csv` in the output directory contains one row per pair and rule,
  including both verdicts, detections, false alarms and unclear answers.
- `figure4.csv` contains the numerical data for Figure 4. Use the revised
  rows for bar heights. The flag `original_na` marks the three bases whose
  original scores were unreliable. Raw original counts remain available.
- `s11_nf4_42.csv` reports gains, losses and student-minus-base differences.
  The pointwise 95% percentile intervals use 2,000 paired episode resamples
  with NumPy seed 20261105. They do not measure variation across training runs.
  The original interval columns retain the archived calculation.
- `mcnemar_nf4_42.csv` reports exact two-sided McNemar tests with Holm
  correction across the 18 RQ2 comparisons at 5%. RQ3 is a separate family.

## Repeated training at 10,000 updates (Table 9 and Table S13)

Run the following offline command after the standard CPU installation.

```bash
python -m diroex.analysis seeds --root . --output outputs/seeds
```

The command applies the revised RQ2 rule to archived answers on the same
149 steps-only insertion pairs at training seeds 42, 43 and 44. It reads
base answers from `base_answers.tar.gz`. The historical `score_replay.tar.gz`
contains the seed-42 students and the two additional Qwen3-0.6B runs with
Qwen answers. The other eight runs are in `seed_answers.tar.gz`. Each
member contains only the prompt IDs and generated answers. Its manifest
records checksums for both the compact file and the original output.

Four combinations were selected because they scored lower after training
under the original reading rule. Qwen3-0.6B with Qwen already had three
runs. The other 13 combinations have only one run under this schedule.
The analysis excludes halfway checkpoints from the 20,000-update schedule.
It reproduces scores from archived answers and does not retrain models.

- `table9.csv` and `s13.csv` are checked against both reference tables.
- `seed_pairs.csv` contains the verdicts and correctness of each pair.
  Base rows are repeated for each relevant teacher comparison.
- `seed_summary.csv` includes detections, false alarms and unclear answers.
  A constant verdict solves 0/149 pairs. Direct inspection of the action
  flags solves 149/149 with no false alarms on the 149 originals.
- `seed_stability.csv` separates pairs solved in all three runs from pairs
  missed in all three. Both count as stable. The base is excluded.

For Falcon-H1 3B and Llama-3.2 1B with Llama answers, seed 42 used an RTX
A6000 and seeds 43 and 44 used an L40S. Differences cannot be attributed to
the training seed alone. Scores use the automatic rule throughout, including
Falcon-H1 3B with Qwen at seed 44. No manual override is applied.

## RQ3 presentation of failures and paired tests

Run the following offline command after the standard CPU installation.

```bash
python -m diroex.analysis rq3 --root . --output outputs/rq3
```

The compact archive contains the matching information and the answers
needed to reproduce the tables. It separates the extension (5,936 answers),
the initial case studies (688) and the field and example changes (688).
The archived RQ3 rule uses `label(answer, 'prefix_only')`. Only a “yes”
counts as a report of failure. This command does not generate new answers.

### Table S14

The 27 pairs common to 18 students favor shorter logs. The second panel
uses all 43 pairs for the 16 students whose context limits allowed them.
The panels overlap. Each pair links a log with a recorded failure to a
distinct matched control. Both panels use 4-bit base weights.

In `s14.csv`, A and B restore the full step in place and at the end.
C and D move the full and shortened step to the end. Entries are gains/losses
in detections. The four cap columns give counts at the token limit on logs
with/without failures. The output `rq3_counts.csv` includes reports, unclear
answers and cap counts for each condition. No student raised a false alarm.
Always answering yes detects every failure and raises an alarm on every
control. Always answering no detects none. Direct action outcomes identify
all failures without false alarms. S14 is descriptive.

### Table S16

The first 24 tests use Qwen3-4B and Llama-3.2 1B trained on Llama answers.
They compare changes in reports on the same 43 positive logs or the same
43 controls. The field changes use the original position for Qwen3-4B
and the last position for Llama-3.2 1B. The last four tests compare mentions
of 75% and 25% in Llama-3.2 1B answers across all 86 logs. The archived
mention rule includes the hyphenated English spellings. The command checks
that editing or removing the example sentence leaves failure verdicts unchanged.

The output `s16.csv` gives exact two-sided McNemar probabilities, Holm-adjusted
probabilities across these 28 tests and decisions at 5%. RQ2 uses a separate
family. The two tables are checked against reference CSVs before export.

## Training format with fixed targets

Run this offline command after the standard CPU installation.

```bash
python -m diroex.analysis format --root . --output outputs/format
```

This comparison covers Qwen3-0.6B trained on Qwen3-8B answers at seeds
42, 43 and 44. The two training conditions share the same 10,000 examples
in the same order and the same target tokens. In the steps condition,
the summary, subgoals and recovery counts were removed together from 28
inputs. These comprised 14 distinct episodes with failures and 14 distinct
controls. Four entries were already in the first 10,000 positions. The same
24 replacements were made in both conditions.

The compact archive stores the selected positions, row indices, hashes of
the encoded inputs and targets, and 6,588 answers with their token-limit
flags. For each condition the three archived traces were identical on
these fields, so one copy is stored. The manifest records the six trace
digests and the adapter checksums from the training and inference reports.
The command checks the traces against the bundled training plan and checks
the reported adapter identities. It does not load weights or retrain models.

The test uses 117 pairs with a failure inserted in a shortened step and
66 pairs where all recorded failures were in shortened steps. The control
is the original log for insertions and the edited log for removals.
The reader is `label(answer, 'prefix_only')`. No false alarms occurred.
Either constant verdict solves no pairs. Direct inspection of action
outcomes solves all 117 and 66 pairs without false alarms.

- `format.csv` compares correct pairs with context kept or removed during
  training. Gains and losses are paired by trial within each seed and setting.
- `format_pairs.csv` includes each verdict, detection, false alarm and cap.
- `format_agreement.csv` compares Transformers NF4, Transformers BF16 and
  vLLM BF16 on the same adapters. Of 352 disagreements between Transformers
  NF4 and vLLM BF16, Transformers BF16 agrees with vLLM on 351. The 1,098
  comparisons reuse episodes across seeds and conditions.

Both summary files are verified against archived references. This descriptive
comparison concerns one student and a joint change to three types of context.
It cannot identify the mechanism behind the precision difference. It excludes
the earlier exploratory run that also regenerated teacher answers.

## Additional controls

Run the offline CPU analysis after the standard installation.

```bash
python -m diroex.analysis controls --root . --output outputs/controls
```

The file `controls.csv` contains a comparison identifier, a measure, its value
and a flag indicating whether that cell was checked against an archived or
published reference. Additional descriptive outputs have a false flag.
The command reads archived answers, training metadata and compact extracts.
It does not load weights or run training.

### Error messages and exploratory training

The `message` rows cover 25 matched manipulation pairs per student with
16-bit weights. They compare the same failure with and without its error
message against one shared negative. Changing the message changes length.
The `pilot` rows concern the earlier exploratory training run that also
changed targets. Selection counts use archived eligibility decisions.
The fixed-target experiment is reproduced by the separate format command.

### Teacher settings

The `budget` rows distinguish thinking disabled from zero intermediate
tokens with the thinking template. The other limits are 64, 128, 256, 512,
1,024 and no separate limit. For the same 149 insertion pairs, A uses
the teacher settings with thinking, B disables thinking, C uses the student
messages, D switches to greedy decoding with repetition penalty 1.05,
E limits output to 1,024 tokens, F uses Transformers BF16 and G uses NF4.
A and B reuse the corresponding budget answers. The initial rule strips
Answer: prefixes. The exploratory extended rule also strips an initial A:.
The precision rows compare nine students trained on Qwen answers.

The step-reference comparison uses a stored Boolean flag for an explicit
mention of the failed step number before the closing reasoning tag at the
128-token limit. It uses failures detected with no separate limit and missed
when thinking was disabled. The compact archive contains final answer text
and these indicators. Intermediate reasoning is excluded. The association
does not establish a mechanism.

### Training duration and sampling

Falcon rows use the revised reading rule at 6,000, 8,000 and 10,000 updates.
For the separate Qwen3-0.6B 20,000-update schedule, B is the halfway
checkpoint, C repeats the first 10,000 entries and D uses the next 10,000.
The historical 20,000-update run remains separate. The discrepancy between
the historical run and the new run is unresolved.

The sampling rows use source IDs, question categories, and the two archived
plans. Eligibility is taken from the plans. The analysis reconstructs
oversampling and checks the Qwen row order. The rank pilot uses one seed
and fixed alpha, so scale also changes with rank. For maximum-failure
questions the exploratory training-loss comparison uses second presentations
and first presentations of other examples within 1,000 updates, with at least
five controls per source. The relative drop is one minus the ratio of the
two means. It measures training fit, not test performance.

A constant verdict solves zero pairs. Direct action outcomes solve all 149
insertion pairs and all 25 matched manipulation pairs without false alarms.
An unclear answer counts as incorrect. Report counts and false alarms are
provided alongside correct pairs.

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
- `src/pairs.py`: shared answer loading, references and paired outcomes.
- `src/controls.py`: message, inference, duration and sampling controls.
- `src/format.py`: fixed-target training format and inference precision.
- `src/rq1.py`: steps-only comparisons for Tables 8 and S10.
- `src/seeds.py`: repeated training comparisons and pair stability.
- `src/rq3.py`: presentation contrasts and case study tests.
- `src/rq2.py`: RQ2 paired comparisons and reference checks.
- `src/scoring.py`: response reading rules.
- `src/data.py`: archive extraction and integrity checks.
- `src/run.py`: runtime paths, preparation and experiment launcher.
- `src/models.py`: pinned model download and verification.
- `src/experiments/`: training, generation and experimental evaluation.
- `src/prompting/`: prompt construction, examples and input preparation.
- `data/`: compressed inputs.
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
to the simulation datasets.

### External artifact distribution

The Zenodo deposit linked at the top of this README contains the training data
and all 18 student adapters. Access to these files does not replace the applicable
redistribution and reuse terms. Data licenses and model licenses have separate
scopes; no single license applies automatically to the entire ZIP.
