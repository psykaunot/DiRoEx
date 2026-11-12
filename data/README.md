# Data

| File or folder | Contents |
|---|---|
| [score_replay.tar.gz](score_replay.tar.gz) | Model answers and expected labels used to recalculate the scores |
| [generation_inputs.tar.gz](generation_inputs.tar.gz) | Full evaluation prompts, two training plans and nine Llama-arm training reports |
| [annotations/cases.json.gz](annotations/cases.json.gz) | The 216 selected answers, with their questions and execution logs |
| [annotations/labels.json](annotations/labels.json) | The two human annotators' labels for those 216 answers |
| [annotations/sampling.json](annotations/sampling.json) | Selection settings and sample composition |

Annotations identify the two human readers as `rater_a` and `rater_b`. Each reader
labels correctness, relevance and additional details. Names and personal notes
are not included.

Run from the repository root to extract the generation inputs into a new folder:

```bash
python -m diroex.data unpack --root . --output outputs/generation_assets
```

To calculate annotation agreement:

```bash
python -m diroex.annotations --root . --output outputs/annotations.json
```
