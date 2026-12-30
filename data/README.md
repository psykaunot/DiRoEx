# Data

| File or folder | Contents |
|---|---|
| [score_replay.tar.gz](score_replay.tar.gz) | Model answers and expected labels used to recalculate the scores |
| [generation_inputs.tar.gz](generation_inputs.tar.gz) | Full evaluation prompts, two training plans and nine Llama-arm training reports |

Run from the repository root to extract the generation inputs into a new folder:

```bash
python -m diroex.data unpack --root . --output outputs/generation_assets
```
