# Reference scores

[non_omission_measures.csv](non_omission_measures.csv) contains the reference scores
for both teacher arms and the four Qwen3-0.6B training controls. The reproduction
command recalculates these scores from the archived answers and compares them
with this table:

```bash
# Run from the repository root.
python -m diroex.analysis replay --root . --output outputs/replay
```

Values are proportions from 0 to 1. For each measure, `_n` gives the denominator;
`_lo` and `_hi` give the 95% percentile bootstrap interval (2,000 episode-level
resamples, seed 20261102). Omission scores are excluded because their reading
rule was not validated sufficiently.

| Column | Meaning |
|---|---|
| `pair_failure_inserted` | Both verdicts correct after failure insertion; 149 pairs |
| `pair_failure_removed` | Both verdicts correct after failure removal; 74 pairs |
| `summary_not_updated` | Inserted failure detected despite the unchanged summary; 149 logs |
| `summary_removed_inserted` | Inserted failure detected with step records only; 149 logs |
| `summary_removed_original_failures` | Recorded failures detected with step records only; 74 original logs |
| `summary_removed_false_alarm` | Failure reported on a failure-free log with step records only; 223 logs |
| `summary_only_inserted` | Inserted failure detected after removing the step records; 149 logs |
| `location_union` | Failed step number or target object cited in a non-negated failure sentence; 149 full logs |
| `location_step_number` | Failed step number cited; 149 full logs |

The steps-only condition also removes subgoals and recovery totals.
In full logs, the summary provides failure locations, so location scores do not
establish that the model used individual step records.
