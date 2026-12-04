# Testing

`python -m pytest -q`: **17 tests pass.** The method is verified on synthetic data with a known answer before it's trusted on real data.

## What the tests prove

| Test | Proves |
|---|---|
| `test_matching_recovers_planted_effect_and_naive_is_biased` | With a planted +8 pt effect and deliberate confounding (angry customers switched more AND repeat more), matching recovers it within 3 pts, the 95% CI covers the truth, the naive estimate is biased upward, and the worst covariate SMD falls below 0.1 |
| `test_null_effect_is_not_invented` | With a true effect of 0, matching's CI includes 0, while the naive comparison shows a false 2+ pt "harm" |
| `test_thread_rebuild_keeps_valid_single_brand_threads` | Orphans (parent tweet missing), two-brand threads and third-party replies are dropped |
| `test_deep_reply_chains_resolve_to_root` | A 79-message conversation stays one conversation |
| `test_switch_tagging` (7 cases) | DM, phone and chat/email requests are tagged; ordinary answers are not |
| `test_template_detection_ignores_handles_numbers_and_signoffs` | "Sorry! Please DM us order 12 ^AB" and "... order 13 ^AC" count as one template |
| `test_repeat_contact_window_and_censoring` | 4 days later counts as repeat, 15 days doesn't; the last week of data is excluded |
| `test_conversation_outcomes_on_tiny_file` | First-response time, switch type, public resolution and went-quiet on a hand-checked file |
| `test_metric_validation_math` | Precision and recall against hand labels, with unlabelled rows ignored |
| `test_end_to_end_run_writes_all_outputs` | The full run writes the report, charts, Tableau CSVs and the 200-row labelling file |

## Bugs the tests caught

1. **Long conversations were silently cut short.** Thread rebuilding was meant to use pointer doubling but actually climbed one reply level per pass and stopped after 64 passes. Any tweet deeper than that pointed at a mid-thread tweet and was dropped: in a 79-message test conversation, 13 messages vanished. Fixed with real pointer doubling (about log2(depth) passes).
2. **The orphan flag became integers, not booleans,** after the fix above (`fillna` on an object column), which broke filtering. Fixed with an explicit cast.

## Scale

On 1.19M synthetic tweets (513,752 conversations), the full pipeline ran in 75 s on one CPU, so the real ~2.8M-tweet file should take about 3-4 minutes.

## Not yet done

- **Run on the real Kaggle file.** The build sandbox can't reach Kaggle, so every number so far is synthetic and is only used to test the method.
- **Hand labels for the resolution metric** (`outputs/labels/to_label.csv`).
- **The Tableau dashboard** (built by hand from `outputs/tableau/`, see `TABLEAU.md`).
