# The Channel-Switch Tax

**When a support team's first reply moves a customer off the public thread ("please DM us", "call us on..."), does that customer come back with the same problem? And how much of the usual answer to that question is just bias?**

AI agents in contact centres now decide the *channel, timing and message* for every customer interaction. This project measures one of those decisions on real conversations: rebuilding ~2.8M public customer-support tweets (Kaggle, *Customer Support on Twitter*) into conversations, then testing whether a channel switch on the first reply changes the chance the customer comes back within 7 days. It also asks whether first-response time matters, and whether template replies do worse than personal ones.

Stack: **Python, pandas, NumPy, SciPy, scikit-learn (propensity models), VADER sentiment, Matplotlib, Tableau Public.**

## Why the obvious analysis is wrong

Brands push the hardest, angriest and most account-specific complaints to DM. Those customers come back more often *anyway*. So "switched conversations come back more" mixes the effect of the channel with the effect of the complaint. This project:

1. **Picks an outcome that is visible whatever channel the conversation moved to.** "Did the customer say thanks in public?" is biased against switching, because a problem solved in DM leaves no public trace. Instead, the primary outcome is **repeat contact**: did the same customer open a *new* public conversation with the same brand within 7 days? Conversations from the last 7 days of data are excluded, since their window is incomplete.
2. **Compares like with like.** Each switched conversation is matched to an in-thread one *from the same brand* with a similar propensity to be switched. The propensity uses opening sentiment, length, question, issue type, hour, weekend and response time. Covariate balance is checked before and after matching.
3. **Puts a confidence interval on the effect** with a cluster bootstrap over brands, because brands differ more than conversations do.
4. **Uses a negative control for timing.** Response time can't change the tone of a message written *before* the reply. If the two correlate, brands triage by tone, and any raw "faster replies help" claim is partly confounded.
5. **Proves the method on data with a known answer first.** On synthetic twcs-format data with a planted +8.0 pt effect, matching recovers **+7.7 pts (95% CI +6.0 to +9.4)**, while the naive comparison says +11.3. With a planted effect of zero, matching finds nothing, while the naive comparison invents harm. Both are automated tests.

## Run it

1. Download `twcs.csv` from kaggle.com/datasets/thoughtvector/customer-support-on-twitter into `data/`.
2. Run:

```bash
pip install -r requirements.txt
python -m cst.run --twcs data/twcs.csv          # about 3-4 minutes on a laptop
```

Outputs land in `outputs/`:

| File | What it is |
|---|---|
| `report.md` | The Data Labs report: key findings, the next-best-action table, method, limitations. Every number is filled in from `results.json` |
| `results.json` | Every number, so nothing in the report is typed by hand |
| `charts/` | Naive vs matched effect, covariate balance, response-time curve, switch heatmap by brand and hour |
| `tableau/` | Tidy CSVs for the Tableau Public dashboard (see `TABLEAU.md`) |
| `labels/to_label.csv` | 200 random conversations to hand-label (see below) |

## Validating the metric by hand

`outputs/labels/to_label.csv` has 200 random conversations. Read each one and put `1` or `0` in `human_resolved` (was the customer's problem actually resolved?). Save it as `labels/labelled.csv` and re-run: the report then gives the automatic resolution metric's precision and recall against your labels. It takes about an hour, and it answers the question every interviewer asks: "how do you know your metric means anything?"

## What's measured

| Question | Method | Output |
|---|---|---|
| Does switching channel on the first reply change 7-day repeat contact? | Within-brand propensity matching, ATT, cluster bootstrap CI, balance table | `channel_switch` in results |
| Does first-response time matter? | Bucketed outcome curve, within-brand Spearman, negative control | `timing` |
| Do templates do worse than personal replies? | Template detection (normalised near-duplicates sent 20+ times by a brand), chi-square | `templates` |
| When should an AI agent switch? | Matched effect per issue type x opening tone, with a recommendation per cell | `next_best_action` |

## Limitations

- This is **public Twitter support from 2017**, not voice calls or WhatsApp. The channel and timing logic carries over, but the exact numbers may not.
- Matching removes bias only from what's measured. Severity beyond tone, length and issue type isn't observed, so the effect is "after adjusting for", not proof.
- Issue type uses keyword buckets, and sentiment uses VADER (built for social media English, weak on sarcasm).
- Repeat contact only sees customers who come back *publicly*. Someone who calls instead looks like a non-repeat.

See `TESTING.md` for the tests and the bugs they caught.
