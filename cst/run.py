"""Run the whole study.

    python -m cst.run --twcs data/twcs.csv            # full Kaggle file (~3M tweets, ~10-20 min)
    python -m cst.run --twcs data/twcs.csv --nrows 500000   # quick pass

Writes to outputs/:
  results.json          every number in the report
  report.md             the Data Labs report, filled in from results.json
  charts/*.png          charts used in the report
  tableau/*.csv         tidy tables for the Tableau Public dashboard (see TABLEAU.md)
  labels/to_label.csv   200 random conversations to hand-label for metric validation
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (channel_switch_effect, next_best_action, response_time_curve, template_vs_personal,
                       validate_metric)
from .features import conversation_table
from .report import write_charts, write_report
from .threads import build_threads, load_twcs


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--twcs", required=True)
    ap.add_argument("--nrows", type=int)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--labels", default="labels/labelled.csv", help="hand labels, if you've done them")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    for sub in ("charts", "tableau", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    df = load_twcs(a.twcs, a.nrows)
    log(f"loaded {len(df):,} tweets", t0)
    tweets = build_threads(df)
    log(f"rebuilt {tweets['thread_id'].nunique():,} single-brand conversations", t0)
    conv = conversation_table(tweets)
    log(f"conversation table: {len(conv):,} rows, {conv['brand'].nunique()} brands", t0)

    res = {
        "data": {
            "tweets": int(len(df)), "conversations": int(len(conv)), "brands": int(conv["brand"].nunique()),
            "date_from": str(conv["opened_at"].min()), "date_to": str(conv["opened_at"].max()),
            "switch_rate_first_reply": float(conv["switched"].mean()),
            "switch_mix": conv["switch_type"].value_counts(normalize=True).round(4).to_dict(),
            "repeat_observable_share": float(conv["repeat_observable"].mean()),
        }
    }
    eff = channel_switch_effect(conv, n_boot=a.boot)
    matched = eff.pop("_matched_df", None)
    res["channel_switch"] = eff
    log("channel-switch effect done", t0)
    res["timing"] = response_time_curve(conv)
    res["templates"] = template_vs_personal(conv)
    nba = next_best_action(conv)
    res["next_best_action"] = nba.to_dict("records")
    log("timing, templates, next-best-action done", t0)

    # Per-brand effect (for the dashboard), only brands with enough matched pairs.
    if matched is not None and len(matched):
        pb = (matched.assign(diff=matched["repeat_7d"].astype(float) - matched["repeat_7d_c"].astype(float))
              .groupby("brand").agg(pairs=("diff", "size"), switch_effect=("diff", "mean")).reset_index())
        res["per_brand"] = pb[pb["pairs"] >= 100].sort_values("switch_effect").round(4).to_dict("records")

    # Metric validation sample (+ score it if labels exist).
    rng = np.random.default_rng(42)
    multi = conv[conv["n_customer_msgs"] >= 2]
    sample = multi.loc[rng.choice(multi.index, size=min(200, len(multi)), replace=False)]
    full = tweets[tweets["thread_id"].isin(sample["thread_id"])]
    convo_text = full.groupby("thread_id").apply(
        lambda g: " || ".join(f"{r.role.upper()}: {r.text}" for r in g.itertuples()), include_groups=False)
    lab = sample[["thread_id", "brand", "resolved_public"]].copy()
    lab["conversation"] = lab["thread_id"].map(convo_text)
    lab["human_resolved"] = ""
    lab.to_csv(out / "labels" / "to_label.csv", index=False)
    if Path(a.labels).exists():
        res["metric_validation"] = validate_metric(pd.read_csv(a.labels))

    # Tableau tables.
    cols = ["thread_id", "brand", "opened_at", "hour", "weekend", "issue", "open_sentiment", "first_response_min",
            "switched", "switch_type", "first_is_template", "first_has_signoff", "repeat_7d", "repeat_observable",
            "resolved_public", "escalated", "went_quiet", "n_customer_msgs", "n_brand_msgs"]
    conv[cols].to_csv(out / "tableau" / "conversations.csv", index=False)
    pd.DataFrame(res["timing"]["curve"]).to_csv(out / "tableau" / "response_time_curve.csv", index=False)
    nba.to_csv(out / "tableau" / "next_best_action.csv", index=False)
    if res.get("per_brand"):
        pd.DataFrame(res["per_brand"]).to_csv(out / "tableau" / "per_brand_effect.csv", index=False)
    if eff.get("balance"):
        pd.DataFrame(eff["balance"]).to_csv(out / "tableau" / "covariate_balance.csv", index=False)

    write_charts(conv, res, out / "charts")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    write_report(res, out / "report.md")
    log(f"done -> {out}/", t0)
    return res


if __name__ == "__main__":
    main()
