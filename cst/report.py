"""Charts and the Data Labs report, generated from results.json so every number is traceable."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, ACCENT, ACCENT2 = "#1f2937", "#9ca3af", "#2563eb", "#dc2626"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def write_charts(conv: pd.DataFrame, res: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    cs = res["channel_switch"]
    # 1. Naive vs matched effect.
    if cs.get("matched"):
        m = cs["matched"]["repeat_7d"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        vals = [100 * cs["naive"]["difference"], 100 * m["att"]]
        ax.barh(["Naive comparison", "Matched (same brand,\nsimilar complaint)"], vals, color=[MUTED, ACCENT])
        lo, hi = 100 * m["ci95"][0], 100 * m["ci95"][1]
        ax.errorbar(vals[1], 1, xerr=[[vals[1] - lo], [hi - vals[1]]], color=INK, capsize=4)
        ax.axvline(0, color=INK, lw=0.8)
        for i, v in enumerate(vals):
            ax.text(v, i, f"  {v:+.1f} pts", va="center", fontsize=9, color=INK)
        ax.set_xlabel("Change in 7-day repeat contact when the first reply moves the customer off-thread (pts)")
        _style(ax, "Effect of a channel switch on coming back within 7 days")
        fig.tight_layout()
        fig.savefig(outdir / "switch_effect.png", dpi=160)
        plt.close(fig)
        # 2. Balance.
        bal = pd.DataFrame(cs["balance"])
        fig, ax = plt.subplots(figsize=(6, 3.6))
        y = range(len(bal))
        ax.scatter(bal["smd_before"].abs(), y, color=MUTED, label="before matching")
        ax.scatter(bal["smd_after"].abs(), y, color=ACCENT, label="after matching")
        ax.axvline(0.1, color=ACCENT2, ls="--", lw=0.8)
        ax.set_yticks(list(y), bal["covariate"], fontsize=8)
        ax.set_xlabel("|standardised mean difference| (below 0.1 = balanced)")
        ax.legend(frameon=False, fontsize=8)
        _style(ax, "Matching makes switched and in-thread conversations comparable")
        fig.tight_layout()
        fig.savefig(outdir / "balance.png", dpi=160)
        plt.close(fig)
    # 3. Response-time curve.
    cur = pd.DataFrame(res["timing"]["curve"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(cur["rt_bucket"], 100 * cur["repeat_7d"], marker="o", color=ACCENT, label="7-day repeat contact")
    ax.plot(cur["rt_bucket"], 100 * cur["resolved_public"], marker="o", color=MUTED, label="resolved in public")
    ax.set_ylabel("% of conversations")
    ax.set_xlabel("Time to the brand's first reply")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Outcomes by first-response time")
    fig.tight_layout()
    fig.savefig(outdir / "response_time.png", dpi=160)
    plt.close(fig)
    # 4. Hour-of-day heatmap of switch rate by brand (top 12 brands).
    top = conv["brand"].value_counts().head(12).index
    hm = conv[conv["brand"].isin(top)].pivot_table(index="brand", columns="hour", values="switched", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    im = ax.imshow(hm.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(hm.index)), hm.index, fontsize=8)
    ax.set_xticks(range(0, 24, 3), range(0, 24, 3), fontsize=8)
    ax.set_xlabel("Hour opened (UTC)")
    fig.colorbar(im, ax=ax, label="share of first replies that switch channel")
    _style(ax, "Who switches channels, and when")
    fig.tight_layout()
    fig.savefig(outdir / "switch_heatmap.png", dpi=160)
    plt.close(fig)


def _pts(x):
    return f"{100 * x:+.1f} pts"


def write_report(res: dict, path: Path) -> None:
    d, cs, tm, tp = res["data"], res["channel_switch"], res["timing"], res["templates"]
    m = cs.get("matched") or {}
    rep = m.get("repeat_7d", {})
    L = []
    L.append("# The Channel-Switch Tax\n")
    L.append("*When a support team's first reply moves the customer off the public thread, do they come back?*\n")
    L.append(f"**Data:** {d['conversations']:,} customer-support conversations with {d['brands']} brands "
             f"({d['date_from'][:10]} to {d['date_to'][:10]}), rebuilt from {d['tweets']:,} public tweets "
             f"(Kaggle, Customer Support on Twitter).\n")
    L.append("## Key findings\n")
    if rep:
        verdict = ("raises" if rep["ci95"][0] > 0 else "lowers" if rep["ci95"][1] < 0 else "does not clearly change")
        L.append(f"1. **Moving a customer off-thread on the first reply {verdict} the chance they come back within 7 days.** "
                 f"Matched effect {_pts(rep['att'])} (95% CI {_pts(rep['ci95'][0])} to {_pts(rep['ci95'][1])}), "
                 f"from {rep['pairs']:,} matched pairs across {m['brands_used']} brands.")
        L.append(f"2. **The naive comparison is misleading.** Switched conversations come back "
                 f"{_pts(cs['naive']['difference'])} more often before matching. Brands send harder, angrier complaints "
                 f"to DM, so part of that gap is the customer, not the channel. Worst covariate imbalance fell from "
                 f"{m['max_abs_smd_before']:.2f} to {m['max_abs_smd_after']:.2f} after matching.")
    rho, neg = tm["within_brand_spearman_repeat_median"], tm["negative_control_spearman_open_sentiment_median"]
    if rho is not None:
        L.append(f"3. **Response time:** within a brand, slower first replies correlate with repeat contact at a median "
                 f"Spearman rho of {rho:+.3f}. The negative control (response time vs the tone of a message written "
                 f"*before* the reply) gives {neg:+.3f}; anything clearly non-zero there means brands triage by tone, so "
                 f"the timing link is partly confounded.")
    if "resolved_public" in tp:
        r = tp["resolved_public"]
        L.append(f"4. **Templates vs personal replies** (in-thread answers only, {tp['n']:,} conversations, "
                 f"{100 * tp['template_share']:.0f}% templated): public resolution {100 * r['template_rate']:.1f}% vs "
                 f"{100 * r['personal_rate']:.1f}% (chi-square p = {r['p']:.2g}).")
    L.append("\n## What this means for an AI agent choosing channel and timing\n")
    if res.get("next_best_action"):
        L.append("| Issue | Opening tone | Matched pairs | Switch effect on repeat contact | 95% CI | Recommendation |")
        L.append("|---|---|---|---|---|---|")
        for r in res["next_best_action"]:
            L.append(f"| {r['issue']} | {r['opening_tone']} | {r['pairs']:,} | {r['switch_effect_on_repeat_pts']:+.1f} pts | "
                     f"{r['ci95_pts'][0]:+.1f} to {r['ci95_pts'][1]:+.1f} | {r['recommendation']} |")
        L.append("\nA rule an AI agent could start from: switch channel only in the cells where the effect is negative "
                 "or not clearly different, and answer in the thread where switching clearly raises repeat contact.\n")
    L.append("![effect](charts/switch_effect.png)\n![balance](charts/balance.png)\n"
             "![timing](charts/response_time.png)\n![heatmap](charts/switch_heatmap.png)\n")
    L.append("## Method\n")
    L.append("- **Threads:** every tweet is linked to its opening tweet through reply ids; kept conversations where exactly "
             "one brand replied. **Treatment:** the brand's first reply asks to move to DM, phone, chat or email (regex, see `cst/tagging.py`).")
    L.append("- **Outcome:** the same customer opens a new public conversation with the same brand within 7 days. It is "
             "observable whichever channel the conversation moved to. Conversations from the last 7 days of data are excluded.")
    L.append("- **Matching:** within each brand, logistic-regression propensity on opening sentiment (VADER), length, question "
             "mark, issue type, hour, weekend and first-response time; 1:1 nearest neighbour with replacement, caliper 0.2 SD "
             "of the logit. Confidence intervals from a cluster bootstrap over brands.")
    L.append("- **Validated on synthetic data with a planted effect** before running on real data (see TESTING.md).\n")
    L.append("## Limitations\n")
    L.append("- Public Twitter support (2017), not voice or WhatsApp. The channel and timing logic carries over; the exact numbers may not.")
    L.append("- Matching only removes bias from what is measured. Complaint severity beyond tone, length and issue type is not observed.")
    L.append("- \"Resolved in public\" is biased against switching (DM resolutions are invisible), so it is never used to judge switching.")
    if res.get("metric_validation"):
        mv = res["metric_validation"]
        L.append(f"- The automatic resolution metric was checked against {mv['labelled']} hand-labelled conversations: "
                 f"precision {mv['precision']:.2f}, recall {mv['recall']:.2f}.")
    else:
        L.append("- The automatic resolution metric has **not yet** been checked against hand labels "
                 "(`outputs/labels/to_label.csv`, 200 conversations).")
    path.write_text("\n".join(L) + "\n")
