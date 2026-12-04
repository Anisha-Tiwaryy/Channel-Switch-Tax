"""The statistics.

Core question: when a brand's FIRST reply moves the customer to another channel
(DM / phone / chat), does that customer come back with a new public complaint within
7 days more or less often than a comparable customer who got an answer in the thread?

The naive comparison is confounded: brands push angry, complex or account-specific
complaints to DM more often, and those customers come back more anyway. So we match
each switched conversation to an in-thread one FROM THE SAME BRAND with a similar
propensity to be switched (opening sentiment, length, question, issue type, hour,
weekend, response time), check covariate balance, and report the average effect on
the switched (ATT) with a bootstrap confidence interval.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

COVARIATES = ["open_sentiment", "log_len", "open_has_question", "hour_sin", "hour_cos", "weekend", "log_frt"]
ISSUES = ["billing_refund", "delivery_order", "outage_network", "account_login", "app_device", "travel", "other"]
RT_BUCKETS = [0, 5, 15, 60, 180, 720, 1440, np.inf]
RT_LABELS = ["<5m", "5-15m", "15-60m", "1-3h", "3-12h", "12-24h", ">24h"]


def design(conv: pd.DataFrame) -> pd.DataFrame:
    d = conv.copy()
    d["log_len"] = np.log1p(d["open_len"])
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["log_frt"] = np.log1p(d["first_response_min"])
    for i in ISSUES[:-1]:
        d[f"issue_{i}"] = (d["issue"] == i).astype(float)
    for c in ("open_has_question", "weekend"):
        d[c] = d[c].astype(float)
    return d


def covariate_cols() -> list[str]:
    return COVARIATES + [f"issue_{i}" for i in ISSUES[:-1]]


def smd(a: pd.Series, b: pd.Series) -> float:
    s = np.sqrt((a.var() + b.var()) / 2)
    return 0.0 if s == 0 or np.isnan(s) else float((a.mean() - b.mean()) / s)


def match_within_brand(d: pd.DataFrame, treat: str, caliper_sd: float = 0.2, min_group: int = 30,
                       rng: np.random.Generator | None = None) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on the logit propensity, with replacement, inside each brand.
    Returns treated rows joined to their matched control (suffix _c)."""
    rng = rng or np.random.default_rng(0)
    cols = covariate_cols()
    pairs = []
    for brand, g in d.groupby("brand"):
        t, c = g[g[treat]], g[~g[treat]]
        if len(t) < min_group or len(c) < min_group:
            continue
        X = g[cols].to_numpy(dtype=float)
        model = LogisticRegression(max_iter=1000, C=1.0).fit(X, g[treat].to_numpy())
        p = np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
        logit = pd.Series(np.log(p / (1 - p)), index=g.index)
        cal = caliper_sd * logit.std()
        cl = logit.loc[c.index].sort_values()
        cv, ci = cl.to_numpy(), cl.index.to_numpy()
        for idx in t.index:
            x = logit.loc[idx]
            j = np.searchsorted(cv, x)
            cand = [k for k in (j - 1, j) if 0 <= k < len(cv)]
            if not cand:
                continue
            k = min(cand, key=lambda k: abs(cv[k] - x))
            if abs(cv[k] - x) <= cal:
                pairs.append((idx, ci[k], brand, x, cv[k]))
    if not pairs:
        return pd.DataFrame()
    P = pd.DataFrame(pairs, columns=["t_idx", "c_idx", "brand", "logit_t", "logit_c"])
    T = d.loc[P["t_idx"]].reset_index(drop=True)
    C = d.loc[P["c_idx"]].reset_index(drop=True).add_suffix("_c")
    return pd.concat([T, C], axis=1)


def att(matched: pd.DataFrame, outcome: str, n_boot: int = 500, seed: int = 0) -> dict:
    diff = matched[outcome].astype(float).to_numpy() - matched[f"{outcome}_c"].astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    # Cluster bootstrap by brand: brands differ a lot, so resample brands, not pairs.
    brands = matched["brand"].to_numpy()
    ub = np.unique(brands)
    groups = {b: diff[brands == b] for b in ub}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        boots.append(np.concatenate([groups[b] for b in pick]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"att": float(diff.mean()), "ci95": [float(lo), float(hi)], "pairs": int(len(diff)),
            "treated_rate": float(matched[outcome].astype(float).mean()),
            "matched_control_rate": float(matched[f"{outcome}_c"].astype(float).mean())}


def balance_table(d: pd.DataFrame, matched: pd.DataFrame, treat: str) -> pd.DataFrame:
    rows = []
    for c in covariate_cols():
        rows.append({"covariate": c,
                     "smd_before": smd(d.loc[d[treat], c], d.loc[~d[treat], c]),
                     "smd_after": smd(matched[c], matched[f"{c}_c"])})
    return pd.DataFrame(rows)


def channel_switch_effect(conv: pd.DataFrame, n_boot: int = 500) -> dict:
    d = design(conv[conv["repeat_observable"]])
    naive = {
        "switched_rate": float(d.loc[d["switched"], "repeat_7d"].mean()),
        "in_thread_rate": float(d.loc[~d["switched"], "repeat_7d"].mean()),
    }
    naive["difference"] = naive["switched_rate"] - naive["in_thread_rate"]
    m = match_within_brand(d, "switched")
    out = {"n_conversations": int(len(d)), "n_switched": int(d["switched"].sum()), "naive": naive}
    if m.empty:
        out["matched"] = None
        return out
    bal = balance_table(d, m, "switched")
    out["matched"] = {
        "repeat_7d": att(m, "repeat_7d", n_boot),
        "escalated": att(m, "escalated", n_boot),
        "went_quiet": att(m, "went_quiet", n_boot),
        "brands_used": int(m["brand"].nunique()),
        "max_abs_smd_before": float(bal["smd_before"].abs().max()),
        "max_abs_smd_after": float(bal["smd_after"].abs().max()),
    }
    out["balance"] = bal.round(3).to_dict("records")
    out["_matched_df"] = m
    return out


def response_time_curve(conv: pd.DataFrame) -> dict:
    d = conv[conv["repeat_observable"]].copy()
    d["rt_bucket"] = pd.cut(d["first_response_min"], RT_BUCKETS, labels=RT_LABELS, right=False)
    curve = d.groupby("rt_bucket", observed=False).agg(
        n=("repeat_7d", "size"), repeat_7d=("repeat_7d", "mean"),
        resolved_public=("resolved_public", "mean"), escalated=("escalated", "mean")).reset_index()
    # Within-brand Spearman, so brand differences don't masquerade as a timing effect.
    rhos, neg = [], []
    for _, g in d.groupby("brand"):
        if len(g) < 200:
            continue
        rhos.append(stats.spearmanr(g["first_response_min"], g["repeat_7d"]).statistic)
        # Negative control: response time cannot CAUSE the opening message's tone (it came first).
        # A clear correlation here means brands triage by tone, i.e. timing is confounded.
        neg.append(stats.spearmanr(g["first_response_min"], g["open_sentiment"]).statistic)
    return {
        "curve": curve.assign(rt_bucket=curve["rt_bucket"].astype(str)).round(4).to_dict("records"),
        "within_brand_spearman_repeat_median": float(np.nanmedian(rhos)) if rhos else None,
        "negative_control_spearman_open_sentiment_median": float(np.nanmedian(neg)) if neg else None,
        "brands": len(rhos),
    }


def template_vs_personal(conv: pd.DataFrame) -> dict:
    d = conv[(~conv["switched"]) & conv["first_is_template"].notna() & conv["repeat_observable"]].copy()
    d["first_is_template"] = d["first_is_template"].astype(bool)
    out = {}
    for outcome in ("resolved_public", "repeat_7d", "went_quiet"):
        tab = pd.crosstab(d["first_is_template"], d[outcome])
        if tab.shape == (2, 2):
            chi2, p, _, _ = stats.chi2_contingency(tab)
            rates = d.groupby("first_is_template")[outcome].mean()
            out[outcome] = {"template_rate": float(rates.get(True, np.nan)),
                            "personal_rate": float(rates.get(False, np.nan)), "chi2": float(chi2), "p": float(p)}
    out["n"] = int(len(d))
    out["template_share"] = float(d["first_is_template"].mean()) if len(d) else None
    return out


def next_best_action(conv: pd.DataFrame, min_pairs: int = 50) -> pd.DataFrame:
    """Matched effect of switching on repeat contact, per issue type x opening tone."""
    d = design(conv[conv["repeat_observable"]])
    d["tone"] = pd.cut(d["open_sentiment"], [-1.01, -0.05, 0.05, 1.01], labels=["negative", "neutral", "positive"])
    rows = []
    for (issue, tone), g in d.groupby(["issue", "tone"], observed=True):
        m = match_within_brand(g, "switched", min_group=15)
        if len(m) < min_pairs:
            continue
        e = att(m, "repeat_7d", n_boot=200)
        lo, hi = e["ci95"]
        rec = ("answer in thread" if lo > 0 else "move to DM/phone" if hi < 0 else "no clear difference")
        rows.append({"issue": issue, "opening_tone": str(tone), "pairs": e["pairs"],
                     "switch_effect_on_repeat_pts": round(100 * e["att"], 1),
                     "ci95_pts": [round(100 * lo, 1), round(100 * hi, 1)], "recommendation": rec})
    return pd.DataFrame(rows)


def validate_metric(labels: pd.DataFrame) -> dict:
    """labels: thread_id, resolved_public (automatic), human_resolved (0/1, hand-labelled)."""
    l = labels.dropna(subset=["human_resolved"])
    y, p = l["human_resolved"].astype(int), l["resolved_public"].astype(int)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return {"labelled": int(len(l)), "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "agreement": float((y == p).mean()) if len(l) else None}
