"""Load the Kaggle "Customer Support on Twitter" file (twcs.csv) and rebuild conversations.

twcs.csv columns: tweet_id, author_id, inbound, created_at, text, response_tweet_id,
in_response_to_tweet_id. Customers are anonymised numeric ids; brands are handles
like "AppleSupport". Replies point to their parent with in_response_to_tweet_id.

A thread = a customer's opening tweet (inbound, not a reply) plus everything that
descends from it. We keep threads where exactly one brand replied.
"""
import numpy as np
import pandas as pd

TWCS_DTYPES = {"tweet_id": "int64", "author_id": "string", "inbound": "bool", "text": "string",
               "response_tweet_id": "string", "in_response_to_tweet_id": "float64"}


def load_twcs(path: str, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=TWCS_DTYPES, nrows=nrows)
    df["created_at"] = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    df["text"] = df["text"].fillna("")
    return df


def assign_threads(df: pd.DataFrame) -> pd.DataFrame:
    """Give every tweet the id of its root (opening) tweet, by pointer doubling: each pass
    replaces "my ancestor" with "my ancestor's ancestor", so a chain of depth n resolves in
    about log2(n) vectorised passes. (Bug caught by test_deep_reply_chains_resolve_to_root:
    the first version climbed one level per pass and stopped after 64, silently dropping
    the tail of long conversations.)"""
    ids = df["tweet_id"].to_numpy()
    parent = df["in_response_to_tweet_id"].to_numpy()
    anc = pd.Series(np.where(np.isnan(parent), ids.astype("float64"), parent), index=ids)
    for _ in range(64):                                   # 2^64 depth: never the limit
        nxt = anc.reindex(anc.to_numpy()).to_numpy()      # ancestor of my ancestor
        step = ~np.isnan(nxt) & (nxt != anc.to_numpy())
        if not step.any():
            break
        anc = pd.Series(np.where(step, nxt, anc.to_numpy()), index=ids)
    out = df.copy()
    out["thread_id"] = anc.to_numpy()
    # A root that isn't in the file (deleted / not collected parent) makes the thread an orphan.
    roots_ok = pd.Series(df["in_response_to_tweet_id"].isna().to_numpy(), index=ids)
    out["orphan"] = ~roots_ok.reindex(out["thread_id"].to_numpy()).fillna(False).astype(bool).to_numpy()
    return out


def build_threads(df: pd.DataFrame) -> pd.DataFrame:
    """One row per tweet, ordered within each valid thread, with brand and customer ids."""
    t = assign_threads(df)
    t = t[~t["orphan"]].copy()
    t["thread_id"] = t["thread_id"].astype("int64")
    roots = t[t["tweet_id"] == t["thread_id"]][["thread_id", "author_id", "inbound", "created_at"]]
    roots = roots[roots["inbound"]].rename(columns={"author_id": "customer_id", "created_at": "opened_at"})
    t = t.merge(roots[["thread_id", "customer_id", "opened_at"]], on="thread_id", how="inner")
    brands = t[~t["inbound"]].groupby("thread_id")["author_id"].agg(lambda s: s.unique().tolist())
    one_brand = brands[brands.str.len() == 1].str[0].rename("brand")
    t = t.merge(one_brand, left_on="thread_id", right_index=True, how="inner")
    # Keep only tweets by the opening customer or the brand (drops third-party chimers-in).
    t = t[(t["author_id"] == t["customer_id"]) | (t["author_id"] == t["brand"])]
    t["role"] = np.where(t["author_id"] == t["brand"], "brand", "customer")
    t = t.sort_values(["thread_id", "created_at", "tweet_id"]).reset_index(drop=True)
    t["turn"] = t.groupby("thread_id").cumcount()
    return t[["thread_id", "tweet_id", "turn", "role", "brand", "customer_id", "created_at", "opened_at", "text"]]
