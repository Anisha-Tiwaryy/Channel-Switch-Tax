"""One row per conversation: what the customer opened with, what the brand did first,
and what happened afterwards.

Outcomes, and how far each can be trusted:
  repeat_7d        the same customer opens a NEW public thread with the same brand within
                   7 days. Observable whatever channel the conversation moved to, so this
                   is the primary outcome for the channel-switch question.
  resolved_public  the customer's last public message reads as thanks / fixed. Biased against
                   channel switches (a resolved DM conversation leaves no public trace), so it
                   is reported but never used alone to judge switching.
  escalated        customer sentiment drops from their first to their last public message.
  went_quiet       the customer never replied publicly after the brand's first reply.
Threads opened in the last 7 days of the data are excluded from repeat_7d (no full window).
"""
import re

import numpy as np
import pandas as pd

from .tagging import has_signoff, issue_type, sentiment_scores, switch_type, template_flags

THANKS = re.compile(r"\b(?:thanks|thank you|thx|ty|appreciate\w*|cheers|resolved|fixed|works now|working now|sorted)\b", re.I)
REPEAT_WINDOW = pd.Timedelta(days=7)


def conversation_table(tweets: pd.DataFrame, template_min_uses: int = 20) -> pd.DataFrame:
    t = tweets.copy()
    brand_rows = t["role"] == "brand"
    t.loc[brand_rows, "is_template"] = template_flags(t[brand_rows], template_min_uses)

    cust = t[t["role"] == "customer"]
    first_c = cust.groupby("thread_id").head(1).set_index("thread_id")
    last_c = cust.groupby("thread_id").tail(1).set_index("thread_id")
    brand = t[brand_rows]
    first_b = brand.groupby("thread_id").head(1).set_index("thread_id")

    conv = pd.DataFrame(index=first_c.index)
    conv["brand"] = first_c["brand"]
    conv["customer_id"] = first_c["customer_id"]
    conv["opened_at"] = first_c["opened_at"]
    conv["open_text"] = first_c["text"]
    conv["first_brand_at"] = first_b["created_at"]
    conv["first_brand_text"] = first_b["text"]
    conv["first_is_template"] = first_b["is_template"].astype("boolean")
    conv = conv[conv["first_brand_at"].notna()]           # brand never replied: out of scope

    conv["first_response_min"] = (conv["first_brand_at"] - conv["opened_at"]).dt.total_seconds() / 60
    conv = conv[conv["first_response_min"] >= 0]
    conv["switch_type"] = conv["first_brand_text"].map(switch_type)
    conv["switched"] = conv["switch_type"].notna()
    conv["first_has_signoff"] = conv["first_brand_text"].map(has_signoff)
    conv["issue"] = conv["open_text"].map(issue_type)
    conv["open_len"] = conv["open_text"].str.len()
    conv["open_has_question"] = conv["open_text"].str.contains(r"\?", regex=True)
    local = conv["opened_at"]
    conv["hour"] = local.dt.hour
    conv["weekend"] = local.dt.dayofweek >= 5

    n_c = cust.groupby("thread_id").size()
    n_b = brand.groupby("thread_id").size()
    conv["n_customer_msgs"] = n_c.reindex(conv.index).fillna(0).astype(int)
    conv["n_brand_msgs"] = n_b.reindex(conv.index).fillna(0).astype(int)

    # Customer replied after the first brand reply?
    after = cust.merge(conv[["first_brand_at"]], left_on="thread_id", right_index=True)
    replied = after[after["created_at"] > after["first_brand_at"]].groupby("thread_id").size()
    conv["went_quiet"] = replied.reindex(conv.index).fillna(0).eq(0)

    # Sentiment only where needed: first and last customer message.
    conv["open_sentiment"] = sentiment_scores(conv["open_text"])
    last_txt = last_c["text"].reindex(conv.index)
    conv["last_sentiment"] = sentiment_scores(last_txt.fillna(""))
    multi = conv["n_customer_msgs"] >= 2
    conv["escalated"] = multi & ((conv["last_sentiment"] - conv["open_sentiment"]) <= -0.3)
    last_role = t.groupby("thread_id")["role"].last().reindex(conv.index)
    conv["resolved_public"] = (last_role == "customer") & multi & (
        last_txt.fillna("").str.contains(THANKS) | (conv["last_sentiment"] >= 0.5))

    conv = add_repeat_contact(conv)
    return conv.reset_index()


def add_repeat_contact(conv: pd.DataFrame) -> pd.DataFrame:
    """repeat_7d: did this customer open another thread with the same brand within 7 days?"""
    conv = conv.sort_values("opened_at")
    nxt = conv.groupby(["customer_id", "brand"])["opened_at"].shift(-1)
    conv["repeat_7d"] = (nxt - conv["opened_at"]) <= REPEAT_WINDOW
    data_end = conv["opened_at"].max()
    conv["repeat_observable"] = conv["opened_at"] <= data_end - REPEAT_WINDOW
    return conv.sort_index()
