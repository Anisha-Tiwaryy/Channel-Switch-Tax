"""Tag what the brand did and what the customer said.

* channel switch: the brand asks the customer to move off the public thread
  (DM, phone, chat/web form, email). The first brand reply's action is the "treatment".
* templates: replies a brand sends near-verbatim to many customers (after stripping
  handles, links, numbers and agent sign-offs).
* issue type: a keyword bucket for the customer's opening message (a covariate).
"""
import re

import numpy as np
import pandas as pd

SWITCH_PATTERNS = {
    "dm": r"\b(dm|d\.m\.|direct message|private message|pm us|message us privately|send us a (?:dm|note|message)|"
          r"via dm|over dm|in dm|by dm|dming|follow and dm|reach us (?:via|by|in) dm)\b",
    "phone": r"\b(call us|give us a (?:call|ring)|phone us|ring us|reach us (?:at|on) \+?\d|"
             r"call (?:our|the) (?:team|support|helpline|number))\b",
    "web_chat_email": r"\b(live chat|chat with us|chat (?:team|support)|web ?form|contact form|"
                      r"email us|e-mail us|fill (?:out|in) (?:this|the) form|visit (?:us at|our support|https?))\b",
}
_SWITCH = {k: re.compile(v, re.I) for k, v in SWITCH_PATTERNS.items()}

ISSUES = {
    "billing_refund": r"\b(bill|billed|charge[ds]?|refund|overcharg\w*|payment|money back|fee)\b",
    "delivery_order": r"\b(deliver\w*|order|package|parcel|shipping|shipped|tracking|arriv\w*)\b",
    "outage_network": r"\b(outage|down|no service|signal|internet|wifi|connection|network|slow)\b",
    "account_login": r"\b(account|log ?in|password|locked|hacked|verify|verification)\b",
    "app_device": r"\b(app|update|ios|iphone|android|crash\w*|bug|glitch|battery|screen)\b",
    "travel": r"\b(flight|delay\w*|cancel\w*|seat|bag(?:gage)?|luggage|train|booking)\b",
}
_ISSUES = {k: re.compile(v, re.I) for k, v in ISSUES.items()}

_HANDLE = re.compile(r"@\w+")
_URL = re.compile(r"https?://\S+")
_NUM = re.compile(r"\d+")
_SIGN = re.compile(r"(\^|-|–|\*)\s?[a-z]{1,3}\s*$", re.I)   # sign-offs like ^MD, -AB


def switch_type(text: str) -> str | None:
    for name, rx in _SWITCH.items():
        if rx.search(text or ""):
            return name
    return None


def issue_type(text: str) -> str:
    for name, rx in _ISSUES.items():
        if rx.search(text or ""):
            return name
    return "other"


def has_signoff(text: str) -> bool:
    return bool(_SIGN.search((text or "").strip()))


def normalise(text: str) -> str:
    t = _URL.sub(" ", text or "")
    t = _HANDLE.sub(" ", t)
    t = _SIGN.sub(" ", t.strip())
    t = _NUM.sub("#", t.lower())
    return " ".join(re.sub(r"[^a-z# ]+", " ", t).split())


def template_flags(brand_tweets: pd.DataFrame, min_uses: int = 20) -> pd.Series:
    """True for replies whose normalised text this brand sent at least `min_uses` times."""
    key = brand_tweets["text"].map(normalise)
    counts = key.groupby([brand_tweets["brand"], key]).transform("size")
    return counts >= min_uses


def sentiment_scores(texts: pd.Series) -> np.ndarray:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(_HANDLE.sub("", t or ""))["compound"] for t in texts], dtype="float32")
