"""Write a synthetic file in the exact twcs.csv format, with a KNOWN true effect.

Used only to test the pipeline (and to prove the matching recovers the truth). Never
used for findings. The confounding is deliberate and mirrors real support desks:
angry customers are more likely to be moved to DM AND more likely to come back anyway,
so a naive comparison overstates the harm of switching.

Usage: python scripts/make_synthetic_twcs.py --customers 20000 --effect 0.08 --out data/synthetic_twcs.csv
"""
import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

BRANDS = ["AcmeTelecom", "ShopKart", "SkyAir", "PayQuick", "StreamMax", "PhoneCo"]
ISSUE_TEXT = {
    "billing_refund": ["I was charged twice this month", "still waiting on my refund", "why is my bill so high"],
    "delivery_order": ["my order never arrived", "package shows delivered but nothing here", "where is my parcel"],
    "outage_network": ["internet has been down since morning", "no signal at all today", "wifi keeps dropping"],
    "account_login": ["can't log in to my account", "my account got locked", "password reset not working"],
    "app_device": ["the app keeps crashing after the update", "battery drains since the update", "app bug on checkout"],
}
TONE = {
    "angry": ["This is ridiculous and the worst service ever.", "Absolutely terrible, I am furious.", "Useless. Fix it now!"],
    "neutral": ["Can you help?", "Please advise.", "Any update on this?"],
    "positive": ["Thanks in advance, love the service otherwise!", "Hope you can help, great team usually :)"],
}
ANSWER = ["Sorry about that! Please restart your device and try again. ^{a}",
          "We're sorry for the trouble. A fix is rolling out today, please update the app. ^{a}",
          "Apologies! Your request has been escalated and should be sorted within 24 hours. ^{a}",
          "Sorry to hear this. Please clear the cache and log in again. ^{a}"]
SWITCH = ["Sorry for the trouble! Please DM us your account details so we can look into this.",
          "We want to help. Send us a DM with your order number please.",
          "Please give us a call on 1800 123 456 so we can sort this out.",
          "Sorry! Please chat with us via the live chat on our site."]


def ts(dt: datetime) -> str:
    return dt.strftime("%a %b %d %H:%M:%S +0000 %Y")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=20000)
    ap.add_argument("--effect", type=float, default=0.08, help="true increase in 7-day repeat contact from switching")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="data/synthetic_twcs.csv")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    start = datetime(2017, 10, 1, tzinfo=timezone.utc)
    rows, tid = [], 1
    truth = []

    def thread(cust, brand, at):
        nonlocal tid
        issue = rng.choice(list(ISSUE_TEXT))
        tone = rng.choices(["angry", "neutral", "positive"], [0.35, 0.5, 0.15])[0]
        open_id = tid; tid += 1
        text = f"@{brand} {rng.choice(ISSUE_TEXT[issue])}. {rng.choice(TONE[tone])}"
        # Confounding: angry and account/billing issues get switched more often.
        p_switch = {"angry": 0.55, "neutral": 0.3, "positive": 0.2}[tone] + (0.15 if issue in ("account_login", "billing_refund") else 0)
        switched = rng.random() < p_switch
        frt = rng.expovariate(1 / ({"angry": 40, "neutral": 90, "positive": 120}[tone]))
        b_at = at + timedelta(minutes=frt)
        b_id = tid; tid += 1
        agent = rng.choice(["AB", "MK", "JS", "RT"])
        b_text = f"@{cust} " + (rng.choice(SWITCH) if switched else rng.choice(ANSWER).format(a=agent))
        rows.append([open_id, cust, True, ts(at), text, str(b_id), ""])
        rows.append([b_id, brand, False, ts(b_at), b_text, "", float(open_id)])
        # Customer may reply publicly.
        if not switched and rng.random() < 0.55:
            r_id = tid; tid += 1
            reply = rng.choice(["Thanks, that worked!", "Thank you, sorted now.", "Still not working.", "ok"])
            rows[-1][5] = str(r_id)
            rows.append([r_id, cust, True, ts(b_at + timedelta(minutes=rng.uniform(5, 300))), f"@{brand} {reply}", "", float(b_id)])
        base = {"angry": 0.30, "neutral": 0.14, "positive": 0.08}[tone] + (0.05 if issue == "outage_network" else 0)
        repeat = rng.random() < base + (a.effect if switched else 0)
        truth.append((open_id, switched, repeat))
        return repeat

    for i in range(a.customers):
        cust = str(100000 + i)
        brand = rng.choice(BRANDS)
        at = start + timedelta(minutes=rng.uniform(0, 60 * 24 * 50))
        for _ in range(3):   # at most 3 threads per customer
            if not thread(cust, brand, at):
                break
            at = at + timedelta(days=rng.uniform(0.2, 6.5))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tweet_id", "author_id", "inbound", "created_at", "text", "response_tweet_id", "in_response_to_tweet_id"])
        w.writerows(rows)
    print(f"wrote {len(rows)} tweets, {len(truth)} threads, true effect {a.effect:+.2f} -> {out}")


if __name__ == "__main__":
    main()
