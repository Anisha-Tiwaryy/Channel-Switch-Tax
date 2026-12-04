import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cst.analysis import channel_switch_effect, validate_metric
from cst.features import add_repeat_contact, conversation_table
from cst.tagging import has_signoff, issue_type, switch_type, template_flags
from cst.threads import build_threads, load_twcs

ROOT = Path(__file__).resolve().parents[1]
CSV = """tweet_id,author_id,inbound,created_at,text,response_tweet_id,in_response_to_tweet_id
1,115712,True,Tue Oct 31 22:10:47 +0000 2017,@sprintcare my internet is down again,2,
2,sprintcare,False,Tue Oct 31 22:15:47 +0000 2017,@115712 Please send us a DM with your account number.,3,1
3,115712,True,Tue Oct 31 22:20:00 +0000 2017,@sprintcare done thanks,,2
4,200001,True,Wed Nov 01 10:00:00 +0000 2017,@AppleSupport my iphone battery dies fast,"5,6",
5,AppleSupport,False,Wed Nov 01 10:30:00 +0000 2017,@200001 Try updating to iOS 11.1. ^JK,,4
6,999999,True,Wed Nov 01 10:31:00 +0000 2017,@200001 same here lol,,4
7,300001,True,Wed Nov 01 11:00:00 +0000 2017,@AppleSupport reply to a deleted tweet,,123456
8,400001,True,Wed Nov 01 12:00:00 +0000 2017,@Delta @AmericanAir both lost my bag,"9,10",
9,Delta,False,Wed Nov 01 12:05:00 +0000 2017,@400001 sorry!,,8
10,AmericanAir,False,Wed Nov 01 12:06:00 +0000 2017,@400001 sorry too!,,8
"""


def tiny():
    return load_twcs(io.StringIO(CSV))


def test_thread_rebuild_keeps_valid_single_brand_threads():
    t = build_threads(tiny())
    assert set(t["thread_id"]) == {1, 4}                   # orphan (7) and two-brand thread (8) dropped
    assert list(t[t.thread_id == 1]["role"]) == ["customer", "brand", "customer"]
    assert 6 not in set(t["tweet_id"])                     # third-party chimer-in removed
    assert t[t.thread_id == 4]["brand"].iloc[0] == "AppleSupport"


def test_deep_reply_chains_resolve_to_root():
    rows = ["tweet_id,author_id,inbound,created_at,text,response_tweet_id,in_response_to_tweet_id",
            "1,5,True,Tue Oct 31 22:10:47 +0000 2017,@Brand help,2,"]
    for i in range(2, 80):   # 79-message back-and-forth
        who, inbound = ("Brand", False) if i % 2 == 0 else ("5", True)
        rows.append(f"{i},{who},{inbound},Tue Oct 31 22:{10 + i // 60:02d}:{i % 60:02d} +0000 2017,msg {i},{i + 1},{i - 1}")
    t = build_threads(load_twcs(io.StringIO("\n".join(rows))))
    assert t["thread_id"].nunique() == 1 and len(t) == 79


@pytest.mark.parametrize("text,kind", [
    ("Please send us a DM with your details", "dm"), ("Can you DM us your order number?", "dm"),
    ("Give us a call at 1-800-555", "phone"), ("Please chat with us at the link", "web_chat_email"),
    ("Email us at help@x.com", "web_chat_email"), ("Try restarting your phone ^AB", None),
    ("Sorry about the delay, it ships today", None),
])
def test_switch_tagging(text, kind):
    assert switch_type(text) == kind


def test_issue_and_signoff():
    assert issue_type("I was charged twice") == "billing_refund"
    assert issue_type("my flight got delayed") == "travel"
    assert has_signoff("Try again please ^JK") and has_signoff("We can help -AB") and not has_signoff("thanks!")


def test_template_detection_ignores_handles_numbers_and_signoffs():
    rows = [{"brand": "B", "text": f"@{i} Sorry! Please DM us order {i}. ^A{chr(65 + i % 5)}"} for i in range(25)]
    rows.append({"brand": "B", "text": "@1 Your refund went out today, check your card."})
    flags = template_flags(pd.DataFrame(rows), min_uses=20)
    assert flags.iloc[:25].all() and not flags.iloc[25]


def test_repeat_contact_window_and_censoring():
    conv = pd.DataFrame({
        "customer_id": ["a", "a", "a", "b", "c"], "brand": ["X", "X", "X", "X", "Y"],
        "opened_at": pd.to_datetime(["2017-10-01", "2017-10-05", "2017-10-20", "2017-10-02", "2017-10-28"], utc=True)})
    r = add_repeat_contact(conv)
    assert list(r["repeat_7d"]) == [True, False, False, False, False]      # 4 days yes, 15 days no
    assert list(r["repeat_observable"]) == [True, True, True, True, False]  # last week censored


def test_conversation_outcomes_on_tiny_file():
    c = conversation_table(build_threads(tiny()), template_min_uses=2).set_index("thread_id")
    assert c.loc[1, "switched"] and c.loc[1, "switch_type"] == "dm"
    assert c.loc[1, "first_response_min"] == 5 and not c.loc[1, "went_quiet"]
    assert bool(c.loc[1, "resolved_public"])                               # "done thanks"
    assert not c.loc[4, "switched"] and c.loc[4, "went_quiet"]


@pytest.fixture(scope="module")
def synthetic_conv(tmp_path_factory):
    out = tmp_path_factory.mktemp("d") / "syn.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_twcs.py"), "--customers", "12000",
                    "--effect", "0.08", "--out", str(out)], check=True, capture_output=True)
    return conversation_table(build_threads(load_twcs(str(out))))


def test_matching_recovers_planted_effect_and_naive_is_biased(synthetic_conv):
    r = channel_switch_effect(synthetic_conv, n_boot=200)
    est = r["matched"]["repeat_7d"]
    assert abs(est["att"] - 0.08) < 0.03                         # recovers the truth
    assert est["ci95"][0] < 0.08 < est["ci95"][1]                # and the CI covers it
    assert r["naive"]["difference"] - 0.08 > 0.02                # naive overstates it (confounding)
    assert r["matched"]["max_abs_smd_after"] < 0.1 < r["matched"]["max_abs_smd_before"]


def test_null_effect_is_not_invented(tmp_path):
    out = tmp_path / "null.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_twcs.py"), "--customers", "12000",
                    "--effect", "0.0", "--out", str(out)], check=True, capture_output=True)
    r = channel_switch_effect(conversation_table(build_threads(load_twcs(str(out)))), n_boot=200)
    lo, hi = r["matched"]["repeat_7d"]["ci95"]
    assert lo < 0 < hi and r["naive"]["difference"] > 0.02       # naive invents harm; matching doesn't


def test_metric_validation_math():
    lab = pd.DataFrame({"resolved_public": [1, 1, 0, 0, 1], "human_resolved": [1, 0, 1, 0, np.nan]})
    v = validate_metric(lab)
    assert v["labelled"] == 4 and v["precision"] == 0.5 and v["recall"] == 0.5 and v["agreement"] == 0.5


def test_end_to_end_run_writes_all_outputs(tmp_path):
    data = tmp_path / "syn.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_twcs.py"), "--customers", "6000",
                    "--out", str(data)], check=True, capture_output=True)
    from cst.run import main
    res = main(["--twcs", str(data), "--out", str(tmp_path / "o"), "--boot", "100"])
    for f in ("results.json", "report.md", "charts/switch_effect.png", "tableau/conversations.csv",
              "labels/to_label.csv"):
        assert (tmp_path / "o" / f).exists(), f
    assert len(pd.read_csv(tmp_path / "o" / "labels/to_label.csv")) == 200
    assert res["channel_switch"]["matched"]["repeat_7d"]["pairs"] > 1000
