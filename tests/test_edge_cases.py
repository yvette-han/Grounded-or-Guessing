"""Tests for analysis/edge_cases.py. Expected values are worked out by hand."""

import pytest

from analysis.edge_cases import (
    CHECKS, GROUPS, answer_checks, lookback_table, repeat_table, repeats_wrong_calc,
)
from common.numbers import extract_numbers


def test_repeats_wrong_calc_needs_an_earlier_equal_wrong_calc():
    nums = extract_numbers("first 12.5, then 12.5, then -12.5, then 13")
    # only fabricated numbers after an equal wrong_calc count; sign is ignored
    labels = ["wrong_calc", "fabricated", "fabricated", "fabricated"]
    assert repeats_wrong_calc(nums, labels) == [False, True, True, False]
    # a fabricated number before the wrong_calc one doesn't count
    assert repeats_wrong_calc(nums[:2], ["fabricated", "wrong_calc"]) == [False, False]


def test_answer_checks_tolerance_footnote_and_gold():
    report = "sales were 100.5 million ( 2 ) in total"
    report_nums = extract_numbers(report)
    report_texts = [report[n.start:n.end] for n in report_nums]
    text = "about 100 and 100.5 and 2 and 50.2"
    nums = extract_numbers(text)
    labels = ["copied", "copied", "copied", "computed"]
    hits = answer_checks(text, nums, labels, report_nums, report_texts, golds=[100.5, 50], tol=0.01)
    assert CHECKS[0] in hits[0]          # 100 vs 100.5: 0.5% apart, only via the tolerance
    assert CHECKS[0] not in hits[1]      # 100.5 matches exactly
    assert CHECKS[2] in hits[1]          # 100.5 is also the gold answer
    assert CHECKS[1] in hits[2]          # 2 only matches the footnote marker "( 2 )"
    assert CHECKS[3] in hits[3]          # 50.2 vs gold 50: 0.4% apart


def test_answer_checks_constant_and_malformed():
    text = "level 3 of the plan; ratio = 4 / 2; total $1,4151 million"
    nums = extract_numbers(text)
    by_text = {n.text.strip(): k for k, n in enumerate(nums)}
    labels = ["constant"] * len(nums)
    hits = answer_checks(text, nums, labels, [], [], golds=[], tol=0.01)
    assert CHECKS[5] in hits[by_text["3"]]        # no arithmetic nearby
    assert CHECKS[5] not in hits[by_text["4"]]    # "= 4 /" is a calculation
    assert any(CHECKS[6] in h for h in hits)      # "$1,4151" is malformed


def test_lookback_table_pools_by_count():
    bridge = []
    for lab in ["copied", "computed", "question", "constant", "wrong_calc", "fabricated", "all"]:
        bridge.append({"setting": "a", "label": lab, "mean_lookback": "0.1", "n": "1",
                       "ci_low": "0.05", "ci_high": "0.15"})
        bridge.append({"setting": "b", "label": lab, "mean_lookback": "0.4", "n": "3",
                       "ci_low": "0.3", "ci_high": "0.5"})
    rows = lookback_table(bridge, settings=["a", "b"])
    assert rows[0]["label"] == "copied"
    assert rows[0]["pooled"] == pytest.approx((0.1 * 1 + 0.4 * 3) / 4)
    assert rows[0]["n_pooled"] == 4


def test_repeat_table_groups_and_auroc():
    pytest.importorskip("sklearn")
    rows = []
    # (label, line, score, flagged): fabricated line 0 repeats, line 1 doesn't
    for label, line, score, flag, rep in [("fabricated", 0, 0.6, 1, "r1"), ("fabricated", 1, 0.9, 1, "r2"),
                                          ("wrong_calc", 2, 0.7, 1, "r1"), ("copied", 3, 0.1, 0, "r2"),
                                          ("computed", 4, 0.8, 1, "r3")]:
        row = {"setting": "greedy", "row": str(line), "label": label, "report": rep}
        for det in ["lookback", "hf", "lookback_hf", "confidence"]:
            row[det], row[f"{det}_flagged"] = str(score), str(flag)
        rows.append(row)
    repeat = {("greedy", 0): True, ("greedy", 1): False}
    out = [r for r in repeat_table(rows, repeat, n_boot=20) if r["detector"] == "lookback_hf"]
    by_group = {r["group"]: r for r in out}
    assert [r["group"] for r in out] == GROUPS
    assert by_group[GROUPS[0]]["n"] == 1 and by_group[GROUPS[1]]["n"] == 1
    # 0.6 vs negatives 0.1 and 0.8: above one of two -> 0.5; 0.9 above both -> 1.0
    assert by_group[GROUPS[0]]["auroc_vs_copied_computed"] == pytest.approx(0.5)
    assert by_group[GROUPS[1]]["auroc_vs_copied_computed"] == pytest.approx(1.0)
    assert by_group["copied"]["auroc_vs_copied_computed"] == ""
