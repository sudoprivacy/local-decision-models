"""Check aligned identity, scope attribution and aggregate-only replay reports."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_paired_lamp_decisions import audit_suite, compare, verify_row
from evaluate_paired_lamp_turns import score_views


def case(want="+.-", scope=0):
    return {"names": ["左一", "正中", "右一"], "text": "测试原话", "want": want, "scope": scope}


def row(i, left, right, scopes=(0, 0)):
    def answer(scope, plan):
        return [{"probs": [float(v == j) for j in range(n)]}
                for v, n in [(scope, 4)] + [(".+-".index(x), 3) for x in plan]]
    views = score_views(case()["names"], [answer(scopes[0], left), answer(scopes[1], right[::-1])])
    return {"i": i, **views, "ms": 5.1}


def test_errors_count_requests_and_lamp_goals_separately():
    items = [case(), case(), case(), case(None, 2), case(), case(), case(None, 1)]
    decisions = [row(0, "+.-", "+.-"), row(1, "-+.", "-+."), row(2, "+.-", "-.+"),
                 row(3, ".-.", ".-."), row(4, "+.-", "+.-", (0, 2)),
                 row(5, "...", "..."), row(6, "...", "...", (2, 2))]
    result = audit_suite(items, decisions)
    assert result["requests"] == {"exact": 1, "wrong": 1, "miss": 3, "false_positive": 1, "control": 1}
    assert result["lamp_errors"] == {"reversed": 1, "extra": 2, "omitted": 1}
    assert result["misses"] == {"scope": 1, "different_plans": 1, "both_keep": 1}
    assert result["scope"] == {"labeled": 7, "both_correct": 4}


def test_projection_does_not_guess_on_ties():
    r = row(0, "...", "+.-")
    r["views"][0]["members"] = None
    assert audit_suite([case()], [r])["misses"] == {"member_tie": 1}


@pytest.mark.parametrize(("key", "value"), [
    ("i", 1), ("stable", None), ("order_changed", True), ("ms", float("nan")), ("ms", -1),
])
def test_cannot_claim_an_unmatched_or_tampered_receipt(key, value):
    r = row(0, "+.-", "+.-")
    r[key] = value
    with pytest.raises(ValueError):
        verify_row(case(), r, 0)


def test_bad_or_incomplete_member_projection_is_rejected():
    for key, value in (("scope", 1), ("scope", False), ("members", "+."), ("plan", ".+-")):
        r = row(0, "+.-", "+.-")
        r["views"][1][key] = value
        with pytest.raises(ValueError):
            verify_row(case(), r, 0)


def test_comparison_rejects_changed_corpus_and_reports_gains_and_losses():
    corpus = json.dumps({"trial": [case(), case()]}).encode()
    def run(first, second):
        return {"summary": {"corpus": sha256(corpus).hexdigest()},
                "results": {"trial": [row(0, first, first), row(1, second, second)]}}
    before, after = run("...", "+.-"), run("+.-", "-.+")
    report = compare(corpus, before, after)
    assert report["trial"]["changes"] == {"miss_to_exact": 1, "exact_to_wrong": 1}
    assert not any(value in str(report) for value in case()["names"] + [case()["text"]])
    with pytest.raises(ValueError, match="corpus"):
        compare(corpus + b" ", before, after)
    after["results"]["trial"].pop()
    with pytest.raises(ValueError):
        compare(corpus, before, after)
