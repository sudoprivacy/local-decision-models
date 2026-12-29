"""Full checks on original advice, with invented names and synthetic scores."""

from pathlib import Path

import pytest

from ldm import home_base as h


class Fixed:
    lookup = set("零一二三四五六七八九")

    def __init__(self, scores, revision=False):
        self.scores = scores
        self.revision_only = revision

    def predict(self, rows):
        assert len(rows) == 1
        return [self.scores]


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_channel_review

    return home_base_channel_review


GOAL = h.Decision("write", (("双联", "close:2"),), ("方盒",))
STOP = h.Decision("stop")
FIRST = (0, 1, 0, 0)
SECOND = (0, 0, 1, 0)
ASK = "方盒原样，双联的第2路接通"


def models(role=SECOND, extra=False, revision=(1, 0, 0, 0)):
    return {
        "scope": Fixed(role),
        "revision": Fixed(revision, True),
        "omission": Fixed([(0, 1)] if extra else []),
    }


def sample(m, text=ASK, expected=GOAL, labels=("one", "preserve", "close:2", "named_now")):
    devices = [
        dict(label=n, product_type=k, state={"channel_power": {"1": False, "2": True}})
        for n, k in [("方盒", 7), ("双联", 13)]
    ]
    record = dict(snapshot=dict(devices=devices), room="小屋", registered_rooms=["小屋", "侧厅"], text=text)
    room = m.from_snapshot(record["room"], record["snapshot"])
    batch = m.intent.turn.questions(room, text)
    probs = [[float(c == y) for c in row["codes"]] for row, y in zip(batch, labels, strict=True)]
    trace = m.intent.score_batch(batch, lambda _: (probs, 3), turn_review=True)
    return record, expected, trace


def test_label_free_scope_agreement_still_can_be_wrong(m):
    rows = [sample(m), sample(m, "翻译这句话：" + ASK, STOP)]
    counts = m.audit(rows, models())
    for mode in ("bound", "agreed"):
        assert counts[mode + ".total"]["n"] == 2
        assert counts[mode + ".write"]["fixed"] == 1
        assert counts[mode + ".stop"]["new_write_errors"] == 1
    assert "方盒" not in str(counts) and "plan" not in counts


@pytest.mark.parametrize("role", [FIRST, (0, 0.1, 0.9, 0), (1, 0, 0, 0), (0, 0, 0, 1)])
def test_second_review_must_independently_choose_same_device(m, role):
    counts = m.audit([sample(m)], models(role))
    assert counts["bound.total"]["fixed"] == 1
    assert counts["agreed.total"]["fixed"] == 0


@pytest.mark.parametrize("case", ["missing", "revoked", "cross", "deferred", "held", "wrong_channel"])
def test_other_abstentions_never_recovered(m, case):
    model = models()
    row = sample(m)
    if case == "missing":
        model = models(extra=True)
    elif case == "revoked":
        model = models(role=FIRST, revision=FIRST)
    elif case == "cross":
        row = sample(m, "侧厅的" + ASK)
    elif case == "wrong_channel":
        row = sample(m, ASK.replace("第2路", "第1路"))
    else:
        row = sample(m, labels=("one", "preserve", "close:2", "hold" if case == "held" else "defer"))
    _, alternatives = m._replay(row[0], row[2], model)
    assert all(d.route != "write" for d in alternatives.values())


def test_repeated_or_substituted_questions_fail_closed(m):
    row = sample(m)
    with pytest.raises(ValueError, match="duplicate_channel_case"):
        m.audit([row, row], models())
    row[0]["text"] += "。"
    with pytest.raises(ValueError, match="response_mismatch"):
        m.audit([row], models())
    with pytest.raises(ValueError, match="expected_original_heads"):
        m.audit([row], {})
    with pytest.raises(ValueError, match="empty_channel_review"):
        m.audit([], models())


@pytest.mark.parametrize("role,confirmed", [(SECOND, True), (FIRST, False)])
def test_preview_one_batch_one_plan(m, role, confirmed):
    import home_base_channel_preview as preview

    record, _, trace = sample(m)
    room = preview._input(record)
    calls = []

    def score(pairs):
        calls.append(pairs)
        assert pairs == [(q["state"], q["question"]) for q in m.intent.turn.questions(room, ASK)]
        return [v[1] for v in trace["votes"]], 22

    result = preview.submit(record, score, models(role))
    assert len(calls) == 1 and result["channel_consensus"] is confirmed
    assert set(result) == {"trial", "plan", "channel_consensus"}
    assert m._decision(result["plan"]) == (GOAL if confirmed else STOP)
    assert result["plan"]["request_binding"] == m.intent.turn.binding(room, ASK)


@pytest.mark.parametrize("case", ["instructions", "label", "empty", "foreign", "no_registry"])
def test_preview_rejects_bogus_envelopes_before_scoring(m, case):
    import home_base_channel_preview as preview

    record, *_ = sample(m)
    if case == "instructions":
        record["url"] = "never"
    elif case == "label":
        record["labels"] = []
    elif case == "empty":
        record["registered_rooms"] = []
    elif case == "no_registry":
        del record["registered_rooms"]
    else:
        record["registered_rooms"] = ["其他房间"]
    with pytest.raises(ValueError):
        preview.submit(record, lambda _: pytest.fail("premature model call"), models())


def test_preview_rejects_a_rewritten_operation(m, monkeypatch):
    import home_base_channel_preview as preview

    record, _, trace = sample(m)
    wrong = h.Decision("write", (("双联", "open:2"),), ("方盒",))
    key = m.intent.turn.binding(preview._input(record), ASK)
    monkeypatch.setattr(m, "_replay", lambda *_: (key, dict(agreed=wrong, bound=wrong, base=STOP)))
    with pytest.raises(ValueError, match="unexpected_channel_revision"):
        preview.submit(record, lambda _: ([v[1] for v in trace["votes"]], 7), models())
