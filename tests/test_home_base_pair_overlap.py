"""One-use, exact-prompt, time-limited review overlap tests."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from ldm.mentor import keep_framing, pair_review

RAW = "开一下筒灯，射灯别动"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_endpoints as endpoints
    import home_base_pair_overlap as overlap

    started = Event()
    seen = []

    def complete(prompt, source, schema, limit):
        seen.append((prompt, source, schema, limit))
        started.set()
        assert json.loads(source) == {"登记灯具": list(pair_review.nine_wire.LAMPS), "原话": RAW}
        return json.dumps(
            {
                "涉及设备": ["筒灯", "射灯"],
                "形式": "立即调整",
                "灯带1": "未提及",
                "筒灯": "点亮",
                "灯带2": "未提及",
                "射灯": "照旧",
            }
        )

    with ThreadPoolExecutor(max_workers=1) as pool:

        def start(mutation="", infer=complete):
            def evaluate(data, *, room_name, catalog, complete, score):
                def ask(*params):
                    def use(prompt, text, schema, limit):
                        if mutation == "system":
                            prompt += "!"
                        if mutation == "schema":
                            schema["required"].reverse()
                        if mutation == "text":
                            text += " "
                        if mutation == "limit":
                            limit += 1
                        return complete(prompt, text, schema, limit)

                    return endpoints._translate(use, *params)

                def run():
                    return pair_review._original(data["text"], ask, keep_framing.PROMPT)

                if mutation == "skip":
                    return "unverified"
                if mutation == "twice":
                    run()
                return run()

            return overlap.Overlap(
                pool, SimpleNamespace(evaluate=evaluate, _translate=endpoints._translate), infer, RAW
            )

        yield SimpleNamespace(start=start, seen=seen, started=started, overlap=overlap, pool=pool)


def finish(task, raw=RAW):
    return task.evaluate(
        {"text": raw}, room_name="办公室", catalog=tuple(pair_review.nine_wire.LAMPS), score=None
    )


def test_issue_before_request_but_consume_once(study):
    turn = study.start()
    assert study.started.wait(3)
    assert len(study.seen) == 1
    assert finish(turn) == {
        "涉及设备": ["筒灯", "射灯"],
        "形式": "立即调整",
        "灯带1": "未提及",
        "筒灯": "打开",
        "灯带2": "未提及",
        "射灯": "保持",
    }
    with pytest.raises(ValueError, match="closed_turn"):
        finish(turn)
    assert len(study.seen) == 1


@pytest.mark.parametrize("mutation", ["system", "schema", "text", "limit", "twice", "skip"])
def test_changed_or_missing_review_is_terminal(study, mutation):
    turn = study.start(mutation)
    with pytest.raises(ValueError):
        finish(turn)
    with pytest.raises(ValueError, match="closed_turn"):
        finish(turn)


def test_unused_turn_is_discarded(study):
    turn = study.start()
    turn.discard()
    with pytest.raises(ValueError, match="closed_turn"):
        finish(turn)


def test_new_text_cannot_claim_opinion(study):
    turn = study.start()
    with pytest.raises(ValueError, match="wrong_turn"):
        finish(turn, RAW + "。")
    with pytest.raises(ValueError, match="closed_turn"):
        finish(turn)


def test_timeout_during_generation_cannot_be_used(study, monkeypatch):
    now = [1.0]
    monkeypatch.setattr(study.overlap, "monotonic", lambda: now[0])
    turn = study.start()
    now[0] += 5.01
    with pytest.raises(ValueError, match="wrong_turn"):
        finish(turn)


def test_malformed_early_result_is_not_retried(study):
    attempts = []

    def infer(*args):
        attempts.append(1)
        return "{}"

    turn = study.start(infer=infer)
    with pytest.raises(ValueError):
        finish(turn)
    assert attempts == [1]


@pytest.mark.parametrize("text", ["", "筒灯", "射灯筒灯灯带1", RAW + "<|", RAW + "\n"])
def test_unsupported_text_never_starts(study, text):
    with pytest.raises(ValueError):
        study.overlap.Overlap(study.pool, None, None, text)
