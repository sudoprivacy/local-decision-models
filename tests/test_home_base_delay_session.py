"""Exercise a single synthetic worker request without a model server or device."""

from pathlib import Path

import pytest
import torch

from ldm.mentor import room_client


@pytest.fixture
def session(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_delay_session

    return home_base_delay_session


PINS = dict(parent="a" * 64, update="b" * 64, catalog="c" * 64, training="d" * 64, weights="e" * 64)


def test_distinct_room_release(session):
    pin = session.release_pin(**PINS)
    assert pin not in PINS.values()
    for key in PINS:
        assert session.release_pin(**(PINS | {key: "f" * 64})) != pin
        with pytest.raises(ValueError):
            session.release_pin(**(PINS | {key: "x" * 64}))


def test_cli_sets_private_mask_before_starting_worker(session, monkeypatch, tmp_path):
    import sys

    import home_base_preview_worker as worker

    calls = []
    argv = ["session", "serve", "--digest", session.release_pin(**PINS)]
    for k, value in PINS.items():
        argv.extend(["--" + k + "-sha256", value])
    for name in ("weights", "model", "bundle", "review-update", "catalog", "directory"):
        argv.extend(["--" + name, str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(session.os, "umask", lambda mask: calls.append(("mask", mask)))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(session.room.wire, "check_owner", lambda *args, **kw: None)
    monkeypatch.setattr(session.room, "catalog", lambda *args: {})
    monkeypatch.setattr(session.room, "_registered_names", lambda *_: None)
    monkeypatch.setattr(session, "_planner", lambda *_: None)
    monkeypatch.setattr(session.room, "handler", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "listen", lambda *a, **kw: calls.append(("listen", kw["requests"])))
    monkeypatch.setattr(torch, "set_num_threads", lambda *_: None)
    session.main()
    assert calls == [("mask", 0o077), ("listen", 100)]
    argv[3] = "9" * 64
    with pytest.raises(SystemExit):
        session.main()
    assert len(calls) == 2


class Head(torch.nn.Module):
    def _readout_positions(self, index, meta, length, device):
        return torch.as_tensor(index), torch.as_tensor(meta["column"])

    def forward(self, hidden, logits, meta):
        return logits


def _fixture(session, margin, *, route="mentor", count=1, kind="灯", unrelated_first=False):
    head = Head()
    events = []
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=11,
        steps=[],
        preserve=[],
        route=route,
        request_binding="b" * 64,
    )
    if route == "write":
        plan["steps"] = [{"device": "射灯", "operation": "off"}]

    def build(call):
        def solve(source, record):
            names = {"射灯": kind, "灯带1": kind}
            state = {
                "用户原话": record["text"],
                "房间": "合成",
                "点名对象": dict(list(names.items())[:count]),
            }
            last = session.freq.review_question(state)["question"]
            rows = [(state, dict(options=["a", "b"])) for _ in range(count + 1)] + [(state, last)]
            if unrelated_first:
                call(rows[:1])
            call(rows)
            call(rows)
            return plan, len(events), ("scope",)

        return solve

    def score(rows):
        events.append("forward")
        n = len(rows)
        meta = dict(
            record_index=list(range(n)), column=[1] * n, n_options=[len(q["options"]) for _, q in rows]
        )
        head(torch.full((n, 3, 4), float(len(events))), torch.zeros(n, 3, 64), meta)
        return [], 3

    def read(x):
        events.append("read")
        torch.testing.assert_close(x, torch.ones(1, 2, 4))
        return margin

    act = session.bind(build, score, head, read, session.release_pin(**PINS))
    return act, events, head, plan


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("margin", [-0.2, 0.0, 0.1])
def test_one_per_turn_no_extra_forward_or_state(session, count, margin):
    act, events, head, original = _fixture(session, margin, count=count)
    text = "等五秒再关射灯" + ("，灯带1保持" if count == 2 else "")
    plan, n, scopes = act(None, {"text": text})
    assert n == 2 and scopes == ("scope",) and events == ["forward", "forward", "read"]
    assert original["route"] == "mentor" and not head._forward_pre_hooks
    if margin > 0:
        assert plan is original
    else:
        assert plan["route"] == "stop" and plan["abstained"] == session.REASON
        assert plan["request_binding"] != original["request_binding"]
        assert "重复" in room_client._body(plan)
    assert not plan["executed"] and not plan["steps"]
    events.clear()
    assert act(None, {"text": "射灯开着吗"})[0] is original
    assert events == ["forward", "forward"]


@pytest.mark.parametrize(
    "opts", [{"route": "write"}, {"route": "stop"}, {"kind": "窗帘"}, {"unrelated_first": True}]
)
def test_no_override_or_later_batch(session, opts):
    act, events, head, original = _fixture(session, -1.0, **opts)
    assert act(None, {"text": "五秒后关射灯"})[0] is original
    assert "read" not in events and not head._forward_pre_hooks


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), True, None])
def test_no_invalid_readout(session, margin):
    act, events, head, _ = _fixture(session, margin)
    with pytest.raises(ValueError, match="frequency_result"):
        act(None, {"text": "等五秒开射灯"})
    assert not head._forward_pre_hooks
