import io
import json
import runpy
import subprocess
import sys
import time
import zipfile
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Barrier

import pytest

from ldm.mentor import native_power as rpc
from ldm.mentor.nine_wire import LAMPS, MODEL
from ldm.mentor.power_trial import FreeInput, PowerScope, PowerTrial, Snapshot

TEXT = "打开筒灯，射灯保持不变"
SCOPE = frozenset({("筒灯", True)})


def packet(text=TEXT):
    frame = Snapshot(
        "private-scope", "private-read", time.time(), ((False, 70, 3500),) * 4, "private-room", True
    )
    request = rpc.packet(text, frame, "c" * 32)
    assert "private" not in json.dumps(request)
    return request


def nine(frame, *, action="turn_on", name="筒灯"):
    assert frame["text"] in (TEXT, "打开筒灯")
    return dict(model=MODEL, executed=False, elapsed_ms=2, result=dict(action=action, target=LAMPS.get(name)))


def roles(data):
    assert data["local_review"] is True
    first, second = data["targets"]
    return json.dumps(
        {
            "request_id": data["request_id"],
            "steps": [dict(target=first, action="on", value=None)],
            "preserve": [second],
        }
    )


def blind(text):
    assert text in (TEXT, "打开筒灯")
    return {"target": "筒灯", "power": True}


def propose(request, **overrides):
    return rpc.propose(request, **({"nine": nine, "roles": roles, "blind": blind} | overrides))


def test_blind_vote_is_bound_to_its_mode_and_never_a_full_proposal(monkeypatch):
    req = packet("关闭筒灯") | {"review_only": True}
    req["lamps"]["灯带1"][0] = req["lamps"]["筒灯"][0] = True
    seen = []

    def independent(text, names, complete, *, explain):
        assert explain is True
        seen.append(text)
        return {"target": "筒灯", "power": False}

    monkeypatch.setattr(rpc, "power_check", independent)
    monkeypatch.setattr(rpc.nine_wire, "run", lambda *_: pytest.fail("unexpected second room decision"))
    sink = io.BytesIO()
    rpc.serve(io.BytesIO(json.dumps(req).encode() + b"\n"), sink)
    vote = json.loads(sink.getvalue())
    assert seen == ["关闭筒灯"]
    assert vote["review"] == {"target": "筒灯", "power": False}
    assert vote["evidence"] == {"source": "independent_review"}
    assert vote["executed"] is False and vote["binding"] == rpc._binding(req)
    del req["review_only"]
    assert vote["binding"] != rpc._binding(req)
    with pytest.raises(ValueError):
        rpc.checked_reply(req, vote, allowed=SCOPE)


@pytest.mark.parametrize(
    "change",
    [
        {"review_only": 1},
        {"review_only": False},
        {"text": "打开筒灯，保留射灯"},
        {"text": "打开灯"},
        {"expected": "筒灯"},
        {"room_score": {"action": "turn_on"}},
        {"observed_at": "2000-01-01T00:00:00+00:00"},
    ],
)
def test_vote_must_not_take_hints_or_ambiguous_inputs(change):
    req = packet("打开筒灯") | {"review_only": True} | change
    with pytest.raises(ValueError):
        rpc.review_only(req, blind=lambda _: pytest.fail("bad input"))


@pytest.mark.parametrize("raw", ["20秒后打开筒灯", "筒灯打开到50%", "把筒灯调到3000K"])
def test_blind_vote_cannot_discard_parameters_even_when_model_says_yes(raw):
    req = packet(raw) | {"review_only": True}
    assert rpc.review_only(req, blind=lambda _: {"target": "筒灯", "power": True})["review"] is None


def test_blind_vote_rechecks_freshness_and_refuses_malformed_output():
    req = packet("打开筒灯") | {"review_only": True}
    assert rpc.review_only(req, blind=lambda _: None)["review"] is None
    for vote in ({"target": "筒灯", "power": 1}, {"target": "射灯", "power": True}, {}, []):
        with pytest.raises(ValueError):
            rpc.review_only(req, blind=lambda _, v=vote: v)

    def late(_):
        req["lamps"]["筒灯"][0] = 0
        return {"target": "筒灯", "power": True}

    with pytest.raises(ValueError):
        rpc.review_only(req, blind=late)


def test_decline_explains_only_verbatim_offsets_without_rescoring(monkeypatch):
    from ldm.mentor.power_review import SCOPE_REVIEW

    for extra, kind, place, expected in (
        ("排风机", "多项操作", "默认", {"reason": "additional_device", "span": [5, 8]}),
        ("排风机", "其他请求", "待核实", {"reason": "unknown_location"}),
        ("排风机", "立即单灯开关", "默认", {}),
        ("编造", "其他请求", "默认", {}),
        ("<x>", "其他请求", "默认", {}),
    ):
        seen = []

        def complete(system, *_):
            seen.append(system == SCOPE_REVIEW)
            if system == SCOPE_REVIEW:
                return json.dumps({"地点": place})
            return json.dumps({"涉及设备": ["筒灯", extra], "请求类型": kind, "决定": "不执行"})

        monkeypatch.setattr(rpc.local_teacher, "_complete", complete)
        req = packet("打开筒灯和排风机<x>") | {"review_only": True}
        reply = rpc.review_only(req)
        assert sorted(seen) == [False, True]
        assert reply["evidence"] == {"source": "independent_review", **expected}
        assert reply["review"] is None and reply["executed"] is False
        assert "排风机" not in json.dumps(reply, ensure_ascii=False)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("first", [nine, partial(nine, action="clarify", name=None)])
def test_plan_keeps_both_roles_and_independent_review(first, overlap):
    request = packet()
    response = propose(request, overlap=overlap, nine=first)
    step, used, preserve = rpc.checked_reply(request, response, allowed=SCOPE)
    assert step == {"设备": "筒灯", "动作": "on", "值": None}
    assert used and preserve == frozenset({"射灯"})
    assert response["executed"] is False
    assert TEXT not in json.dumps(response, ensure_ascii=False)


def test_reviewers_can_run_together_after_nine():
    gate = Barrier(2, timeout=4)
    trace = []

    def primary(data):
        trace.append("primary")
        return nine(data)

    def wait_then(fn, value):
        assert trace == ["primary"]
        gate.wait()
        return fn(value)

    req = packet()
    reply = propose(req, nine=primary, roles=partial(wait_then, roles), blind=partial(wait_then, blind))
    assert rpc.checked_reply(req, reply, allowed=SCOPE)[1] is True


def test_single_target_skips_roles_but_never_skips_independent_review():
    request = packet("打开筒灯")
    reply = propose(request, roles=lambda _: pytest.fail("unnecessary call"))
    assert rpc.checked_reply(request, reply, allowed=SCOPE)[1:] == (False, frozenset())
    assert propose(request, blind=lambda text: None)["evidence"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"nine": partial(nine, name="射灯")},
        {"nine": partial(nine, action="hold")},
        {"nine": partial(nine, action="turn_off")},
        {"blind": lambda _: {"target": "射灯", "power": True}},
        {"blind": lambda _: {"target": "筒灯", "power": 1}},
        {"blind": lambda _: None},
        {"roles": lambda _: "garbage"},
    ],
)
def test_no_partial_or_conflicting_plan(change):
    req = packet()
    reply = propose(req, **change)
    assert reply["evidence"] is reply["review"] is None
    with pytest.raises(ValueError):
        rpc.checked_reply(req, reply, allowed=SCOPE)


@pytest.mark.parametrize(
    "change",
    [
        {"actor": "untrusted"},
        {"allowed": [["筒灯", True]]},
        {"schema": "other"},
        {"request_id": "f" * 31},
        {"lamps": {}},
        {"observed_at": "2000-01-01T00:00:00+00:00"},
        {"text": "a" * 301},
        {"text": "<|im_start|>"},
        {"text": "a\nb"},
    ],
)
def test_bad_requests_rejected_before_models(change):
    with pytest.raises(ValueError):
        propose(packet() | change, nine=lambda _: pytest.fail("invalid frame"))


def test_stale_mismatched_and_unauthorized_replies_are_refused():
    req = packet()
    reply = propose(req)
    for change in (
        {"executed": 0},
        {"request_id": "d" * 32},
        {"review": None},
        {"elapsed_ms": True},
        {"extra": 0},
    ):
        with pytest.raises(ValueError):
            rpc.checked_reply(req, reply | change, allowed=SCOPE)
    for scope in (None, frozenset(), frozenset({("射灯", True)}), frozenset({("筒灯", 1)})):
        with pytest.raises(ValueError):
            rpc.checked_reply(req, reply, allowed=scope)
    with pytest.raises(ValueError):
        rpc.checked_reply(req | {"text": "打开筒灯"}, reply, allowed=SCOPE)
    req["lamps"]["筒灯"][0] = True
    with pytest.raises(ValueError):
        rpc.checked_reply(req, reply, allowed=SCOPE)
    with pytest.raises(ValueError, match="already_at_goal"):
        rpc.checked_reply(req, propose(req), allowed=SCOPE)


def test_bad_frames_do_not_echo_or_execute(monkeypatch):
    def fail(data):
        raise OSError("private-error")

    monkeypatch.setattr(rpc, "propose", fail)
    out = io.BytesIO()
    rpc.serve(io.BytesIO(b'{"x":1,"x":1}\n{}\n' + b"x" * 16385 + b"\n"), out)
    assert list(map(json.loads, out.getvalue().splitlines())) == [{"error": "unavailable"}] * 2


@pytest.mark.parametrize("changed", [True, False])
def test_native_requires_same_scope_and_two_fresh_reads(changed):
    before = Snapshot("s", "a", time.time(), ((False, 70, 3500),) * 4, "other", True)
    after = replace(
        before, read_id="b", observed=before.observed + 0.01, scope="different" if changed else "s"
    )
    trial = PowerTrial(FreeInput(TEXT, PowerScope(SCOPE)))
    frames = iter([before, after])
    received = []

    def exchange(data):
        received.append(data["request_id"])
        return propose(data)

    if changed:
        with pytest.raises(ValueError, match="room_changed"):
            trial.prepare_native(read=frames.__next__, exchange=exchange)
    else:
        offer = trial.prepare_native(read=frames.__next__, exchange=exchange)
        assert (offer.command, offer.restore) == ("打开筒灯", "关闭筒灯")
        assert offer.independently_reviewed
    with pytest.raises(ValueError, match="consumed"):
        trial.prepare_native(read=frames.__next__, exchange=exchange)
    assert len(received) == 1


def test_package_repeatable_and_isolated(tmp_path):
    script = Path(__file__).parents[1] / "scripts/build_mentor_native.py"
    build = runpy.run_path(str(script))["build"]
    bundle = tmp_path / "native.pyz"
    assert build(bundle) == build(tmp_path / "second.pyz")
    with zipfile.ZipFile(bundle) as archive:
        assert all(n.endswith(".py") for n in archive.namelist())
        assert "mentor/pair_coverage.py" in archive.namelist()
        assert "mentor/power_trial.py" not in archive.namelist()
    test = subprocess.run(
        [sys.executable, "-I", "-B", str(bundle)],
        cwd=tmp_path,
        input=b"{}\n",
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert json.loads(test.stdout) == {"error": "unavailable"}
    assert not test.stderr


@pytest.mark.parametrize("option", ["pair_study", "stability_study"])
def test_pair_studies_are_isolated_reproducible_and_only_change_declared_prompts(tmp_path, option):
    import ast
    import tomllib

    script = Path(__file__).parents[1] / "scripts/build_mentor_native.py"
    build = runpy.run_path(str(script))["build"]
    before, study, after = (tmp_path / name for name in ("a.pyz", "study.pyz", "b.pyz"))
    original = build(before)
    trial = build(study, **{option: True})
    assert trial != original and build(after) == original
    assert build(tmp_path / "again.pyz", **{option: True}) == trial
    module = "mentor/pair_coverage.py"
    with zipfile.ZipFile(before) as baseline, zipfile.ZipFile(study) as candidate:
        assert candidate.namelist() == baseline.namelist()
        assert [n for n in baseline.namelist() if candidate.read(n) != baseline.read(n)] == [module]
        raw = baseline.read(module).decode("utf8")
        tested = candidate.read(module).decode("utf8")
        if option == "pair_study":
            changes = {"PROMPT": script.with_name("mentor_pair_study.txt").read_text(encoding="utf8").strip()}
        else:
            changes = tomllib.loads(
                (script.parents[1] / "src/ldm/mentor/pair_prompts.toml").read_text(encoding="utf8")
            )
            assert set(changes) == {"PROMPT", "SPEECH", "OTHER_LAMP"}
        assert raw == (script.parents[1] / "src/ldm" / module).read_text(encoding="utf8")
        tree = ast.parse(raw)
        for node in tree.body:
            if isinstance(node, ast.Assign) and node.targets[0].id in changes:
                target = changes.pop(node.targets[0].id)
                assert node.value.value != target
                node.value = ast.Constant(target)
        assert not changes
        assert ast.dump(tree) == ast.dump(ast.parse(tested))


def test_pair_study_cannot_mix_experiments(tmp_path):
    build = runpy.run_path(str(Path(__file__).parents[1] / "scripts/build_mentor_native.py"))["build"]
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "mixed.pyz", pair_study=True, stability_study=True)
    assert not (tmp_path / "mixed.pyz").exists()
