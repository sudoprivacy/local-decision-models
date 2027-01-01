"""Opt-in concurrency rehearsal. No network, service credentials or device access."""

import io
import json
import runpy
import zipfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import Queue
from threading import Barrier, Event

import pytest
from test_mentor_keep_review import packet, roles, vote

from ldm.mentor import keep_overlap as worker
from ldm.mentor import keep_review, native_power, pair_review


def first():
    return {"id": "0" * 32, "text": packet()["text"], "kit": "not-forwarded"}


def start():
    return dict(schema=worker.SCHEMA, id=first()["id"], text=first()["text"])


def bind():
    return dict(schema=worker.SCHEMA, id=first()["id"], query=packet())


def line(data):
    return json.dumps(data).encode() + b"\n"


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(pair_review, "evaluate_complete", lambda text: roles())
    monkeypatch.setattr(native_power, "_blind", lambda text: vote())


def run(*messages):
    source = io.BytesIO(b"".join(line(m) for m in messages))
    sink = io.BytesIO()
    worker.serve(source, sink)
    return [json.loads(r) for r in sink.getvalue().splitlines()]


def test_overlap_starts_both_text_votes_during_first_plan_only(monkeypatch):
    ready = Barrier(3)
    joined = Event()
    inbox = Queue()
    output = Queue()
    sent = []

    class Pipe:
        def readline(self, n):
            return inbox.get(timeout=10)

        def write(self, data):
            output.put(data)

        def flush(self):
            pass

    def submit(data):
        sent.append(deepcopy(data))
        inbox.put(line(data))

    def ask(data):
        joined.set()
        submit(data)
        return json.loads(output.get(timeout=10))

    def judge(text, answer):
        assert text == first()["text"]
        ready.wait(5)
        assert joined.wait(5)
        return answer

    def plan(req):
        if req["id"] == first()["id"]:
            ready.wait(5)
        return req

    monkeypatch.setattr(pair_review, "evaluate_complete", lambda text: judge(text, roles()))
    monkeypatch.setattr(native_power, "_blind", lambda text: judge(text, vote()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(worker.serve, Pipe(), Pipe())
        try:
            with worker.overlap(plan, submit, ask) as (score, review):
                assert score(first()) == first() and sent == [start()]
                frame = packet()
                out = review(frame)
                assert keep_review.checked(frame, out) == ("灯带1", True, "筒灯")
                assert out["pair"]["observed_at"] == frame["observed_at"]
                assert out["pair"]["request_id"] == frame["request_id"]
                assert out["executed"] is out["pair"]["executed"] is False
                second = dict(first(), id="c" * 32)
                assert score(second) == second
                with pytest.raises(ValueError, match="no_pending_turn"):
                    review(frame)
            assert sent == [start(), dict(bind(), query=frame)]
        finally:
            inbox.put(b"")
        task.result(timeout=10)


@pytest.mark.parametrize("fail", [False, True])
def test_discard_even_when_planner_fails(local, fail):
    sent = []

    def ask(finish):
        sent.append(finish)
        return run(*sent)[0]

    def plan(data):
        if fail:
            raise OSError("unavailable")
        return "read"

    try:
        with worker.overlap(plan, sent.append, ask) as (score, _):
            assert score(first()) == "read"
            assert not fail
    except OSError:
        assert fail
    assert sent == [start(), dict(bind(), query=None)]


def test_single_name_does_not_schedule_additional_checks():
    with worker.overlap(lambda x: x, pytest.fail, pytest.fail) as (score, _):
        msg = dict(first(), text="打开筒灯")
        assert score(msg) == msg


@pytest.mark.parametrize("fault", ["extra", "other_id", "nonce", "text", "future", "shape", "cut", "name"])
def test_no_rebinding_across_turns_or_bad_observations(local, fault):
    head, tail = start(), bind()
    if fault == "extra":
        head["plan"] = {}
    if fault == "name":
        head["text"] = "打开筒灯"
    if fault == "other_id":
        tail["id"] = "4" * 32
    if fault == "nonce":
        tail["query"]["request_id"] = head["id"]
    if fault == "text":
        tail["query"]["text"] += "。"
    if fault == "future":
        tail["query"]["observed_at"] = "2100-01-01T12:00:00+00:00"
    if fault == "shape":
        tail["query"]["lamps"]["筒灯"][0] = 0
    rows = [head] if fault == "cut" else [head, tail, start(), bind()]
    assert run(*rows) == [{"error": "unavailable"}]


def test_disagreed_vote_and_malformed_stream_never_give_a_power_goal(local, monkeypatch):
    monkeypatch.setattr(native_power, "_blind", lambda text: dict(target="筒灯", power=True))
    query = bind()
    out = run(start(), query)[0]["review"]
    assert keep_review.checked(query["query"], out) is None
    for bad in (b'{"id":0,"id":0}\n', b"x" * 16385 + b"\n", b"null\n", line(start())[:-1]):
        sink = io.BytesIO()
        worker.serve(io.BytesIO(bad), sink)
        assert json.loads(sink.getvalue()) == {"error": "unavailable"}


@pytest.mark.parametrize("fault", ["reply", "mutation", "previous", "wrong_observation", "missing"])
def test_client_consumes_faults_and_never_retries(local, fault):
    def ask(finish):
        if fault == "previous":
            return run(dict(start(), id="5" * 32), dict(finish, id="5" * 32))[0]
        reply = run(start(), finish)[0]
        if fault == "mutation":
            finish["id"] = "4" * 32
        if fault == "reply":
            reply["review"]["blind"] = None
        if fault == "wrong_observation":
            reply["review"]["pair"]["observed_at"] = "invalid"
            reply["binding"] = native_power._binding([start(), finish, reply["review"]])
        if fault == "missing":
            return {"error": "unavailable"}
        return reply

    job = worker.Review(lambda data: None, ask)
    job.begin(first())
    with pytest.raises(ValueError):
        job(packet())
    with pytest.raises(ValueError, match="no_pending_turn"):
        job(packet())
    with pytest.raises(ValueError, match="duplicate_start"):
        job.begin(first())


def checked_plan():
    plan = dict(
        mode="advice",
        executed=False,
        route="write",
        steps=[dict(device="灯带1", operation="on")],
        preserve=["筒灯"],
    )
    return dict(cloud=False, scheduled=False, scope_batches=0, plan=plan)


def test_after_planning_only_text_leaves_the_coordinator(local):
    answer = checked_plan()
    before = deepcopy(answer)
    sent = []

    def join(finish):
        sent.append(finish)
        return run(*sent)[0]

    with worker.after_plan(first(), answer, sent.append, join) as review:
        assert sent == [start()]
        frame = packet()
        assert keep_review.checked(frame, review(frame)) == ("灯带1", True, "筒灯")
    assert answer == before and len(sent) == 2


@pytest.mark.parametrize(
    "changes",
    [
        dict(route="read"),
        dict(route="mentor"),
        dict(route="stop"),
        dict(preserve=[]),
        dict(preserve=["灯带1"]),
        dict(preserve=["灯带2"]),
        dict(steps=[dict(device="灯带1", operation="brightness", value=30)]),
        dict(steps=[dict(device=n, operation="on") for n in ("灯带1", "筒灯")]),
        dict(executed=True),
    ],
)
def test_unrelated_plans_are_returned_untouched_without_starting_reviews(changes):
    answer = checked_plan()
    answer["plan"].update(changes)
    before = deepcopy(answer)
    with worker.after_plan(first(), answer, pytest.fail, pytest.fail) as review:
        assert review is None
    assert answer == before


def test_invalid_bind_releases_the_pending_turn_and_cannot_be_retried(local):
    sent = []

    def finish(data):
        sent.append(data)
        return run(*sent)[0]

    with worker.after_plan(first(), checked_plan(), sent.append, finish) as review:
        with pytest.raises(ValueError, match="different_turn"):
            review(dict(packet(), text=first()["text"] + "。"))
        with pytest.raises(ValueError, match="no_pending_turn"):
            review(packet())
    assert sent == [start(), dict(bind(), query=None)]


def test_worker_release_only_changes_entry_and_adds_coordinator(tmp_path):
    build = runpy.run_path(str(Path(__file__).parents[1] / "scripts/build_mentor_native.py"))["build"]
    baseline, trial = tmp_path / "serial.pyz", tmp_path / "concurrent.pyz"
    build(baseline, keep_review=True)
    digest = build(trial, overlap_keep_review=True)
    assert digest == build(tmp_path / "repeat.pyz", overlap_keep_review=True)
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "bad.pyz", keep_review=True, overlap_keep_review=True)
    with zipfile.ZipFile(baseline) as old, zipfile.ZipFile(trial) as new:
        assert set(new.namelist()) - set(old.namelist()) == {"mentor/keep_overlap.py"}
        assert all(old.read(k) == new.read(k) for k in old.namelist() if k != "__main__.py")
        assert b"mentor.keep_overlap" in new.read("__main__.py")
