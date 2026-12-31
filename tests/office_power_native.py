"""Opt-in compatibility suite for the separate Windows power-service release.

Run explicitly in an isolated pytest process as described in docs/home-base-v1.md.
The test-only policy, keys, journal, native command wrapper and TCP loopback
gateway all come from the field release's own lamp_group fixture.
"""

import json
import os
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from http.server import HTTPServer
from pathlib import Path

import pytest

import ldm

FIELD = Path(ldm.__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[1]
REVISION = "7fa1e7d8d5e3ef22a86c0c829a87808f9965b860"


def _check_source():
    def git(*args):
        return subprocess.check_output(["git", "-C", FIELD, *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise RuntimeError("expected_clean_field_checkout")
    if not os.environ.get("LDM_NAMED_FIELD_ARCHIVE"):
        raise RuntimeError("missing_approved_field_archive")


_check_source()
# The field release supplies its own reader and mock. Only the decision modules
# missing from that release come from the main source tree.
ldm.__path__.append(str(ROOT / "src" / "ldm"))
pytest_plugins = ["test_absolute_lamp_field"]
counts = Counter()


def _cases():
    from home_base_lamp_rehearsal import paired_rows
    from home_base_office_power import project

    sources = [
        (os.environ["LDM_REPLAY_" + key], os.environ["LDM_REPLAY_" + key + "_SHA256"])
        for key in ("INPUTS", "PROPOSALS", "REVIEWS")
    ]
    version = os.environ.get("LDM_COUNTED_REVIEW")
    if "LDM_PLACE_PAIR_REVIEW" in os.environ:
        from home_base_catalog_rehearsal import validated_batch
        from home_base_pair_shadow import archive
        from home_base_pair_verdict import digest

        if version is not None or any(k.startswith("LDM_CONFIRMATION_") for k in os.environ):
            raise ValueError("incompatible_review_modes")
        method = os.environ["LDM_PLACE_PAIR_REVIEW"]
        for room, text, plan, review, names in validated_batch(*sources, version=method, place=True):
            # Synthetic correlation only. Never present a stored shadow vote as a field receipt.
            key = digest(["fixture", method, review["request_binding"]])[:32]
            peer = archive(
                text, key, review["question_sha256"], review["raw"], review["elapsed_ms"], version=method
            )
            case = project(room, text, plan, peer["request"], peer["reply"], registered_rooms=names)
            yield case, text, plan["inference_ms"], key
        return
    if any(name.startswith("LDM_CONFIRMATION_") for name in os.environ):
        from hashlib import sha256

        from home_base_confirm_replay import confirmed_cases

        if version is not None:
            raise ValueError("incompatible_review_modes")
        raw = Path(os.environ["LDM_CONFIRMATION_SOURCE"]).read_bytes()
        if sha256(raw).hexdigest() != "d42d657829e02d2d44b93f03a52da88b13273eec117dec26bb6ee89463933e38":
            raise ValueError("unexpected_confirmation_source")
        module = {}
        exec(compile(raw, "home_room_brightness.py", "exec"), module)
        receipts = (os.environ["LDM_CONFIRMATION_SCORES"], os.environ["LDM_CONFIRMATION_SCORES_SHA256"])
        yield from confirmed_cases(
            *sources, receipts, source=module["power_on_questions"], arm=os.environ["LDM_CONFIRMATION_ARM"]
        )
        return
    for room, text, plan, req, reply, names in paired_rows(*sources, counted_review=version):
        case = project(room, text, plan, req, reply, registered_rooms=names, counted_review=version)
        yield case, text, plan["inference_ms"], req["request_id"]


def pytest_generate_tests(metafunc):
    if "record" in metafunc.fixturenames:
        records = list(_cases())
        counts["expected"] = len(records)
        metafunc.parametrize("record", records, ids=[str(i) for i in range(len(records))])


@pytest.fixture(scope="module", autouse=True)
def aggregate():
    yield
    if not counts["failures"] and counts["verified"] == counts["expected"]:
        print(
            json.dumps(
                {
                    "evidence": "offline_native_field_fixture",
                    "physical_commands_sent": 0,
                    "counts": dict(counts),
                },
                sort_keys=True,
            )
        )


def _read(gateway, ids):
    nodes = gateway.reader().query("gateway_get.node")
    lamps = [n for n in nodes if n["pt"] == 3]
    assert len(lamps) == len(ids)
    assert all(n["o"] is True and n["nt"] == 2 and ids[n["n"]] == n["id"] for n in lamps)
    return {n["n"]: [n["params"][k] for k in ("p", "l", "ct")] for n in lamps}


@pytest.fixture(scope="module")
def web_client():
    with _runtime("office_power_web.py") as send:
        yield send


@contextmanager
def _runtime(script):
    args = [
        os.environ["LDM_WEB_PYTHON"],
        "-I",
        "-B",
        str(Path(__file__).with_name(script)),
        os.environ["LDM_PLUGIN_ROOT"],
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as client:
        with ThreadPoolExecutor(max_workers=1) as worker:

            def send(row):
                client.stdin.write(json.dumps(row, ensure_ascii=True).encode() + b"\n")
                client.stdin.flush()
                reply = worker.submit(client.stdout.readline).result(timeout=45)
                if not reply:
                    raise ValueError("fixture_mosswork_client_closed")
                return json.loads(reply)

            try:
                yield send
            finally:
                client.stdin.close()
                try:
                    assert client.wait(timeout=12) == 0
                except subprocess.TimeoutExpired:
                    client.kill()
                    raise


@contextmanager
def _local_service(gateway, legacy, path):
    from site_lamp_status import named_lamps
    from site_lamp_turn import Handler

    assert gateway.address[0] == "127.0.0.1" and legacy.config["environment"] == "fixture"
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        path.write_text(json.dumps(legacy.config, default=str), encoding="utf8")
        server.auth = b"Bearer fixture-replay-only"
        server.config_path = path
        server.environment = "fixture"
        server.stop_directory = None
        server.enrollment = json.loads(path.read_bytes())
        server.call_device = legacy.call
        server.connect_node = lambda binding: gateway.reader()
        server.read_named_lamps = lambda selection: named_lamps(selection, reader=gateway.reader())
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()


def _submit(web, port, handles, text, message, elapsed, goals, observed, *, tally=counts):
    if len(goals) == 1:
        assert observed[goals[0][0]][0] is not goals[0][1]
    rows = web(
        dict(
            port=port,
            message=message,
            text=text,
            goals=goals,
            handles=handles,
            elapsed=elapsed,
            observed=observed,
        )
    )
    for (name, goal), item in zip(goals, rows, strict=True):
        changed = observed[name][0] is not goal
        assert item["environment"] == "fixture"
        assert item.get("target_handle") == handles[name] and item["requested_power"] is goal
        assert item["lamp_name"] == name and item["power_after"] is goal
        assert item["executed"] is changed
        assert item["status"] == ("power_observed" if changed else "already_at_state")
        if changed:
            assert item["gateway_ack"] is True
    tally["verified_replays"] += 1


def test_archived_turn(lamp_group, record, monkeypatch, tmp_path, web_client):
    exercise_power(lamp_group, record, monkeypatch, tmp_path, web_client, counts)


def exercise_power(lamp_group, record, monkeypatch, tmp_path, web_client, counts):
    from test_absolute_lamp_field import __file__ as fixture_file

    counts["failures"] += 1
    assert Path(fixture_file).resolve() == FIELD / "tests" / "test_absolute_lamp_field.py"
    gateway, lamps, payload, _, legacy, _ = lamp_group
    case, text, elapsed, request_id = record
    assert gateway.address[0] == "127.0.0.1"
    assert legacy.config["environment"] == "fixture"
    for node, (name, power, level, color) in zip(lamps, case.before, strict=True):
        node.update(n=name, params=dict(p=power, l=level, ct=color))
    ids = {n["n"]: n["id"] for n in lamps}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    packets = []
    original = gateway.respond

    def capture(query):
        if query["method"] == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
        return original(query)

    monkeypatch.setattr(gateway, "respond", capture)
    before = _read(gateway, ids)
    case.check(before, finished=False)
    if case.members:
        with _local_service(gateway, legacy, tmp_path / "apply.json") as port:
            _submit(web_client, port, handles, text, request_id, elapsed, case.members, before, tally=counts)
    after = _read(gateway, ids)
    case.check(after, finished=True)
    if case.members:
        # The restoration is a separate synthetic fixture operation, not a model vote.
        restore = tuple((name, before[name][0]) for name, _ in case.members)
        with _local_service(gateway, legacy, tmp_path / "restore.json") as port:
            _submit(
                web_client,
                port,
                handles,
                "恢复模拟房间电源",
                request_id + "-restore",
                0,
                restore,
                after,
                tally=counts,
            )
        for batch, target in zip(packets, (after, before), strict=True):
            wanted = {ids[n]: target[n][0] for n in ids if before[n][0] is not after[n][0]}
            assert len(batch) == len(wanted)
            assert all(
                node["nt"] == 2 and set(node["set"]) == {"p"} and node["set"]["p"] is wanted[node["id"]]
                for node in batch
            )
            assert {n["id"] for n in batch} == set(wanted)
    case.check(_read(gateway, ids), finished=False)
    assert gateway.mock_commands_sent == len(packets) == (2 if case.members else 0)
    counts["packets"] += len(packets)
    counts["verified"] += 1
    counts[case.status] += 1
    counts["failures"] -= 1
