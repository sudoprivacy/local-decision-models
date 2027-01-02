"""Drive a registered 9B over a bounded stdio pipe from the original employee route.

Opt-in isolated test. Neither side can choose the fixture address or supply a
hardware binding. Run with the pinned field interpreter and no real site data.
"""

import importlib
import json
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(field):
    if not __debug__:
        raise RuntimeError("assertions_required")
    sys.path[:0] = [
        str(ROOT / "tests"),
        *(
            str(field / name)
            for name in (
                "src",
                "scripts",
                "plugins",
                "plugins/office-lamp",
                "packaging/office-windows",
                "tests",
            )
        ),
        str(ROOT / "scripts"),
    ]
    ldm = importlib.import_module("ldm")
    if Path(ldm.__file__).resolve().parents[2] != field:
        raise RuntimeError("unexpected_field")
    ldm.__path__.append(str(ROOT / "src/ldm"))
    bench = importlib.import_module("office_room_native")
    service = importlib.import_module("home_base_room_service")
    cases = importlib.import_module("office_registered_cases")
    for directory, modules in (
        (ROOT, (bench, bench.adapter, service, cases)),
        (field, (bench.web, bench.status, bench.turn)),
    ):
        if any(not Path(m.__file__).resolve().is_relative_to(directory) for m in modules):
            raise RuntimeError("unexpected_test_module")
    return bench, service, cases


@contextmanager
def room(bench):
    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        with bench.loopback(patch, Path(tmp), full=True) as site:
            yield site


def exchange(request):
    raw = json.dumps(request, ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(raw) >= 65536:
        raise ValueError("oversized_packet")
    sys.stdout.buffer.write(raw + b"\n")
    sys.stdout.buffer.flush()
    line = sys.stdin.buffer.readline(65537)
    if len(line) > 65536 or not line.endswith(b"\n"):
        raise ValueError("invalid_parent_reply")
    return line


def read_matches(body, node, operation, devices):
    if operation == "inventory":
        return "13 台" in body and all(n.label in body and n.name in body for n in devices)
    if not body.startswith(node.label + " · "):
        return False
    if operation == "lux":
        return body.startswith(f"{node.label} · {node.params['luminance']} 勒克斯（")
    if operation == "motion":
        state = "检测到移动" if node.params["mv"] else "未检测到移动"
        return body.startswith(f"{node.label} · {state}（")
    if node.kind in (7, 13):
        return "背光已关闭" in body and all(f"第 {n} 路触点断开" in body for n in node.channels())
    if node.kind == 3:
        return all(
            k in body
            for k in ('"power": true', '"brightness_percent": 40', '"color_temperature_kelvin": 4000')
        )
    return node.kind == 6 and '"position_percent": 0' in body and '"travel_calibrated": true' in body


def rehearse(field, kit, channel=exchange):
    bench, svc, cases = load(field)
    devices = tuple(cases.equipment())
    catalog = cases.catalog()
    raw = svc.encoded(catalog)
    pin = svc.sha(raw)
    options = dict(registered_names=True, lamp_sets=True, room_options=True)
    texts = list(cases.turns())
    reports = []
    spans = []
    seen = set()

    def employee(site, text):
        ordinal = len(reports)
        assert text == texts[ordinal]
        captured = []
        site.marks.clear()
        start = perf_counter_ns()

        def invoke(messages, *, config):
            assert len(messages) == 2 and config["tags"] == ["nostream"] and not captured
            schema, view = messages[0].content.split("\n", 1)
            assert schema == "residential.room.observation.v6" and messages[1].content == text
            snapshot = json.loads(view)
            assert len(snapshot["devices"]) == 13
            req = svc.packet(kit, pin, text, **options)
            assert req["id"] not in seen
            seen.add(req["id"])
            sent = perf_counter_ns()
            answer = svc.unpack(req, json.loads(channel(req), object_pairs_hook=svc.wire._unique))
            received = perf_counter_ns()
            result = bench.adapter.employee_advice(
                req,
                answer,
                text,
                snapshot,
                source=source,
                catalog_pin=pin,
                kit_pin=kit,
                room=catalog["room"],
                now=datetime.now(UTC),
            )
            captured.append((req, answer, result, sent, received))
            if result is None:
                raise ValueError("not_a_single_employee_action")
            return SimpleNamespace(text=json.dumps(result))

        model = SimpleNamespace(
            invoke=invoke, model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1"
        )
        message = f"synthetic-{ordinal}"
        response = bench.web.route_room(SimpleNamespace(model=model), site.binding, text, message, [])
        body = response.result[0].content
        end = perf_counter_ns()
        assert len(captured) == 1, (ordinal, body[:120])
        req, answer, projected, sent, received = captured[0]
        # Times stay on the employee host. Model output and field credentials
        # never enter the timing record. Independent checks follow the reply.
        marks = [(key, (ts - received) / 1e6) for key, ts in site.marks if received <= ts <= end]
        spans.append(marks)
        if any(k == "set" for k, _ in marks):
            assert [k for k, _ in marks if k != "query"] == [
                "sign",
                "signed",
                "submit",
                "field",
                "set",
                "reply",
            ]
            assert any(k == "query" and ts > dict(marks)["reply"] for k, ts in marks)
        reports.append(
            [
                req,
                answer,
                projected,
                body,
                [(sent - start) / 1e6, (received - sent) / 1e6, (end - received) / 1e6],
            ]
        )
        return body, message

    errors = []
    with TemporaryDirectory() as private:
        source = Path(private) / "catalog.json"
        source.write_bytes(raw)
        assert svc.catalog(source, pin) == catalog
        for j, cycle in enumerate(cases.cycles()):
            with room(bench) as site:
                before = site.query()
                assert len(before) == 13
                changed = cycle.expected(before)
                for step, (text, expected) in enumerate(((cycle.change, changed), (cycle.restore, before))):
                    prior = len(site.packets)
                    body, message = employee(site, text)
                    after = site.query()
                    if len(site.packets) == prior:
                        assert after == (before if not step or prior == 0 else changed)
                        errors.append(["no_change", j, step])
                        continue
                    assert len(site.packets) == len(site.frames) == prior + 1
                    assert after == expected
                    (row,) = (r for r in expected if r["id"] == cycle.node)
                    goal = row["params"][cycle.field]
                    packet = site.packets[-1]
                    assert packet == [dict(id=cycle.node, nt=2, set={cycle.field: goal})]
                    assert type(packet[0]["set"][cycle.field]) is type(goal)
                    receipt = json.loads(body.split("\n\n")[1])
                    assert receipt["executed"] is receipt["gateway_ack"] is True
                    url, data = site.frames[-1]
                    assert url == (
                        "/room-curtain-turn"
                        if cycle.field == "tp"
                        else "/channel-turn"
                        if cycle.field.endswith(("-sp", "-p"))
                        else "/property-turn"
                    )
                    payload = json.loads(data)
                    assert payload["text"] == text and payload["message"] == message
                    assert (payload["actor"], payload["thread"]) == (
                        site.binding["actor"],
                        site.binding["thread"],
                    )
                    code, repeated = site.post(url, data)
                    assert code == 200 and json.loads(repeated) == receipt
                    for change in ({"thread": "other-thread"}, {"text": text + " changed"}):
                        assert site.post(url, json.dumps(dict(payload, **change)))[0] in (400, 403, 409)
                    assert len(site.packets) == len(site.frames) == prior + 1 and site.query() == expected
                if site.query() != before:
                    errors.append(["not_restored", j])
        with room(bench) as site:
            before = site.query()
            for j, (text, node, op) in enumerate(cases.queries()):
                body, _ = employee(site, text)
                if not read_matches(body, node, op, devices):
                    errors.append(["read", j])
                assert not site.packets and not site.frames and site.query() == before
            for j, text in enumerate(cases.exclusions()):
                employee(site, text)
                if reports[-1][2] is not None:
                    errors.append(["accepted", j])
                assert not site.packets and not site.frames and site.query() == before
    assert len(reports) == len(seen) == len(texts)
    return dict(catalog=pin, kit=kit, results=reports, errors=errors, post_model_ms=spans)


if __name__ == "__main__":
    field, kit, output = sys.argv[1:]
    dst = Path(output)
    if dst.resolve().is_relative_to(ROOT) or dst.exists():
        raise ValueError("use_new_private_output")
    result = rehearse(Path(field).resolve(), kit)
    with dst.open("xb") as f:
        f.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
    if result["errors"]:
        raise RuntimeError("one_or_more_failed_cases")
