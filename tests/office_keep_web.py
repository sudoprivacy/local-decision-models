"""MossWork runtime worker for offline, isolated comparisons of two reviewer strategies."""

import http.client
import importlib
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from office_power_web import load_web, submit  # noqa: E402


def snapshot(observed, handles):
    return dict(
        observed_at=datetime.now(timezone.utc).isoformat(),
        absolute_lamp_power=True,
        lamp_bindings={
            n: dict(bound=True, **({"target_handle": h} if h else {})) for n, h in handles.items()
        },
        devices=[
            dict(
                label=f"色温灯{i}",
                display_name=n,
                product_type=3,
                online=True,
                demo_lamp=handles[n] is None,
                state=dict(power=p, brightness_percent=b, color_temperature_kelvin=k),
            )
            for i, (n, (p, b, k)) in enumerate(observed.items(), 1)
        ],
    )


def register(web, native, root, initial, *, groups=False):
    key = root / "fixture.key"
    key.write_bytes(b"test-only-scoring-key" * 3)
    reader = root / "reader.key"
    reader.write_bytes(b"fixture-reader")
    policy = dict(
        host="127.0.0.1",
        port=18770,
        service_key="test-service",
        actor="employee",
        thread="room",
        web_score_key_file=str(key),
        room_advice=True,
        room_lamp_control=True,
        room_named_lamp_control=True,
        status=dict(host="127.0.0.1", port=18774, service_key="fixture-reader"),
        property_control=True,
        room_property_receipts=True,
        property_web_score_key_file=str(root / "unused.key"),
        lamp_kelvin_choices={n: [4000] for n in initial["lamp_bindings"]},
        scene_booking={"mentor_model": "fixture"},
        registered_scenes=[
            dict(id="sample", name="下班离场", description="fixture", revision="a" * 64, steps=[])
        ],
    )
    if groups:
        policy["room_batch_control"] = True
    os.environ.update(
        LOCALAPPDATA=str(root), MOSSWORK_HOME=str(root), MOSSWORK_LAMP_BINDING=str(root / "binding.json")
    )
    site = root / "LocalDecisionModels" / "OfficeGateway"
    site.mkdir(parents=True)
    (site / "status.json").write_bytes(
        native.encode(
            dict(
                actor="employee",
                thread="room",
                port=18774,
                product_type=3,
                status_key_file=str(reader),
                gateway_identity="fixture",
                node_id=101,
                room_id=201,
            )
        )
    )
    data = native.encode(policy)
    digest = sha256(data).hexdigest()
    (root / "binding.json").write_bytes(data)
    (root / "office-lamp-identity.txt").write_bytes(b"udp-v1 " + digest.encode())
    (root / "office-lamp-baseline.txt").write_bytes(b"baseline-v1 " + digest.encode())
    targets = {
        d["display_name"]: dict(identity=web.absolute_binding(policy, initial, d)[0], powers=[True, False])
        for d in initial["devices"]
    }
    (root / native.DAILY_FILE).write_bytes(
        native.encode(
            dict(schema=native.DAILY_SCHEMA, mode="review", binding=digest, nonce="a" * 32, targets=targets)
        )
    )
    assert web._baseline_enabled(policy) and native.active_profile(policy, daily=True)["targets"] == targets
    return policy


def run(web, native, row, root, *, resident=None, group_review=None):
    text, message, handles = row["text"], row["message"], row["handles"]
    calls = []
    original_plan = native.plan

    def released_plan(*args, **kwargs):
        proposal = original_plan(*args, **kwargs)
        if proposal and proposal[3]:
            calls.append("study_only")
        return proposal

    def sample(*args, **kwargs):
        if not calls and row.get("intent_first"):
            # Only the text and pinned directory go to the first planner.
            # A signing score always requires a new call after the second read.
            resident.prepare_intent()
        print('{"sample":true}', flush=True)
        current = json.loads(sys.stdin.buffer.readline())
        if group_review is None:
            assert current == row["before"]
        calls.append("sample")
        result = snapshot(current, handles)
        if group_review is not None:
            result["group_lamp_power"] = True
        if resident is not None:
            # Only four lamps are backed by the fixture gateway. Keep the
            # independently supplied non-lamp context in both observations.
            assert all(d["product_type"] in (6, 7, 13, 138) for d in row.get("context_devices", []))
            result["devices"].extend(deepcopy(row.get("context_devices", [])))
        return result

    policy = register(web, native, root, snapshot(row["before"], handles), groups=group_review is not None)

    def score(stage, snap, raw):
        # Rehydrate the pinned model outputs only on the exact synthetic room.
        assert raw == text and native.encode(native.lamps(snap)) == native.encode(row["before"])
        calls.append(stage)
        if resident is not None:
            return resident.score(raw, snap, confirmation=stage == "second")
        plan = row[stage]
        target, action = None, "hold"
        if plan["route"] == "write":
            (step,) = plan["steps"]
            (target,) = (d["label"] for d in snap["devices"] if d["display_name"] == step["device"])
            action = {"on": "turn_on", "off": "turn_off"}[step["operation"]]
        else:
            assert plan["route"] == "stop" and not plan["steps"]
        return dict(
            mode="advice",
            model="home-decision-9b",
            executed=False,
            observed_at=snap["observed_at"],
            inference_ms=plan["inference_ms"],
            target=target,
            action=action,
        )

    def review(model, context, cfg, body):
        req = json.loads(body)
        if resident is not None:
            assert cfg == policy and req["pair_only"] is True
            calls.append("pair")
            return resident.pair(req)
        key = "pair" if req.get("pair_only") is True else "ordinary"
        historical, response = row[key]

        def fixed(q):
            return native.encode({k: v for k, v in q.items() if k not in ("request_id", "observed_at")})

        assert fixed(req) == fixed(historical) and cfg == policy
        calls.append(key)
        # Only the simulated exchange receives a fresh correlation envelope.
        return dict(
            response,
            request_id=req["request_id"],
            observed_at=req["observed_at"],
            binding=sha256(body).hexdigest(),
        )

    def agreement(model, context, cfg, raw, snap, timings, *, exact):
        assert raw == text and cfg == policy and exact is None and calls[-1] == "pair"
        assert native.encode(native.lamps(snap)) == native.encode(row["before"])
        calls.append("blind")
        if resident is not None:
            opinion = resident.agreement(raw, snap)
            if opinion is None:
                return None
            return opinion.target, opinion.power, [opinion.preserve], False
        digest, vote, _ = row["blind"]
        assert sha256(text.encode()).hexdigest() == digest
        (step,) = row["first"]["steps"]
        (keep,) = row["first"]["preserve"]
        name, power = step["device"], {"on": True, "off": False}[step["operation"]]
        goals = row["pair"][1]["evidence"]["goals"]
        if (
            goals != {name: dict(op=step["operation"], value=None), keep: dict(op="preserve", value=None)}
            or not vote
            or vote["target"] != name
            or vote["power"] is not power
        ):
            return None
        return name, power, [keep], False

    model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
    request = SimpleNamespace(
        model=model,
        runtime=SimpleNamespace(control=None),
        state={"messages": [web.HumanMessage(content=text, id=message)]},
    )

    def unexpected(*args):
        raise AssertionError("unexpected_fallback")

    original = http.client.HTTPConnection

    def connection(host, port, *args, **kw):
        assert (host, port) == ("127.0.0.1", 18770)
        return original(host, row["port"], *args, **kw)

    with ExitStack() as stack:

        def replace(obj, key, func):
            stack.enter_context(patch.object(obj, key, func))

        replace(http.client, "HTTPConnection", connection)
        replace(
            web, "runtime_config", lambda request: {"configurable": {"user": "employee", "thread_id": "room"}}
        )
        replace(web, "first_room_read", lambda *args, **kw: (sample(), None))
        replace(web, "read_status", sample)
        replace(web, "score_initial_room", lambda req, snap, raw, vote, **kw: score("first", snap, raw))
        replace(web, "score_room", lambda req, snap, raw, **kw: score("second", snap, raw))
        replace(native, "post", review)
        if row["arm"] == "candidate":
            replace(native, "plan", agreement)
        else:
            replace(native, "plan", released_plan)
        if group_review is not None:
            review_module = importlib.import_module("fixture_web_plugin.lamp_review")
            replace(review_module, "get_config", lambda: {"configurable": {"__pregel_checkpointer": True}})
            replace(review_module, "interrupt", group_review)
        middleware = web.LampTurn()
        reply = middleware.wrap_model_call(request, unexpected).result[0]
        answer = reply.content
        if group_review is not None:
            previous = list(calls)
            second = middleware.wrap_model_call(request, unexpected).result[0]
            assert previous == calls
            return dict(
                calls=calls, summary=answer, duplicate=second.content, metadata=reply.response_metadata
            )
        receipt = json.loads(answer.rsplit("\n\n", 1)[1]) if "\n\n{" in answer else None
        if receipt:
            previous = list(calls)
            replay = middleware.wrap_model_call(request, unexpected).result[0].content
            assert replay == "已处理这条员工消息，原操作已有网关确认及读回。" and calls == previous
        return dict(calls=calls, receipt=receipt, summary=answer.split("\n\n", 1)[0])


def main(runner=run, *, hold_note=False):
    allowed = None

    def local(event, args):
        if event == "socket.sendto" or (event == "socket.connect" and args[1] != allowed):
            raise AssertionError("non_fixture_transport")

    sys.addaudithook(local)
    web = load_web(Path(sys.argv[1]), hold_note=hold_note)
    native = importlib.import_module("fixture_web_plugin.native_review")
    for line in sys.stdin.buffer:
        row = json.loads(line)
        assert 1024 < row["port"] < 65536 and row["port"] not in (18769, 18770, 18774, 18775, 18777)
        allowed = ("127.0.0.1", row["port"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if "goals" in row:
                key = root / "fixture.key"
                key.write_bytes(b"test-only-scoring-key" * 3)
                policy = dict(
                    host="127.0.0.1",
                    port=row["port"],
                    actor="employee",
                    thread="room",
                    service_key="fixture-replay-only",
                    web_score_key_file=str(key),
                )
                answer = submit(web, policy, row)
                assert answer == submit(web, policy, row)
            else:
                answer = runner(web, native, row, root)
        allowed = None
        print(json.dumps(answer, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
