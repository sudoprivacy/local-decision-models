"""Explicit MossWork plus pinned field integration. No model or real device is contacted."""

import importlib
import json
import os
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest
from office_mixed_native import enroll
from office_power_native import _local_service, _read

# The pinned field harness must extend ldm.__path__ before loading decision modules.
from ldm.mentor import native_power, nine_wire

provider = importlib.import_module("home_base_mixed_provider")
service = provider.service

pytest_plugins = ["test_absolute_lamp_field"]
TEXT = "把射灯亮度改成60%，顺便关掉筒灯"


def planner(tmp_path, value, *, utterance=None, level="射灯", switch="筒灯", operation="off"):
    source = tmp_path / "catalog.json"
    catalog = dict(
        room="办公室",
        registered_rooms=["办公室", "茶室"],
        registered_scenes=[],
        snapshot=dict(
            devices=[
                dict(product_type=3, display_name=n, label=k, state={}) for n, k in nine_wire.LAMPS.items()
            ]
        ),
    )
    source.write_bytes(json.dumps(catalog, ensure_ascii=False).encode())
    pin = service.sha(source.read_bytes())
    kit = "1" * 64

    def ask(text):
        assert text == (utterance or TEXT.replace("60%", f"{value}%"))
        q = service.packet(kit, pin, text, **provider.FLAGS)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            route="write",
            executed=False,
            inference_ms=20,
            request_binding="1" * 64,
            preserve=[switch] if operation == "preserve" else [],
            steps=[dict(device=level, operation="brightness", value=value)],
        )
        if operation != "preserve":
            plan["steps"].append(dict(device=switch, operation=operation))
        a = dict(
            schema=q["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=25,
            batches=1,
            scope_batches=0,
            binding=service.wire.digest([q, plan, 25, 1, 0]),
        )
        return q, a

    return kit, pin, provider.reviewer(source=source, kit_pin=kit, catalog_pin=pin, ask=ask)


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    import sys

    def plugin_modules():
        return [key for key in sys.modules if key == "office-lamp" or key.startswith("office-lamp.")]

    assert not plugin_modules(), "expected a clean process without a loaded employee plugin"
    data = Path(os.environ["LDM_MIXED_PLUGIN_ZIP"]).read_bytes()
    if service.sha(data) != "5f5c18aeb8fadf6f1668032445d630e0acf82bb1e23eda0ea188c6070ce6b620":
        raise ValueError("unexpected_mixed_plugin")
    root = tmp_path_factory.mktemp("release")
    with ZipFile(BytesIO(data)) as bundle:
        assert bundle.testzip() is None and "mixed_lamps.py" in bundle.namelist()
        bundle.extractall(root / "plugins" / "office-lamp")
    try:
        yield root
    finally:
        # Each suite expands its own pinned release. Do not retain the previous package or namespace.
        for key in plugin_modules():
            del sys.modules[key]


def install(root, path, monkeypatch):
    monkeypatch.setenv("MOSSWORK_LAMP_BINDING", str(path))
    monkeypatch.syspath_prepend(str(root / "plugins"))
    web = importlib.import_module("office-lamp.main")
    assert Path(web.__file__).resolve() == (root / "plugins/office-lamp/main.py").resolve()
    return (
        web,
        importlib.import_module("office-lamp.native_review"),
        importlib.import_module("office-lamp.mixed_lamps"),
    )


def archived(initial):
    """Opt-in, immutable prior evaluations. Reuse only the second model's judgment, never old authority."""
    base = Path(os.environ["LDM_MIXED_REPLAY_ROOT"])

    def read(relative, pin):
        source = base / relative
        assert not source.is_symlink() and source.is_file() and source.stat().st_size < 2_000_000
        raw = source.read_bytes()
        assert service.sha(raw) == pin
        return raw

    kit = "5948a890427734e44c157ce08f5e554a924d758407edf05da0c83ff7fccf13ab"
    pin = "dbf5e5510c0a2f644936cbbe730bb6b0ee53be1372bad13c701ce6c0ebb20e10"
    raw = read(
        "homebase982/receipts.private.jsonl",
        "46859f60ec2d42ac272a496006a9d6313e133e8b7eb0cbf331c6de8a9f4c2f06",
    )
    ((_, packet, advice, _),) = [r for r in map(json.loads, raw.splitlines()) if r[1]["text"] == TEXT]
    assert packet["kit"] == service.session_key(kit, pin, **provider.FLAGS)
    assert service.unpack(packet, advice)["plan"]["executed"] is False
    prior = read(
        "homebase232/bracket-old.private.jsonl",
        "42ace98746a0a980f4ae7abe595f5cf86c620d98e488f7beb4bfa1bbc976bf89",
    )
    (record,) = [r for r in map(json.loads, prior.splitlines()) if r["request"]["text"] == TEXT]
    q, a = record["request"], record["reply"]
    assert q["lamps"] == initial
    assert q["pair_only"] is True and a["executed"] is False and a["review"] is None
    assert a["binding"] == native_power._binding(q)
    assert all(a[k] == q[k] for k in ("request_id", "observed_at", "schema"))
    assert a["evidence"]["source"] == "independent_pair"

    def ask(text):
        assert text == packet["text"]
        return packet, advice

    return (
        kit,
        pin,
        provider.reviewer(source=base / "homebase971/site.json", kit_pin=kit, catalog_pin=pin, ask=ask),
        a["evidence"],
    )


def model(name, suffix, letter):
    url = "http://127.0.0.1:18769" + suffix
    return NS(model_name=name, openai_api_base=url, root_client=NS(base_url=url, api_key=letter * 48))


def archive_first(paired):
    """Use the unmodified scene and single-device outputs, including the selected subset."""
    archive = Path(os.environ["LDM_MIXED_REPLAY_ROOT"]) / "homebase1104" / "first2.private.jsonl"
    data = archive.read_bytes()
    assert service.sha(data) == "51c3e80f3b1d87dfe374f5cadf52cab2f8cc81dba31a494b9594e240dd73db1f"
    (row,) = [r for r in map(json.loads, data.splitlines()) if r["paired"] is paired]
    assert row["words"] == TEXT and row["decision"]["observed_at"] == row["observed"]["observed_at"]
    return row


def room_model(text, paired, value, frames, archived_vote=None, *, measured=None):
    """Stub only the inference transport. Call the released scene/room serializers and parsers."""
    client = model("home-decision-9b", "/v1", "n")
    turn = None

    def invoke(messages, config):
        nonlocal turn
        assert [m.type for m in messages] == ["system", "human"] and messages[1].content == text
        prefix, raw = messages[0].content.split("\n", 1)
        data = json.loads(raw)
        token = data.pop("office_turn", None)
        assert bool(token) is paired
        frames.append(prefix)
        defaults = dict(mode="advice", executed=False, model="home-decision-9b")
        if prefix == "residential.scene.catalog.v1":
            turn = token
            if measured is not None:
                vote = measured.score("scene.catalog", json.loads(raw), text)
            elif archived_vote:
                assert data == archived_vote["catalog"]
                vote = archived_vote["vote"]
            else:
                vote = dict(
                    defaults, action="delegate", revision=data["revision"], scene_id=None, inference_ms=11
                )
        else:
            assert prefix == "residential.room.lamp_goals.v1" and token == turn
            assert data["brightness_request"] == nine_wire.synthetic_room(text)["brightness_request"]
            if not getattr(measured, "matrix", False):
                assert data["brightness_request"]["amounts"] == [dict(literal=f"{value}%", value=value)]
            observed = data["observed_at"]
            if measured is not None:
                vote = measured.score("room.lamp_goals", json.loads(raw), text)
            elif archived_vote:
                # The replay takes place on a fresh synthetic read; do not reuse an old timestamp.
                before = archived_vote["observed"]
                for item in data["devices"]:
                    item.pop("demo_lamp", None)
                assert dict(data, observed_at=before["observed_at"]) == before
                vote = dict(archived_vote["decision"], observed_at=observed)
            else:
                vote = dict(
                    defaults, action="clarify", target="clarify", inference_ms=55, observed_at=observed
                )
        return NS(text=json.dumps(vote))

    client.invoke = invoke
    return client


def review_pipe(monkeypatch, text, opinion, review, posts, field_port, fault, *, measured=None):
    """Run native.post including its headers, without opening a model socket."""
    import http.client

    from ldm.mentor import pair_review

    def evaluate(raw):
        assert raw == text
        return opinion

    if measured is None:
        monkeypatch.setattr(pair_review, "evaluate_complete", evaluate)
    connection = http.client.HTTPConnection

    class FixturePipe:
        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/booking/v1/review-power")
            assert headers["Authorization"] == "Bearer " + "t" * 48
            assert headers["X-Decision-Authorization"] == "Bearer " + "n" * 48
            q = json.loads(body)
            assert q["text"] == text
            posts.append("pair" if q.get("pair_only") is True else "plan")
            if measured is not None:
                self.data = json.dumps(measured.review(q)).encode()
                return
            out = BytesIO()
            provider.office_preview.serve(BytesIO(body + b"\n"), out, mixed=review)
            self.data = out.getvalue()

        def getresponse(self):
            return NS(status=200, read=lambda n: self.data[:n])

        def close(self):
            pass

    replies = []

    class FieldClient(connection):
        def getresponse(self):
            response = super().getresponse()
            replies.append(response.status)
            if (fault, len(replies)) in (("lost_first", 1), ("lost_second", 2)):
                # The field already acted. Close before the client can see its receipt.
                response.close()
                raise TimeoutError("simulated lost response")
            return response

    def connect(host, port, *args, **kwargs):
        assert host == "127.0.0.1"
        assert port in (18769, 18770) and field_port not in (18769, 18770)
        return FixturePipe() if port == 18769 else FieldClient(host, field_port, *args, **kwargs)

    monkeypatch.setattr(http.client, "HTTPConnection", connect)

    def get_model(name, max_retries):
        assert name == "fixture" and max_retries == 0
        return model("scene-mentor", "/booking/v1", "t")

    return NS(model_factory=NS(get_chat_model=get_model))


@pytest.mark.parametrize(
    "mode",
    ["review", "preview", "refusal", "lost_first", "lost_second"]
    + (["archive", "archive_paired"] if "LDM_MIXED_REPLAY_ROOT" in os.environ else []),
)
def test_employee_pair(lamp_group, monkeypatch, tmp_path, mode, candidate):
    exercise(lamp_group, monkeypatch, tmp_path, mode, candidate)


@pytest.mark.parametrize(
    "other,operation,third",
    [
        ("灯带1", "on", False),
        ("灯带1", "on", True),
        ("灯带1", "preserve", False),
        ("射灯", "preserve", False),
    ],
)
@pytest.mark.parametrize("action", ["dim", "clarify"])
def test_matrix_requires_the_whole_request(
    lamp_group, monkeypatch, tmp_path, candidate, other, operation, third, action
):
    """Same partial room vote in both cases. No partial dimming on a wider request."""
    from office_mixed_probe_native import measure

    keep = operation == "preserve"
    text = (
        (other + "保持原样" if keep else "打开灯带1")
        + "，筒灯亮度调到43%"
        + ("，射灯保持原样" if third else "")
    )
    kit, pin, review = planner(tmp_path, 43, utterance=text, level="筒灯", switch=other, operation=operation)

    def exchange(name, body):
        header = dict(mode="advice", model=nine_wire.MODEL, executed=False, inference_ms=31)
        if name == "scene.catalog":
            return dict(header, action="delegate", scene_id=None, revision=body[0]["revision"])
        if name == "room.lamp_goals":
            if action == "clarify":
                return dict(
                    header, target=nine_wire.LAMPS["筒灯"], action=action, observed_at=body[0]["observed_at"]
                )
            return dict(
                header,
                target=nine_wire.LAMPS["筒灯"],
                action="dim",
                observed_at=body[0]["observed_at"],
                room_brightness=dict(mode="set", before=85, literal="43%", amount=43, goal=43),
            )
        assert not third and body["text"] == text
        if name == "plan":
            return review(body)
        assert name == "pair"
        return native_power._pair_opinion(
            body,
            lambda _: dict(
                source="independent_pair",
                goals={"筒灯": dict(op="bright", value=43), other: dict(op=operation, value=None)},
            ),
        )

    outcome = measure(
        0,
        exchange,
        kit,
        pin,
        lamp_group,
        monkeypatch,
        tmp_path,
        candidate,
        synthetic=(text, None if third else ("筒灯", 43, other, "preserve" if keep else True)),
    )
    assert outcome["commands"] == outcome["restore_commands"] == (0 if third else 1 if keep else 2)
    assert outcome["posts"] == ([] if third else ["pair", "plan"])
    if third:
        if action == "dim":
            assert "当前方案只覆盖一台设备" in outcome["answer"]
        assert outcome["answer"].strip() and not outcome["booking_handoff"]
        assert outcome["before"] == outcome["after"]
    else:
        assert outcome["after"][other] == (outcome["before"][other] if keep else [True, 85, 4000])
        assert outcome["after"]["筒灯"] == [True, 43, 4000]


def employee_fixture(
    monkeypatch,
    tmp_path,
    web,
    native,
    mix,
    path,
    gateway,
    ids,
    handles,
    legacy,
    *,
    paired=False,
    measured=None,
    opposed=False,
):
    """Install temporary employee bindings and read four loopback lamps, never a physical room."""
    assert gateway.address[0] == "127.0.0.1" and legacy.config["environment"] == "fixture"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))

    def sample(*args, **kwargs):
        observed = _read(gateway, ids)
        bindings = {
            n: dict(bound=True, **({"target_handle": h} if h is not None else {})) for n, h in handles.items()
        }
        snapshot = dict(
            absolute_lamp_power=True,
            observed_at=datetime.now(UTC).isoformat(),
            lamp_bindings=bindings,
            devices=[
                dict(
                    label=nine_wire.LAMPS[n],
                    display_name=n,
                    **({"demo_lamp": True} if handles[n] is None else {}),
                    online=True,
                    product_type=3,
                    state=dict(power=p, brightness_percent=b, color_temperature_kelvin=k),
                )
                for n, (p, b, k) in observed.items()
            ],
        )

        if opposed:
            snapshot.update(group_lamp_power=True, group_lamp_member_goals=True)
        if measured is not None:
            snapshot["devices"] = measured.with_context(snapshot["devices"])
        return snapshot

    monkeypatch.setattr(web, "read_status", sample)
    monkeypatch.setattr(web, "device_progress", lambda *a: None)
    policy = dict(
        host="127.0.0.1",
        port=18770,
        actor="employee",
        thread="room",
        service_key="test-service" if opposed else "fixture-replay-only",
        status=dict(host="127.0.0.1", port=18774, service_key="fixture-status"),
        web_score_key_file=str(legacy.config["web_score_key_file"]),
        room_lamp_control=True,
        room_named_lamp_control=True,
        room_batch_control=True,
        room_advice=True,
        scene_booking=dict(mentor_model="fixture"),
        registered_scenes=[
            dict(
                id="after_work",
                name="下班离场",
                description="关闭灯光并将窗帘调整到离场位置",
                steps=[],
                revision="a" * 64,
            )
        ],
        lamp_kelvin_choices={label: [2700, 4000] for label in nine_wire.LAMPS.values()},
    )
    policy.update(
        property_web_score_key_file=str(legacy.config["property_web_score_key_file"]),
        property_policy_sha256=legacy.config["property_policy_sha256"],
        room_property_receipts=True,
        property_control=True,
    )
    path.write_bytes(native.encode(policy))
    digest = service.sha(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode())
    for suffix, mode_token in (
        ("identity", "udp-v1"),
        ("baseline", "baseline-v1"),
        ("group-baseline", "group-baseline-v1"),
    ):
        path.with_name("office-lamp-" + suffix + ".txt").write_bytes((mode_token + " " + digest).encode())
    if paired:
        path.with_name("office-lamp-history-read.txt").write_bytes(("paired-v1 " + digest).encode())
    assert web._baseline_enabled(policy, group=True) and web._baseline_enabled(policy)
    status = tmp_path / "LocalDecisionModels" / "OfficeGateway" / "status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    key = tmp_path / "status.key"
    key.write_text("fixture-status")
    status.write_text(
        json.dumps(
            dict(
                actor=policy["actor"],
                thread=policy["thread"],
                port=18774,
                product_type=3,
                status_key_file=str(key),
                gateway_identity="synthetic",
                room_id=201,
                node_id=ids["灯带1"],
            )
        )
    )
    original = _read(gateway, ids)
    base = sample()
    daily = dict(
        schema=native.DAILY_SCHEMA,
        binding=mix.digest(policy),
        mode="review",
        nonce="b" * 32,
        targets={
            r["display_name"]: dict(identity=web.absolute_binding(policy, base, r)[0], powers=[True, False])
            for r in base["devices"]
            if r["product_type"] == 3
        },
    )
    assert set(daily["targets"]) == set(nine_wire.LAMPS)
    path.with_name(native.DAILY_FILE).write_bytes(native.encode(daily))
    return policy, daily, original, sample


def exercise(lamp_group, monkeypatch, tmp_path, mode, candidate, *, measured=None):
    """Use the same isolated field fixture for replay and the separately supplied model probe."""
    assert (measured is not None) == (mode == "measured")
    gateway, lamps, payload, _, legacy, _ = lamp_group
    assert gateway.address[0] == "127.0.0.1" and legacy.config["environment"] == "fixture"
    for node, name in zip(lamps, nine_wire.LAMPS, strict=True):
        node.update(n=name, params=dict(p=name in ("射灯", "筒灯"), l=85, ct=4000))
    ids = {n["n"]: n["id"] for n in lamps}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    # Use the same synthetic enrollment across the entire contrast set.
    # The simulated room cannot infer a target or value from the expected answer.
    matrix = getattr(measured, "matrix", False)
    levels = ("射灯", "筒灯") if matrix else ("射灯",)
    allowed = [v for v in range(1, 101) if v != 85] if matrix else [60]
    changes = [NS(wire="l", name=n, old=85, goal=v) for n in levels for v in allowed]
    enroll(legacy.config, tmp_path, monkeypatch, ids, changes)
    path = tmp_path / "office-lamp-binding.json"
    web, native, mix = install(candidate, path, monkeypatch)
    value = 55 if mode == "refusal" else 60
    text = TEXT.replace("60%", f"{value}%")
    paired = mode == "archive_paired"
    if measured is not None:
        text, paired = measured.text, measured.paired
        kit, pin, review, opinion = measured.kit, measured.catalog, None, None
    elif mode.startswith("archive"):
        kit, pin, review, opinion = archived(_read(gateway, ids))
    else:
        kit, pin, review = planner(tmp_path, value)
        opinion = dict(
            source="independent_pair",
            goals={"射灯": dict(op="bright", value=value), "筒灯": dict(op="off", value=None)},
        )
    posts = []

    policy, daily, original, sample = employee_fixture(
        monkeypatch,
        tmp_path,
        web,
        native,
        mix,
        path,
        gateway,
        ids,
        handles,
        legacy,
        paired=paired,
        measured=measured,
    )
    with _local_service(gateway, legacy, tmp_path / "handler.json") as port:
        context = review_pipe(monkeypatch, text, opinion, review, posts, port, mode, measured=measured)
        cfg = dict(
            schema=mix.WHOLE_SCHEMA if matrix else mix.SCHEMA,
            daily=mix.digest(daily),
            mode="preview" if mode == "preview" else "review",
            kit=kit,
            catalog=pin,
            pairs=[
                dict(brightness=n, values=allowed, **{role: s})
                for n in levels
                for s in nine_wire.LAMPS
                if n != s
                for role in ("power", "preserve")
            ]
            if matrix
            else [dict(brightness="射灯", power="筒灯", values=[55, 60])],
        )
        path.with_name(mix.FILE).write_bytes(native.encode(cfg))
        for function, response in (
            ("current_room_history", ({}, None)),
            ("_schedule_identity", None),
        ):
            monkeypatch.setattr(web, function, lambda *args, _result=response, **kwargs: _result)

        frames = []

        def submit(key="test-user-1"):
            archived_vote = archive_first(paired) if not frames and mode.startswith("archive") else None
            client = room_model(text, paired, value, frames, archived_vote, measured=measured)
            request = NS(model=client, runtime=NS(control=None))
            result = web._route_room(
                request, policy, text, key, [], True, {}, {}, time.perf_counter(), context
            )
            if measured is not None and isinstance(result, web.office_booking.BookingTurn):
                assert result.raw == text and result.message_id == key and result.delegated_revision
                # Stop at the real handoff. Do not emulate the scheduler or claim a booking.
                measured.booking_handoff = True
                return ""
            if measured is None:
                assert frames[-2:] == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
            return result.result[0].content

        started = time.monotonic_ns()
        answer = submit()
        if measured is not None:
            elapsed = (time.monotonic_ns() - started) // 1_000_000
            outcome = dict(
                elapsed_ms=elapsed,
                frames=frames,
                posts=posts,
                answer=answer,
                booking_handoff=measured.booking_handoff,
                commands=gateway.mock_commands_sent,
                before=original,
                after=_read(gateway, ids),
            )
            if not gateway.mock_commands_sent:
                assert outcome["after"] == original and "模拟网关确认" not in answer
                return outcome | dict(restored=True, restore_commands=0)
            assert measured.allow_changes
            assert gateway.mock_commands_sent == (1 if matrix and measured.expected[3] == "preserve" else 2)
        assert posts == ["pair", "plan"], answer
        if mode in ("preview", "refusal"):
            assert ("组合预览通过" if mode == "preview" else "尚未全部核实") in answer
            assert _read(gateway, ids) == original and gateway.mock_commands_sent == 0
            return
        keep = matrix and measured.expected[3] == "preserve"
        count = 1 if mode == "lost_first" or keep else 2
        if mode.startswith("lost"):
            assert "尚未全部核实" in answer and ("射灯已确认并读回" in answer) == (count == 2)
            assert "上一次组合操作尚未核清" in submit("test-user-2")
        else:
            assert f"模拟网关确认 {count} 项变化" in answer
        level, goal, switch, power = ("射灯", 60, "筒灯", False)
        if matrix:
            level, goal, switch, power = measured.expected
            assert level in levels and goal in allowed and switch != level
            if keep:
                assert f"{switch}保持不变" in answer
            else:
                assert type(power) is bool and original[switch][0] is not power
        previous = original[switch][0]
        assert _read(gateway, ids) == original | {
            level: [True, goal, 4000],
            switch: [previous if count == 1 else power, 85, 4000],
        }
        if measured is None:
            assert "没有重复" in submit() and gateway.mock_commands_sent == count
        # Restore through the same signed property and power clients.
        for field, name, target, raw in (
            ("power", switch, previous, ("打开" if previous else "关闭") + switch),
            ("brightness_percent", level, 85, f"{level}亮度调到85%"),
        ):
            snap = sample()
            row = next(r for r in snap["devices"] if r["display_name"] == name)
            if row["state"][field] == target:
                continue
            env = mix._emit(
                web,
                NS(),
                policy,
                [],
                "restore-" + field,
                raw,
                snap,
                row,
                field,
                target,
                daily["targets"][name]["identity"],
                13,
                {},
            )
            assert env == "fixture"
        assert gateway.mock_commands_sent == 2 * count and _read(gateway, ids) == original
        if measured is not None:
            return outcome | dict(restored=True, restore_commands=count)
