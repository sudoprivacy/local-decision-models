"""Frozen weight, per-position veto and request boundary tests for the local room worker."""

from types import SimpleNamespace

import home_base_omission_update as update
import home_base_registered_release as app
import home_base_span_continue as extend
import home_base_span_replay as archive
import pytest
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as h

spans = update.spans
ROOM = h.Room("测试区", (h.Device("花灯", "lamp"),))


def files(folder, first, second):
    folder.mkdir()
    data = []
    for i, model in enumerate((first, second)):
        chars = tuple(sorted(model.lookup))
        design = str(i + 1) * 64
        raw = archive.serialize(model, design=design, chars=chars)
        (folder / f"{i}.safetensors").write_bytes(raw)
        data.append([sha(raw), design, chars])
    manifest = encoded(data)
    (folder / "manifest.json").write_bytes(manifest)
    return folder, sha(manifest)


@pytest.fixture
def weights():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(4)
        parent = spans.Tagger(("开", "灯")).eval()
        second = spans.Tagger((update.address.rooms.MARKER,)).eval()
        new = extend._copy(parent, ("哎", "开", "灯")).eval()
        new.embed.weight[new.lookup["哎"]].add_(1)
        return parent, second, new


def test_immutable_embeddings_and_new_alerts(tmp_path, weights, monkeypatch):
    first, second, new = weights
    detector = update.load(*files(tmp_path / "old", first, second), *files(tmp_path / "new", new, second))
    assert detector.added == frozenset("哎")
    calls = []

    def predict(model, rows):
        calls.append(model)
        if model is detector.previous:
            return [((3, 4),)]
        return [()]

    monkeypatch.setattr(spans.Tagger, "predict", predict)
    assert not detector.alerts(ROOM, "开花灯哎", ("测试区",))
    assert calls == [detector.previous, detector.current]
    calls.clear()
    assert detector.alerts(ROOM, "开花灯泵", ("测试区",)) == ((3, 4),)
    assert calls == [detector.previous]
    assert detector.alerts(ROOM, "开花灯泵哎", ("测试区",)) == ((3, 4),)


@pytest.mark.parametrize("fault", ["same", "reversed", "unknown", "known", "bias", "context", "wrong_pin"])
def test_reject_wrong_vocabulary_delta(tmp_path, weights, fault):
    first, second, new = weights
    a = files(tmp_path / "before", first, second)
    with torch.no_grad():
        if fault == "unknown":
            new.embed.weight[spans.UNKNOWN].add_(1)
        if fault == "known":
            new.embed.weight[new.lookup["灯"]].sub_(1)
        if fault == "bias":
            new.project.bias.add_(1)
        if fault == "context":
            second.project.weight.add_(1)
    b = files(tmp_path / "after", first if fault == "same" else new, second)
    if fault == "wrong_pin":
        b = b[0], a[1]
    if fault == "reversed":
        a, b = b, a
    with pytest.raises(ValueError):
        update.load(*a, *b)


def test_keep_whole_mixed_spans_and_all_new_detections():
    assert update._retain(((0, 3), (6, 7)), ((2, 4), (8, 9)), {1, 2, 6}) == ((0, 4), (8, 9))
    assert update._retain(((1, 3),), (), {1, 2}) == ()
    assert update._retain((), ((1, 2),), {4}) == ((1, 2),)


@pytest.fixture(params=(False, True), ids=("original", "lamp-update"))
def trial(tmp_path, request):
    path = tmp_path / "catalog"
    snapshot = dict(
        devices=[
            dict(label="元件1", display_name="花灯", product_type=3, state={}),
            dict(label="乙灯", product_type=3, state={}),
            dict(label="甲灯", product_type=3, state={}),
            dict(label="墙控", product_type=13, state={"channel_power": {"1": None}}),
            dict(label="继电器", product_type=7, state={"channel_power": {"1": None, "2": None}}),
        ]
    )
    path.write_bytes(encoded(dict(room="测试区", snapshot=snapshot, registered_rooms=["测试区", "外间"])))
    pin = sha(path.read_bytes())
    calls = []
    review = SimpleNamespace(alerts=lambda *args: ())
    package = "1" * 64

    def named(room, text):
        calls.append("named")
        refs = h._references(room, text)
        steps = ((refs[0].name, "on"),)
        return dict(
            schema=app.registered.VERSION,
            mode="advice",
            scheduled=False,
            cloud=False,
            executed=False,
            route="write",
            steps=steps,
            preserve=tuple(d.name for d in refs[1:]),
            inference_ms=7,
            binding=sha(encoded(text)),
        )

    def general(source, record):
        calls.append("general")
        plan = dict(
            schema=app.turn.VERSION,
            mode="advice",
            executed=False,
            route="stop",
            steps=[],
            preserve=[],
            request_binding=sha(encoded(record)),
            inference_ms=4,
        )
        return plan, 1, 0

    def unexpected(*args):
        pytest.fail("a lamp-only request reached the original readouts")

    bound = (
        app._planner(unexpected, general, review, package, lamp_only=named)
        if request.param
        else app._planner(named, general, review, package)
    )
    key = app.service.session_key(package, pin, **app.FLAGS)
    handler = app.service.responder(key, path, pin, bound, registered_names=True, lamp_sets=True)

    def packet(text):
        return app.service.packet(package, pin, text, **app.FLAGS)

    return path, handler, packet, calls, review


def test_bound_request_preserves_registered_alias_and_stops_without_retry(trial):
    path, handle, request, calls, review = trial
    a = handle(request("打开元件1，甲灯不变"))
    assert a["plan"]["steps"] == [{"device": "花灯", "operation": "on"}]
    assert a["plan"]["preserve"] == ["甲灯"] and a["batches"] == 1
    assert a["plan"]["executed"] is a["cloud"] is a["scheduled"] is False
    review.alerts = lambda *args: ((0, 1),)
    b = handle(request("打开元件1，甲灯不变"))["plan"]
    assert b["request_binding"] != a["plan"]["request_binding"]
    assert b["route"] == "stop" and b["steps"] == b["preserve"] == []
    assert b["abstained"] == "possible_unregistered_target"
    assert handle(request("打开外间的花灯"))["plan"]["abstained"] == "room_conflict"
    assert calls == ["named"] * 3


@pytest.mark.parametrize(
    "text",
    [
        "所有灯都开",
        "开花灯，然后把花灯关上",
        "打开花灯、乙灯和甲灯",
        "打开墙控背光",
        "把继电器背光关了",
        "开花灯，闭合墙控第一路",
        "继电器第二路和花灯先别动",
    ],
)
def test_existing_planner_handles_contacts_room_repeated_or_large_requests(trial, text):
    _, handle, request, calls, _ = trial
    assert handle(request(text))["plan"]["route"] == "stop"
    assert calls == ["general"]


def test_invalid_input_or_mutated_catalog_never_scored(trial):
    path, handle, request, calls, _ = trial
    packet = request("打开花灯")
    with pytest.raises(ValueError):
        handle(dict(packet, steps=[]))
    with pytest.raises(ValueError):
        handle(dict(packet, kit="9" * 64))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        handle(packet)
    assert not calls


def test_never_retry_on_omission_error(trial):
    _, handle, request, calls, review = trial

    def broken(*args):
        raise ValueError("invalid_review_spans")

    review.alerts = broken
    with pytest.raises(ValueError, match="invalid_review_spans"):
        handle(request("关花灯"))
    assert calls == ["named"]


@pytest.mark.parametrize(
    "text,selected",
    [
        ("打开花灯", "lamps"),
        ("把乙灯关闭，再把花灯调到75%", "lamps"),
        ("把遮光帘完全合上", "named"),
        ("把遮光帘合上，乙灯别动", "named"),
        ("打开花灯，遮光帘保持不变", "named"),
        ("开花灯再关花灯", "general"),
        ("关闭所有灯", "general"),
        ("打开甲灯、乙灯和花灯", "general"),
        ("打开花灯和墙控背光", "general"),
    ],
)
def test_scope_before_one_call_even_when_refused(text, selected):
    record = dict(
        text=text,
        room="测试区",
        registered_rooms=["测试区"],
        snapshot=dict(
            devices=[
                dict(label=name, product_type=kind, state=state)
                for name, kind, state in [
                    ("花灯", 3, {}),
                    ("甲灯", 3, {}),
                    ("乙灯", 3, {}),
                    ("遮光帘", 6, {}),
                    ("墙控", 13, {"channel_power": {"1": None}}),
                ]
            ]
        ),
    )
    calls = []

    def pick(which):
        def stop(*args):
            calls.append(which)
            common = dict(mode="advice", executed=False, route="stop", inference_ms=1)
            if which == "general":
                return (
                    dict(
                        common,
                        schema=app.turn.VERSION,
                        steps=[],
                        preserve=[],
                        request_binding=sha(encoded(text)),
                    ),
                    1,
                    0,
                )
            return dict(
                common,
                schema=app.registered.VERSION,
                scheduled=False,
                cloud=False,
                steps=(),
                preserve=(),
                binding=sha(encoded(text)),
            )

        return stop

    run = app._planner(pick("named"), pick("general"), None, "a" * 64, lamp_only=pick("lamps"))
    plan, batches, scopes = run("demo", record)
    assert calls == [selected] and (batches, scopes) == (1, 0)
    assert plan["route"] == "stop" and plan["executed"] is False


def test_wrong_handoff_parent_fails_before_loading_any_model(tmp_path):
    raw = encoded({"parent": "b" * 64})
    (tmp_path / "handoff.json").write_bytes(raw)
    with pytest.raises(ValueError, match="wrong_handoff_parent"):
        app.prepare(
            None,
            None,
            base=None,
            base_pin="a" * 64,
            handoff=tmp_path,
            handoff_pin=sha(raw),
            shadow=None,
            shadow_pin=None,
            original=None,
            original_pin=None,
            update=None,
            update_pin=None,
        )


def test_package_pins_before_loading_model():
    assert all(len(k) == 64 for k in app._sources())
    package = app.Package(None, None, {}, None, None, None, "1" * 64)
    with pytest.raises(ValueError, match="wrong_registered_room_digest"):
        package.start("2" * 64)
    with pytest.raises(ValueError, match="bounded_trial_required"):
        app.serve(package, package.digest, None, None, None, seconds=1, requests=True)
