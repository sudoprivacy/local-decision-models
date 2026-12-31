"""Exercise the isolated one-shot comparison with a real CPU fit and an alias catalog."""

import pytest
import torch
from test_home_base_delay_roles import Head, examples
from test_home_base_delay_roles import roles as roles_fixture

roles = roles_fixture


@pytest.fixture
def candidate(roles, tmp_path):
    import home_base_delay_candidate as trial

    rows, labels = examples(roles)
    config = dict(parent="a" * 64, training=roles.training_digest(rows, labels), face="joint")
    pins = {}
    for key, model in roles.train(rows, labels, **config).items():
        raw = trial.pack.serialize(model)
        (tmp_path / (key + "-joint.private.safetensors")).write_bytes(raw)
        pins[key] = trial.sha(raw)
    doc = dict(
        room="书房",
        registered_rooms=["书房", "厨房"],
        snapshot=dict(
            devices=[
                dict(label="色温灯1", display_name="窗灯", product_type=3, state={}),
                dict(label="色温灯2", display_name="圆灯", product_type=3, state={}),
                dict(label="门口面板", product_type=13, state={"channel_power": {"1": None}}),
            ]
        ),
    )
    path = tmp_path / "room.json"
    path.write_bytes(trial.encoded(doc))
    head = Head()
    calls = []

    def score(batch):
        calls.append(len(batch))
        n = len(batch)
        widths = [len(q["options"]) for _, q in batch]
        meta = dict(record_index=list(range(n)), column=[0] * n, n_options=widths)
        head(rows[0].hidden[:, None, :], torch.ones(n, 1, 48), meta)
        return [[1.0] + [0.0] * (w - 1) for w in widths], 2

    options = dict(
        path=path,
        catalog_pin=trial.sha(path.read_bytes()),
        directory=tmp_path,
        release_pin=trial.release(**config, pins=pins),
        head=head,
        score=score,
        pins=pins,
        **config,
    )
    return trial, options, calls


def test_replay_binds_unchanged_catalog_and_returns_canonical_plan(candidate):
    trial, opts, calls = candidate
    compare = trial.build(**opts)
    a = compare("等十秒关色温灯1，色温灯2保持")
    b = compare("等十秒关窗灯，圆灯保持")
    assert a.pop("request_binding") != b.pop("request_binding")
    assert (
        a
        == b
        == dict(
            schema=trial.roles.VERSION,
            mode="advice",
            executed=False,
            scheduled=False,
            cloud=False,
            steps=[dict(device="窗灯", operation="delay_off", seconds=10)],
            preserve=["圆灯"],
            route="delay",
            inference_ms=2,
        )
    )
    assert compare("等十秒关厨房窗灯，圆灯保持")["route"] == "decline"
    with pytest.raises(ValueError, match="conflicting_device_names"):
        compare("等十秒关色温灯1，窗灯保持")
    opts["path"].write_bytes(b"{}")
    with pytest.raises(ValueError):
        compare("等十秒关色温灯1，色温灯2保持")
    assert calls == [4, 4, 4]


@pytest.mark.parametrize(
    "change", ["parent", "training", "face", "release_pin", "pins", "missing", "content"]
)
def test_refuse_foreign_or_corrupt_models_before_scoring(candidate, change):
    trial, opts, calls = candidate
    if change == "content":
        (opts["directory"] / "member-joint.private.safetensors").write_bytes(b"changed")
    elif change == "missing":
        opts["pins"].pop("power")
    elif change == "pins":
        opts["pins"]["position"] = opts["pins"]["power"]
    else:
        opts[change] = "review" if change == "face" else "f" * 64
    with pytest.raises(ValueError):
        trial.build(**opts)
    assert not calls


@pytest.mark.parametrize(
    "target,held,expected",
    [
        (1, 3, "delay_on"),
        (2, 3, "delay_off"),
        (None, 3, None),
        (3, 1, None),
        (1, 2, None),
        (1, None, None),
        (4, 3, None),
    ],
)
def test_same_forward_requires_one_power_and_explicit_preservation(candidate, target, held, expected):
    trial, opts, calls = candidate
    score = opts["score"]

    def choose(batch):
        probs, ms = score(batch)
        for values, key in zip(probs[1:-1], (target, held), strict=True):
            values[:] = [float(i == key) for i in range(len(values))]
            if key is None:
                values[1:3] = [0.5, 0.5]
        return probs, ms

    compare = trial.build(**(opts | {"score": choose}))
    out = compare("等十秒开色温灯1，色温灯2保持", paired=True)
    assert calls == [4]
    assert out["readout"]["steps"] == [dict(device="窗灯", operation="delay_off", seconds=10)]
    assert out["readout"]["request_binding"] != out["device"]["request_binding"]
    reply = out["device"]
    assert not any(reply[k] for k in ("executed", "scheduled", "cloud"))
    assert reply["steps"] == (
        [] if expected is None else [dict(device="窗灯", operation=expected, seconds=10)]
    )
    assert reply["preserve"] == ([] if expected is None else ["圆灯"])
    with pytest.raises(ValueError, match="invalid_comparison"):
        compare("等十秒开窗灯，圆灯不动", paired="device")
    assert calls == [4]
