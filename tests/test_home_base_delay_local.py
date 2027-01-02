"""Isolated scope, fit, replay and alias checks. CPU features are synthetic."""

from pathlib import Path

import pytest
import torch
from test_home_base_delay_roles import Head


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_delay_local as trial

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield trial
    finally:
        torch.set_num_threads(before)


@pytest.fixture
def source():
    return dict(
        room="工作间",
        registered_rooms=["工作间", "书房"],
        snapshot=dict(
            devices=[
                dict(label="甲号灯1", display_name="窗灯", product_type=3, state={}),
                dict(label="甲号灯10", display_name="圆灯", product_type=3, state={}),
                dict(label="副灯", product_type=3, state={}),
                dict(label="门口面板", product_type=13, state=dict(channel_power={"1": None})),
            ]
        ),
    )


def test_only_replace_registered_spans(api, source):
    registry = api.rooms._registered_names(source)
    text = "甲号灯10别动，等十秒再开甲号灯1，甲号灯10照旧。"
    a, b = api.spellings(source, registry, text)
    assert a.names == b.names == ("圆灯", "窗灯") and a.text == text
    assert b.text == "圆灯别动，等十秒再开窗灯，圆灯照旧。"
    v = api.scope.view(a.room, text)
    assert v.text == "甲灯别动，等十秒再开乙灯，甲灯照旧。"
    assert v.names == ("甲号灯10", "甲号灯1")
    assert api.scope.questions(a.room, text) == api.scope.questions(b.room, b.text)
    for task in api.scope.questions(a.room, text):
        assert task["state"]["用户原话"] == v.text
        assert list(task["state"]["点名对象"]) == ["甲灯", "乙灯"]
    assert api._plan(a, b, tuple(source["registered_rooms"]), ("preserve", "on")) == api.Plan(
        (api.Step("窗灯", "delay_on", 10),), frozenset({"圆灯"})
    )


@pytest.mark.parametrize(
    "text",
    [
        "等十秒打开甲号灯100",
        "等二十秒关闭门口面板",
        "甲灯别动，十秒后开甲号灯1",
        "过五秒开窗灯，甲号灯1不动",
        "甲号灯1保持，甲号灯10和副灯过十秒开",
        "未登记的灯十秒后关",
    ],
)
def test_refuse_ambiguous_scope(api, source, text):
    with pytest.raises(ValueError):
        api.spellings(source, api.rooms._registered_names(source), text)


def test_typed_input_cannot_form_a_different_registered_name(api, source):
    source["snapshot"]["devices"].append(dict(label="圆灯带", product_type=3, state={}))
    with pytest.raises(ValueError, match="changed_delay_mentions"):
        api.spellings(source, api.rooms._registered_names(source), "等十秒开甲号灯10带")


def samples(api):
    hidden = torch.tensor(
        [[[y, i * 0.1, 1 + i * 0.01] for _ in range(3)] for i in range(4) for y in (1.0, -1.0)],
        dtype=torch.float32,
    )
    records = [[api.sha(api.encoded(i)), i // 2, 1 - i % 2] for i in range(8)]
    return hidden, records, [r[0] for r in records]


def fit(api, face, contrast):
    x, records, keys = samples(api)
    config = dict(parent="3" * 64, training=api.sha(api.encoded(records)), face=face, contrast=contrast)
    model = api.learn.train(x, records, keys, **config)
    return x, model, config


@pytest.mark.parametrize("face", ["binary", "purpose", "review", "dual"])
@pytest.mark.parametrize("contrast", [True, False])
def test_reloaded_classifiers_and_training_contract(api, tmp_path, face, contrast):
    x, model, conf = fit(api, face, contrast)
    f = tmp_path / "model"
    f.write_bytes(api.pack.serialize(model))
    restored = api.pack.restore(f, api.sha(f.read_bytes()), api.learn.contract(**conf))
    scores = api.learn.evaluate(restored, x, **conf)
    assert scores == api.learn.evaluate(model, x, **conf)
    assert [int(v > 0) for v in scores] == [1, 0] * 4
    for bad in [
        dict(face="review" if face != "review" else "binary"),
        dict(contrast=not contrast),
        dict(parent="5" * 64),
        dict(training="2" * 64),
    ]:
        with pytest.raises(ValueError):
            api.learn.evaluate(model, x, **(conf | bad))


@pytest.mark.parametrize(
    "failure", ["mismatch", "missing", "duplicate", "tie", "bool", "nonfinite", "badsize", "other"]
)
def test_pair_evidence_is_bound_before_fitting(api, failure):
    x, rows, keys = samples(api)
    if failure == "mismatch":
        keys.reverse()
    if failure == "missing":
        rows[-1][1] = 99
    if failure == "duplicate":
        rows[-1][0] = keys[-1] = keys[0]
    if failure == "tie":
        x[1] = x[0]
    if failure == "bool":
        rows[1][2] = False
    if failure == "nonfinite":
        x[2, 0, 0] = float("inf")
    if failure == "badsize":
        x = x[:, :2, :]
    digest = api.sha(api.encoded(rows)) if failure != "other" else "a" * 64
    with pytest.raises(ValueError):
        api.learn.train(x, rows, keys, parent="3" * 64, training=digest, face="binary", contrast=True)


def setup_replay(
    api,
    tmp_path,
    source,
    *,
    face="dual",
    error=None,
    positive=True,
    choices=(1, 3, 1, 3),
    screens=None,
    builder=None,
):
    x, model, conf = fit(api, face, True)
    path = tmp_path / "catalog"
    path.write_bytes(api.encoded(source))
    weights = tmp_path / "learner"
    weights.write_bytes(api.pack.serialize(model))
    head = Head()
    calls = []

    def score(batch):
        calls.append([row[0]["用户原话"] for row in batch])
        n = len(batch)
        widths = [len(q["options"]) for _, q in batch]
        meta = dict(record_index=list(range(n)), column=[0] * n, n_options=widths)
        for _ in range({"twice": 2, "missing": 0}.get(error, 1)):
            hidden = x[0 if positive else 1, 0].repeat(n, 1, 1)
            if screens:
                hidden[2] = x[int(not screens[0]), 0]
                hidden[3] = x[int(not screens[1]), 0]
            head(hidden, torch.ones(n, 1, 48), meta)
        k = len(api.learn.FACES[face])
        codes = [0] * k + list(choices[: n - k])
        if screens:
            codes = [0, 0, 0, 0, *choices[:2], 0, *choices[2 : n - 5]]
        rows = [[float(i == j) for i in range(w)] for j, w in zip(codes, widths, strict=True)]
        if error == "short":
            rows.pop()
        if error == "long":
            rows.append(rows[0])
        if error == "mutate":
            batch[-1][0]["用户原话"] = "已修改"
        if error == "bad":
            rows[0][0] = 0.4
        if error == "alias":
            rows[-1][0] = float("nan")
        if error == "catalog":
            path.write_bytes(b"{}")
        return rows, 12

    if screens:
        review = tmp_path / "review"
        review.write_bytes(api.pack.serialize(fit(api, "review", False)[1]))
        ref = tmp_path / "frequency"
        context = dict(
            parent=conf["parent"],
            update="6" * 64,
            catalog=api.sha(path.read_bytes()),
            arm="intent",
            training="5" * 64,
        )
        frequency = api.learn.ridge.fit(x[:, 0, :], [1, 0] * 4, contract=api.freq.contract(**context))
        ref.write_bytes(api.pack.serialize(frequency))
        conf["screens"] = api.Screens(
            review,
            api.sha(review.read_bytes()),
            ref,
            api.sha(ref.read_bytes()),
            context["training"],
            "8" * 64 if error == "wrong_update" else context["update"],
        )
    compare = (builder or api.build)(
        path,
        api.sha(path.read_bytes()),
        weights=weights,
        digest=api.sha(weights.read_bytes()),
        head=head,
        score=score,
        **conf,
    )
    return compare, calls, head


@pytest.mark.parametrize("checks", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("positive", [True, False])
def test_extra_review_and_frequency_can_only_veto(api, tmp_path, source, checks, positive):
    compare, calls, head = setup_replay(api, tmp_path, source, positive=positive, screens=checks)
    for t in ["十秒后开窗灯，圆灯保持", "十秒后开甲号灯1，甲号灯10保持"]:
        out = compare(t)
        assert out["schema"] == api.CHECKED
        assert out["checks"] == dict(scope=positive, review=checks[0], frequency=checks[1])
        assert out["eligible"] == (positive and all(checks))
        assert all(bool(p["steps"]) == out["eligible"] for p in out["proposals"].values())
        assert not head._forward_pre_hooks
        assert calls[-1][3:7] == [t] * 4
    assert list(map(len, calls)) == [7, 9]


def test_frequency_requires_matching_room_update(api, tmp_path, source):
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        setup_replay(api, tmp_path, source, screens=(True, True), error="wrong_update")


def test_four_row_engine_keeps_both_spellings(api, tmp_path, source):
    def split(*args, score, **kwargs):
        def limited(rows):
            assert len(rows) <= 4
            values, ms = score(rows)
            if len(rows) == 2:
                for row, which in zip(values, (1, 3), strict=True):
                    row[:] = [float(i == which) for i in range(len(row))]
            return values, ms

        return api.build(*args, score=limited, split_projection=True, **kwargs)

    compare, calls, head = setup_replay(api, tmp_path, source, builder=split)
    text = "等十秒打开甲号灯1，甲号灯10保持"
    canonical = "等十秒打开窗灯，圆灯保持"
    original = compare(text)
    assert list(map(len, calls)) == [4, 2] and not head._forward_pre_hooks
    assert calls[-1] == [canonical, canonical]
    assert original["proposals"]["agree"]["route"] == "delay"
    assert original["proposals"] == compare(canonical)["proposals"]
    assert original["inference_ms"] == 24 and len(calls) == 3


def test_raw_and_canonical_share_one_actual_batch(api, tmp_path, source):
    compare, calls, head = setup_replay(api, tmp_path, source)
    t = "等十秒打开甲号灯1，甲号灯10保持"
    c = "等十秒打开窗灯，圆灯保持"
    a = compare(t)
    b = compare(c)
    assert a["request_binding"] != b["request_binding"]
    assert len(calls) == 2 and not head._forward_pre_hooks
    assert calls[0] == ["等十秒打开甲灯，乙灯保持"] * 2 + [t, t, c, c]
    assert calls[1] == calls[0][:2] + [c, c]
    assert a["proposals"] == b["proposals"]
    for answer in (a, b):
        assert answer["inference_ms"] == 12 and answer["mode"] == "advice"
        assert not any(answer[k] for k in ("scheduled", "executed", "cloud"))
        assert set(answer["proposals"]) == {"original", "canonical", "agree"}
        for v in answer["proposals"].values():
            assert v == dict(
                route="delay",
                steps=[dict(device="窗灯", operation="delay_on", seconds=10)],
                preserve=["圆灯"],
            )


@pytest.mark.parametrize("error", ["missing", "twice", "short", "long", "bad", "alias", "mutate", "catalog"])
def test_refuse_invalid_batch_and_cleanup(api, tmp_path, source, error):
    compare, calls, head = setup_replay(api, tmp_path, source, error=error)
    with pytest.raises(ValueError):
        compare("等十秒打开甲号灯1，甲号灯10保持")
    assert len(calls) == 1 and not head._forward_pre_hooks


@pytest.mark.parametrize(
    "positive,choices,t,has_raw",
    [
        (False, (1, 3, 1, 3), "十秒后开甲号灯1，甲号灯10保持", False),
        (True, (1, 3, 2, 3), "十秒后开甲号灯1，甲号灯10保持", True),
        (True, (1, 3, 1, 1), "十秒后开甲号灯1，甲号灯10保持", True),
        (True, (1, 3, 1, 3), "十秒后开书房甲号灯1，甲号灯10保持", False),
        (True, (1, 3, 1, 3), "一分钟十秒后开甲号灯1，甲号灯10保持", False),
        (True, (1, 3, 1, 3), "打开甲号灯1，甲号灯10保持", False),
    ],
)
def test_disagreement_or_missing_scope_cannot_create_plan(
    api, tmp_path, source, positive, choices, t, has_raw
):
    compare, _, _ = setup_replay(api, tmp_path, source, face="purpose", positive=positive, choices=choices)
    replies = compare(t)["proposals"]
    assert replies["agree"] == dict(route="decline", steps=[], preserve=[])
    assert bool(replies["original"]["steps"]) == has_raw
