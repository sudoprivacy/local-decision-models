"""The interpretation layer cannot expand a proposal or remove a physical guard."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def w(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_withdrawal_review as review

    return review


def fixture(
    w, *, text="打开乙灯再关甲灯，撤销头一项", route="write", steps=(("甲灯", "off"),), keep=("乙灯",)
):
    record = dict(
        room="画室",
        registered_rooms=["画室"],
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in ("甲灯", "乙灯")]),
        text=text,
    )
    plan = dict(
        mode="advice",
        executed=False,
        route=route,
        schema=w.turn.VERSION,
        request_binding=w.turn.binding(w._input(record), text),
        steps=[dict(device=n, operation=op) for n, op in steps],
        preserve=list(keep),
        inference_ms=1,
    )
    return record, dict(trial=w.SCOPE_VERSION, record=w.sha(w.encoded(record)), plan=plan, review_ms=0)


def head(w, version, label, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = w.roles.RoleHead(("甲",))
    with torch.no_grad():
        layer = model.choice[-1]
        layer.weight.zero_()
        layer.bias.zero_()
        if label is not None:
            layer.bias[label] = 20
    model.withdrawal_design = f"{seed:064x}"
    model.withdrawal_version = version
    return model.eval()


def group(w, version, votes):
    if type(votes) is not tuple:
        votes = (votes,) * 3
    return tuple(head(w, version, v, j + 1) for j, v in enumerate(votes))


def preview(w, call, order=1, kind=2, direction=2):
    return w.protect(
        call,
        group(w, w.VERSION, order),
        kind_panel=group(w, w.KIND_VERSION, kind),
        direction_panel=group(w, w.DIRECTION_VERSION, direction),
    )


@pytest.mark.parametrize(
    "order,steps,keep", [(1, (("甲灯", "off"),), ("乙灯",)), (2, (("乙灯", "on"),), ("甲灯",))]
)
def test_only_separate_withdrawal_from_explicit_preservation(w, order, steps, keep):
    record, base = fixture(w, text=f"打开乙灯再关甲灯，撤销第{order}项", steps=steps, keep=keep)
    prior = deepcopy(base)
    calls = []
    result = preview(w, lambda source: calls.append(source) or base, order=order)(record)
    assert calls == [record] and base == prior
    assert result["trial"] == w.PREVIEW_VERSION and result["plan"] == prior["plan"]
    assert result["withdrawn"] == list(keep) and result["explicit_preserve"] == []
    assert result["review_ms"] >= 0
    result["plan"]["steps"].clear()
    assert base == prior


@pytest.mark.parametrize(
    "order,kind", [(1, 1), (1, 0), (2, 1), ((1, 2, 1), 2), ((1, 1, None), 2), (1, (2, None, 2))]
)
def test_no_mislabel_on_conflict_or_abstention(w, order, kind):
    r, b = fixture(w)
    z = preview(w, lambda _: b, order=order, kind=kind)(r)
    assert z["withdrawn"] == [] and z["explicit_preserve"] == ["乙灯"] and z["plan"] == b["plan"]


@pytest.mark.parametrize(
    "order,steps,keep", [(1, (("乙灯", "on"),), ("甲灯",)), (2, (("甲灯", "off"),), ("乙灯",))]
)
def test_never_forward_the_action_that_the_user_cancelled(w, order, steps, keep):
    r, b = fixture(w, text=f"打开乙灯再关甲灯，取消第{order}件", steps=steps, keep=keep)
    z = preview(w, lambda _: b, order=order, kind=2)(r)
    assert z["plan"]["route"] == "stop" and z["plan"]["steps"] == []
    assert z["plan"]["abstained"] == "withdrawal_conflict"
    assert z["withdrawn"] == z["explicit_preserve"] == z["plan"]["preserve"] == []
    assert b["plan"]["steps"][0]["device"] == steps[0][0]


@pytest.mark.parametrize("kind,direction", [(1, 2), (2, 2), (3, 2), (0, 0), (0, 1)])
def test_veto_cannot_return_a_subset_or_swap_direction(w, kind, direction):
    r, b = fixture(w, steps=(("乙灯", "on"), ("甲灯", "off")), keep=())
    z = preview(w, lambda _: b, kind=kind, direction=direction)(r)
    assert z["plan"] == dict(b["plan"], route="stop", steps=[], preserve=[], abstained="withdrawal_conflict")
    assert len(b["plan"]["steps"]) == 2 and z["explicit_preserve"] == z["withdrawn"] == []


@pytest.mark.parametrize(
    "direction,held",
    [(0, True), (1, False), (2, False), (3, False), ((0, 0, 1), False), ((0, 0, None), False)],
)
def test_shared_direction_check_with_one_preserved_target(w, direction, held):
    r, b = fixture(w, text="甲灯和乙灯都关上，后面那盏维持原样")
    z = preview(w, lambda _: b, kind=1, direction=direction)(r)
    assert (z["plan"]["route"] == "stop") == held
    assert z["plan"]["steps"] == ([] if held else b["plan"]["steps"])
    assert z["plan"]["executed"] is False
    assert z["withdrawn"] == []


@pytest.mark.parametrize(
    "options",
    [
        dict(text="关闭甲灯", keep=()),
        dict(text="甲灯关掉，乙灯先别动，甲灯关掉"),
        dict(route="stop", steps=(), keep=()),
        dict(route="mentor", steps=(), keep=()),
        dict(route="read", steps=(("甲灯", "status"),), keep=()),
        dict(text="乙灯亮度改为65%，再关甲灯"),
    ],
)
def test_no_extra_prediction_for_unrelated_request_or_stopped_draft(w, monkeypatch, options):
    r, b = fixture(w, **options)
    monkeypatch.setattr(w, "_unanimous", lambda *_: pytest.fail("outside scope"))
    z = preview(w, lambda _: b)(r)
    assert z["plan"] == b["plan"] and not z["withdrawn"]


@pytest.mark.parametrize("field", ["trial", "record", "mode", "executed", "request_binding", "schema"])
def test_source_must_be_same_offline_advice(w, field):
    r, b = fixture(w)
    (b if field in b else b["plan"])[field] = "wrong"
    with pytest.raises(ValueError):
        preview(w, lambda _: b)(r)


def test_reject_changes_and_wrong_panels(w):
    r, b = fixture(w)

    def change(row):
        row["snapshot"]["devices"].reverse()
        return b

    with pytest.raises(ValueError, match="changed_withdrawal_input"):
        preview(w, change)(r)
    o = group(w, w.VERSION, 1)
    with pytest.raises(ValueError, match="duplicate"):
        w.build((o[0], o[1], o[0]))
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        w.build(o, kind_panel=o)
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        w.protect(lambda _: b, o, kind_panel=None, direction_panel=None)
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        w.build(o, direction_panel=group(w, w.DIRECTION_VERSION, 0))
    o[0].train()
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        w.build(o)


def test_verified_restore_and_cross_task_rejection(w, tmp_path):
    src = head(w, w.KIND_VERSION, 2, 12)
    params = src.state_dict()
    design = "4" * 64
    path = tmp_path / "test.safetensors"
    meta = dict(version=w.KIND_VERSION, design=design, vocab=w.sha(w.encoded(("甲",))))

    def write():
        raw = save(params, metadata=meta)
        path.write_bytes(raw)
        return dict(digest=w.sha(raw), design=design, chars=("甲",), version=w.KIND_VERSION)

    args = write()
    model = w.restore(path, **args)
    assert not model.training
    assert all(torch.equal(x, y) for x, y in zip(src.parameters(), model.parameters(), strict=True))
    for change in [
        dict(design="0" * 64),
        dict(chars=("乙",)),
        dict(version=w.VERSION),
        dict(version=w.DIRECTION_VERSION),
        dict(version="unknown"),
        dict(design="short"),
        dict(digest="a" * 64),
    ]:
        with pytest.raises(ValueError):
            w.restore(path, **(args | change))
    params["choice.2.bias"][0] = float("nan")
    with pytest.raises(ValueError, match="invalid_withdrawal_weights"):
        w.restore(path, **write())
    params.pop("choice.2.bias")
    with pytest.raises(ValueError, match="invalid_withdrawal_layers"):
        w.restore(path, **write())
