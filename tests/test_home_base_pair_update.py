from dataclasses import replace

import home_base_pair_update as pair
import pytest
import torch
from test_home_base_shadow import ROOM, Head, prepare, scoring


@pytest.fixture
def batch(tmp_path):
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, _, parent = prepare(tmp_path)
        rows = (
            ("把顶灯关了，边灯不用动", "write", ("off", "preserve"), "direct"),
            ("边灯不变，开顶灯", "write", ("preserve", "on"), "direct"),
            ("开顶灯再关边灯", "write", ("on", "off"), "direct"),
            ("他在说开边灯关顶灯", "stop", ("on", "off"), "report"),
            ("撤回打开顶灯关闭边灯", "stop", ("on", "off"), "cancel"),
            ("过会开边灯，别动顶灯", "mentor", ("on", "preserve"), "later"),
        )
        examples = tuple(
            pair.plans.Example(pair.update.frame(ROOM, t), goal, roles) for t, goal, roles, _ in rows
        )
        tasks = tuple(task for *_, task in rows)
        held = (pair.update.frame(replace(ROOM, name="西厅"), "边灯维持原样，打开顶灯吧"),)
        g = torch.Generator().manual_seed(1347)
        vectors = tuple((e.frame.binding, torch.randn(4, 3, generator=g)) for e in examples)
        yield parent, examples, tasks, held, vectors
    finally:
        torch.set_num_threads(prior)


@pytest.mark.parametrize("arm", pair.ARMS)
def test_export_and_single_forward(batch, arm, tmp_path):
    parent, examples, tasks, held, vectors = batch
    contract = pair.freeze(examples, tasks, held, parent=parent.digest, arm=arm)
    opts = dict(arm=arm, contract=contract)
    before = [h.weight.clone() for b in parent.banks for h in b.values()]
    result = pair.fit(*batch, **opts)
    path = tmp_path / "fit"
    digest = pair.export(path, *result)
    child = pair.load(path, digest, parent=parent, **opts)
    again = pair.fit(*batch, **opts)
    assert pair.export(tmp_path / "other", *again) == digest
    assert child.keys.lamps != parent.keys.lamps
    assert child.keys.plan == parent.keys.plan
    assert any(not torch.equal(h.weight, child.banks[5][n].weight) for n, h in parent.banks[5].items())
    assert all(
        torch.equal(b, h.weight)
        for b, h in zip(before, (h for bank in parent.banks for h in bank.values()), strict=True)
    )
    calls = []
    head = Head()
    ask = child.bind(base_digest=parent.keys.base, head=head, score=scoring(head, calls))
    result = ask(ROOM, "别开顶灯，打开边灯")
    assert calls == [4] and not head._forward_pre_hooks
    assert result["mode"] == "advice" and not any(result[k] for k in ("executed", "cloud", "scheduled"))
    for bad in (dict(arm=arm, contract="0" * 64), dict(arm="missing", contract=contract)):
        with pytest.raises(ValueError):
            pair.load(path, digest, parent=parent, **bad)


@pytest.mark.parametrize("what", ("binding", "thread", "held", "margin", "reorder", "one", "labels", "arm"))
def test_training_rejects_wrong_inputs(batch, what):
    parent, xs, tasks, held, vectors = batch
    arm = "purpose"
    contract = pair.freeze(xs, tasks, held, parent=parent.digest, arm=arm)
    margin = 1.0
    if what == "binding":
        parent = replace(parent, digest="0" * 64)
    elif what == "thread":
        torch.set_num_threads(2)
    elif what == "held":
        held = (xs[0].frame,)
    elif what == "margin":
        margin = pair.update.MARGIN
    elif what == "reorder":
        vectors = vectors[::-1]
    elif what == "arm":
        arm = "members"
    elif what == "one":
        held = (pair.update.frame(replace(ROOM, name="新厅"), "开顶灯"),)
    elif what == "labels":
        xs = (replace(xs[0], roles=("on", "preserve")), *xs[1:])
    with pytest.raises(ValueError):
        pair.fit(parent, xs, tasks, held, vectors, contract=contract, arm=arm, margin=margin)


@pytest.mark.parametrize("bank,field", [(0, "weight"), (4, "weight"), (5, "center"), (5, "intercept")])
def test_changed_parent_parts(batch, tmp_path, bank, field):
    parent, xs, tasks, held, vectors = batch
    opts = dict(arm="members", contract=pair.freeze(xs, tasks, held, parent=parent.digest, arm="members"))
    keys, banks = pair.fit(*batch, **opts)
    name = next(iter(banks[bank]))
    old = banks[bank][name]
    banks[bank][name] = replace(old, **{field: getattr(old, field) + 1})
    path = tmp_path / "changed"
    digest = pair.export(path, keys, banks)
    with pytest.raises(ValueError, match="wrong_paired_parent"):
        pair.load(path, digest, parent=parent, **opts)
