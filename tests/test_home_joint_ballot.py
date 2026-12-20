import threading
from contextlib import nullcontext
from types import SimpleNamespace

import home_joint_ballot as joint
import pytest


def test_ballot_is_bound_to_one_ordered_direction_and_consumed_once(monkeypatch):
    monkeypatch.setattr("home_target_score.option_probabilities", lambda response: response)
    ballot = joint.NamedBallot("关闭阅读灯", False)
    dummy = SimpleNamespace(room_adapters=SimpleNamespace(select=lambda role: None))
    state, q, choices = ballot.specs[0]
    ballot.responses = [[0.02, 0.97, 0.01]]
    with pytest.raises(ValueError):
        ballot.consume(dummy, [(state, q, dict(reversed(choices.items())))])
    assert ballot.consume(dummy, ballot.specs) is None
    ballot.responses = [[0.02, 0.97, 0.01]]
    votes, elapsed = ballot.consume(dummy, ballot.specs)
    assert list(votes) == [[0.02, 0.97, 0.01]] and elapsed == 0
    assert ballot.consume(dummy, ballot.specs) is None
    assert joint.NamedBallot("关闭阅读灯", False).consume(dummy, ballot.specs) is None


@pytest.fixture
def torch_cpu(monkeypatch):
    import torch

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: 1)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    return torch


def tiny_model(torch, fault=None):
    class Role(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = {"member": None, "default": None}
            self._active_adapter = ["member"]

        @property
        def active_adapters(self):
            return self._active_adapter

    class Block(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.mlp = torch.nn.ReLU()
            self.role = Role()

        def forward(self, x, *, offset):
            name, = self.role.active_adapters
            if self.i == 1 and name == fault:
                raise ValueError("failed attention")
            if self.i == 1 and fault == "shape":
                return x
            residual = x + (offset if name == "member" else -offset)
            return residual + self.mlp(residual - 3)

    layers = [Block(i) for i in range(32)]
    root = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
    model = torch.nn.ModuleList(layers).eval()
    model.get_base_model = lambda: root
    engine = SimpleNamespace(model=model, template=SimpleNamespace(truncation_strategy="raise"))
    adapters = SimpleNamespace(
        model=model,
        destinations={"weight": torch.nn.Parameter(torch.zeros(1)), "calibration": torch.zeros(1)},
        values={role: {"weight": torch.tensor([scale]), "calibration": torch.tensor([2.0 * scale])}
                for role, scale in (("member", 1.), ("default", -1.))},
    )

    def select(name):
        model.active_adapters = [name]
        adapters.active = name
        with torch.no_grad():
            for key, tensor in adapters.destinations.items():
                tensor.copy_(adapters.values[name][key])
        for layer in layers:
            layer.role._active_adapter = [name]

    adapters.select = select
    select("member")
    left = [1, 2]
    right = [3, 4, 5]

    def score(current, rows):
        side = "member" if rows is left else "default"
        assert current is engine
        assert all(torch.equal(t, adapters.values[side][k]) for k, t in adapters.destinations.items())
        with torch.inference_mode():
            x = torch.tensor(rows, dtype=torch.float32).reshape(-1, 1, 1)
            for index, block in enumerate(layers):
                if index == 1 and fault == "interrupt" and rows is left:
                    raise KeyboardInterrupt
                if index == 0 and fault == "short" and rows is right:
                    return [], 0
                x = block(x, offset=1 if rows is left else 2)
            assert all(torch.equal(t, adapters.values[side][k]) for k, t in adapters.destinations.items())
            return (x * adapters.destinations["weight"] + adapters.destinations["calibration"]).flatten().tolist(), 0

    return engine, adapters, left, right, score, layers


def check_idle(layers, adapters):
    assert adapters.active == "member"
    assert adapters.model.active_adapters == ["member"]
    assert adapters.destinations["weight"].item() == 1
    assert adapters.destinations["calibration"].item() == 2
    assert all(block.role.active_adapters == ["member"] for block in layers)
    assert all("forward" not in vars(m) for block in layers for m in (block, block.mlp))
    assert not joint._exclusive.locked()
    assert not any(t.name == "lamp-direction" for t in threading.enumerate())


def test_tiny_paired_forward_matches_both_independent_adapter_passes(torch_cpu):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu)
    first = score(engine, left)[0]
    adapters.select("default")
    second = score(engine, right)[0]
    adapters.select("member")
    for _ in range(2):
        a, b, elapsed = joint.score_pair(engine, adapters, left, right, score)
        assert (a, b) == (first, second) and elapsed > 0
        check_idle(layers, adapters)


@pytest.mark.parametrize("fault", ["member", "default", "interrupt", "short", "shape"])
def test_failure_drains_worker_and_restores_every_layer(torch_cpu, fault):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu, fault)
    with pytest.raises(KeyboardInterrupt if fault == "interrupt" else RuntimeError):
        joint.score_pair(engine, adapters, left, right, score)
    check_idle(layers, adapters)


def test_reject_concurrent_or_adapted_mlp_before_swapping(torch_cpu):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu)
    with joint._exclusive, pytest.raises(RuntimeError, match="concurrent"):
        joint.score_pair(engine, adapters, left, right, score)
    layers[17].mlp.lora_A = {}
    with pytest.raises(RuntimeError, match="adapters"):
        joint.score_pair(engine, adapters, left, right, score)
    check_idle(layers, adapters)


def test_timeout_while_other_lane_still_loading(torch_cpu):
    import time

    _, _, _, _, _, layers = tiny_model(torch_cpu)
    with torch_cpu.inference_mode(), pytest.raises(TimeoutError):
        joint._interleave(torch_cpu, layers[:1], [[]], lambda: layers[0](torch_cpu.ones(1, 1, 1), offset=1),
                          lambda: time.sleep(.05), timeout=.005)
    assert "forward" not in vars(layers[0])
    assert not any(t.name == "lamp-direction" for t in threading.enumerate())


def test_paired_readout_does_not_reselect_the_whole_model(torch_cpu):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu)
    adapters.select = lambda name: pytest.fail(f"unexpected global adapter switch to {name}")
    joint.score_pair(engine, adapters, left, right, score)
    check_idle(layers, adapters)
    engine.model.outside = type(layers[0].role)()
    with pytest.raises(RuntimeError, match="outside"):
        joint.score_pair(engine, adapters, left, right, score)
    check_idle(layers, adapters)


@pytest.mark.parametrize("fault", ["buffer", "copy", "interrupt", "restore"])
def test_temporary_readout_never_leaves_a_mislabeled_head(torch_cpu, fault):
    _, adapters, _, _, _, layers = tiny_model(torch_cpu)
    if fault == "buffer":
        del adapters.values["default"]["calibration"]
    if fault == "copy":
        adapters.values["default"]["calibration"] = torch_cpu.zeros(3)
    with pytest.raises(KeyboardInterrupt if fault == "interrupt" else RuntimeError):
        with joint._second_readout(torch_cpu, adapters, "member", "default"):
            assert adapters.destinations["weight"].item() == -1
            assert adapters.destinations["calibration"].item() == -2
            if fault == "interrupt":
                raise KeyboardInterrupt
            if fault == "restore":
                adapters.values["member"]["calibration"] = torch_cpu.zeros(3)
    if fault == "restore":
        assert adapters.active is None
    else:
        check_idle(layers, adapters)
