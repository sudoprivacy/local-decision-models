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


def group_devices():
    return [{"product_type": 3, "label": f"L{i}", "display_name": name, "demo_lamp": i == 2}
            for i, name in enumerate(("灯带1", "灯带2", "筒灯", "阅读灯"))]


def test_group_schedule_is_bounded_binds_exact_inputs_and_drops_unused_hints():
    scorer = SimpleNamespace()
    devices = group_devices()
    snapshot = {"devices": devices}
    for i in range(38):
        plan = joint.GroupSchedule(scorer, str(i), snapshot)
        assert not plan.repeat
        plan.requested = plan.used_members = True
        plan.finish()
    hints = scorer._group_schedules
    assert len(hints) == 32 and all(isinstance(k, bytes) and len(k) == 32 for k in hints)
    assert all(v is False for v in hints.values())
    assert not joint.GroupSchedule(scorer, "0", snapshot).repeat
    assert not joint.GroupSchedule(scorer, " 37", snapshot).repeat
    assert not joint.GroupSchedule(scorer, "37", {"devices": devices[::-1]}).repeat
    changed = [dict(devices[0], display_name="灯带3"), *devices[1:]]
    assert not joint.GroupSchedule(scorer, "37", {"devices": changed}).repeat
    devices[0]["state"] = {"power": True}
    plan = joint.GroupSchedule(scorer, "37", snapshot)
    assert plan.repeat and not plan.repeat_family
    plan.requested = True
    plan.finish()
    assert not joint.GroupSchedule(scorer, "37", snapshot).repeat


def test_repeated_family_rechecks_order_and_consumes_only_matching_current_votes():
    from home_room_selection import family_review_questions, group_scope_question, room_power_groups

    snapshot = {"devices": group_devices()}
    text = "请关掉灯带"
    traces = []

    def evaluate(specs, role, ballot):
        traces.append((specs, role))
        return iter((True, "narrow", "wide")), 17

    scorer = SimpleNamespace(option_votes=evaluate)
    first = joint.GroupSchedule(scorer, text, snapshot)
    first.requested = first.used_members = first.used_family = True
    first.finish()
    plan = joint.GroupSchedule(scorer, text, snapshot)
    spec = group_scope_question(text, True)
    _, questions = family_review_questions(text, room_power_groups(snapshot))
    assert plan.scope(scorer, (*spec[:2], dict(reversed(spec[2].items())))) is None
    scoped, cost = plan.scope(scorer, spec)
    assert next(scoped) is True and cost == 17
    assert traces == [((spec, *questions), "default")]
    assert plan.family(questions) is None
    plan.requested = plan.used_members = True
    assert plan.family(questions[::-1]) is None
    votes, cost = plan.family(questions)
    assert list(votes) == ["narrow", "wide"] and cost == 0
    assert plan.family(questions) is None
    plan.finish()
    next_plan = joint.GroupSchedule(scorer, text, snapshot)
    assert next_plan.repeat_family and next_plan.pending is None
    next_plan.requested = next_plan.used_members = True
    next_plan.finish()
    assert not joint.GroupSchedule(scorer, text, snapshot).repeat_family


def test_group_ballot_binds_role_order_inventory_and_one_use():
    from home_room_selection import group_device_class_question, lamp_direction_question

    raw = "  只关两根灯带  "
    first, second = group_device_class_question(raw), lamp_direction_question(raw)
    devices = group_devices()
    prepare = joint.GroupBallot.prepare
    assert prepare(raw, devices[:3], first, second) is None
    assert prepare(raw, devices[:3] + [devices[0]], first, second) is None
    assert prepare(raw, devices, first, lamp_direction_question(raw.strip())) is None
    assert prepare(raw, devices, (*first[:2], dict(reversed(first[2].items()))), second) is None
    ballot = prepare(raw, devices, first, second)
    assert ballot.questions[0][0]["已登记灯具"][2] == "筒灯（办公室演示灯）"
    ballot.pending = iter(("all",))
    reordered = prepare(raw, devices[::-1], first, second)
    with pytest.raises(ValueError):
        ballot.consume(reordered.questions)
    with pytest.raises(ValueError):
        ballot.consume(ballot.questions)


@pytest.mark.parametrize(("enabled", "category", "review", "action"), [
    (False, "lamp", "exact", "turn_off"),
    (True, "lamp", "exact", "turn_off"),
    (True, "lamp", "different", "clarify"),
    (True, "other", None, "clarify"),
    (True, "tie", None, "clarify"),
])
def test_group_ballot_keeps_class_family_and_exact_review(monkeypatch, enabled, category, review, action):
    from home_decision_provider import Scorer
    from home_room_selection import group_scope_question, select_power_group

    raw = "  把灯带都关上吧  "
    snapshot = dict(devices=group_devices(), observed_at="fixture", completed_power_changes=[], latest_change=None)
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(joint_group_power=enabled, batch_group_direction=True,
                                  relation_members=True, member_adapter="test", score_request_purpose=True)
    scorer.power_veto = None
    scorer.ensure_loaded = lambda: None
    scorer.room_adapters = SimpleNamespace(select=lambda _: None)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="prior"))
    calls = []

    def route(text, room, *args, direction_pair, member_batch, use_member_direction, **kwargs):
        choose = args[-1]
        grouped, cost = choose(*group_scope_question(text, True))
        assert grouped

        def verify(state, question, choices):
            calls.append("verify")
            assert state["员工原话"] == raw and state["将被操作的全部设备"] == ["灯带1", "灯带2"]
            return review, 3

        result = select_power_group(text, room, verify, member_batch=member_batch,
                                    use_member_direction=use_member_direction, direction_pair=direction_pair)
        result["inference_ms"] += cost
        return result

    def rows(engine, specs):
        if len(specs) == 1:
            assert specs[0][0] == {"用户原话": raw}
            calls.append("scope")
            return [[0, 1]], 4
        assert len(specs) == 2 and all(s["员工原话"] == raw for s, _ in specs)
        if "已登记灯具" in specs[0][0]:
            calls.append("members")
            # The second row is deliberately invalid. "all" needs no reference.
            return [[1, 0, 0, 0], None], 8
        if "同类灯" in specs[0][0]:
            calls.append("family")
            return [[1, 0], [0, 1]], 5
        calls.append("class")
        if category == "tie":
            return [[0.5, 0.5, 0, 0, 0], None], 7
        if category == "other":
            return [[0, 0, 0, 0, 1], None], 7
        return [[1, 0, 0, 0, 0], [0, 1, 0]], 7

    def both(engine, adapters, left, right, score, roles, *, scheduled_repeat=False):
        assert scheduled_repeat is (roles == ("member", "default"))
        if roles == ("default", "default"):
            assert len(left) == 1 and len(right) == 2
            return score(engine, left)[0], score(engine, right)[0], 6
        assert roles == ("member", "default") and engine.template.truncation_strategy == "raise"
        return score(engine, left)[0], score(engine, right)[0], 10

    monkeypatch.setattr("home_room_request_purpose.select_purpose_action", route)
    monkeypatch.setattr("home_target_score.score_option_rows", rows)
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    monkeypatch.setattr(joint, "_score_roles", both)
    expected_category, expected_review = category, review
    category, review = "lamp", "exact"
    first = scorer.observed_room(raw, snapshot)
    assert first["action"] == "turn_off" and first["inference_ms"] == 27
    assert calls == ["scope", "class", "members", "family", "verify"]
    calls.clear()
    category, review = expected_category, expected_review
    advice = scorer.observed_room(raw, snapshot)
    assert advice["action"] == action and not advice["executed"]
    if enabled:
        assert advice["inference_ms"] == 16 + (3 if review else 0)
        assert calls == ["scope", "family", "members", "class"] + (["verify"] if review else [])
        if not review:
            assert not scorer._group_schedules
    else:
        assert advice["inference_ms"] == 27
        assert calls == ["scope", "class", "members", "family", "verify"]
        assert not hasattr(scorer, "_group_schedules")
    assert scorer.engine.template.truncation_strategy == "prior"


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


def test_group_two_by_two_prefill_keeps_each_readout_and_adapter(torch_cpu):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu)
    right.pop()
    first = score(engine, left)[0]
    adapters.select("default")
    second = score(engine, right)[0]
    adapters.select("member")
    a, b, elapsed = joint._score_roles(engine, adapters, left, right, score, ("member", "default"))
    assert (a, b) == (first, second) and elapsed > 0
    check_idle(layers, adapters)
    with pytest.raises(ValueError, match="named lamp ballot"):
        joint.score_pair(engine, adapters, left, right, score)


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


@pytest.mark.parametrize("location", ["attribute", "child", "buffer", "parameter"])
def test_adapter_presence_rechecks_torch_registries_on_every_visit(torch_cpu, location):
    nn = torch_cpu.nn
    block = nn.Module()
    check = joint._adapter_check()
    assert not check(block)
    if location == "attribute":
        block.lora_A = None
    elif location == "child":
        block.lora_A = nn.ModuleDict()
    elif location == "buffer":
        block.register_buffer("lora_A", None)
    else:
        block.register_parameter("lora_A", None)
    assert check(block) and hasattr(block, "lora_A")
    del block.lora_A
    assert not check(block)


@pytest.mark.parametrize("lookup", ["class", "property", "getattr", "getattribute"])
def test_adapter_presence_honors_wrappers_and_descriptors(torch_cpu, lookup):
    class Wrapper(torch_cpu.nn.Module):
        pass

    def dynamic(module):
        if not module.enabled:
            raise AttributeError("inactive")
        return module.enabled

    if lookup == "property":
        Wrapper.lora_A = property(dynamic)
    elif lookup == "getattr":
        def forwarded(self, name):
            return dynamic(self) if name == "lora_A" else super(Wrapper, self).__getattr__(name)
        Wrapper.__getattr__ = forwarded
    elif lookup == "getattribute":
        def intercepted(self, name):
            return dynamic(self) if name == "lora_A" else object.__getattribute__(self, name)
        Wrapper.__getattribute__ = intercepted
    else:
        Wrapper.lora_A = None

    class Wrapped(Wrapper):
        pass

    obj = Wrapped()
    check = joint._adapter_check()
    for enabled in (False, True, False):
        obj.enabled = enabled
        assert check(obj) is hasattr(obj, "lora_A") is (enabled or lookup == "class")


def test_adapter_validation_does_not_reuse_class_layout_across_calls(torch_cpu, monkeypatch):
    engine, _, _, _, _, layers = tiny_model(torch_cpu)

    class Child(torch_cpu.nn.Module):
        pass

    extra = Child()
    engine.model.add_module("outside", extra)
    joint._paired_layers(engine.model, layers, "member", "default")
    monkeypatch.setattr(Child, "lora_A", {}, raising=False)
    with pytest.raises(RuntimeError, match="outside"):
        joint._paired_layers(engine.model, layers, "member", "default")


@pytest.mark.parametrize("mutation", ["detached", "external", "incomplete", "adapted_mlp"])
def test_paired_traversal_checks_attachment_and_adapters_again_after_a_good_call(torch_cpu, mutation):
    engine, adapters, left, right, score, layers = tiny_model(torch_cpu)
    assert joint._paired_layers(engine.model, layers, "member", "default") == [[b.role] for b in layers]
    if mutation == "detached":
        del engine.model[-1]
    elif mutation == "external":
        engine.model.add_module("unexpected", type(layers[0].role)())
    elif mutation == "incomplete":
        del layers[-1].role.lora_A["default"]
    else:
        layers[-1].mlp.lora_A = dict(layers[-1].role.lora_A)
    with pytest.raises(RuntimeError, match="detached|outside|incompatible"):
        joint.score_pair(engine, adapters, left, right, score)
    check_idle(layers, adapters)


def test_paired_validation_revisits_roots_without_rewalking_children(torch_cpu, monkeypatch):
    engine, _, _, _, _, layers = tiny_model(torch_cpu)
    visited = []
    original = layers[-1].role.named_modules

    def trace(*args, **kw):
        for name, item in original(*args, **kw):
            visited.append(item)
            yield name, item

    monkeypatch.setattr(layers[-1].role, "named_modules", trace)
    joint._paired_layers(engine.model, layers, "member", "default")
    assert visited == [layers[-1].role]


def gdn_block(torch):
    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Linear(4, 8, bias=False)
            self.scale = 0

        def get_base_layer(self):
            return self.dense

        def forward(self, x):
            return self.dense(x) + self.scale * x.repeat(1, 1, 2)

    return SimpleNamespace(
        input_layernorm=torch.nn.LayerNorm(4).eval(),
        linear_attn=SimpleNamespace(in_proj_qkv=Wrapped().eval(), in_proj_z=torch.nn.Linear(4, 4).eval()),
    )


def test_gdn_pair_keeps_each_padding_mask_and_adapter(torch_cpu):
    torch = torch_cpu
    block = gdn_block(torch)
    attn = block.linear_attn
    inputs = [
        (torch.randn(2, 3, 4), {"attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}),
        (torch.randn(1, 5, 4), {}),
    ]

    def mask(x, m):
        return x if m is None else x * m.unsqueeze(-1)

    def project():
        for scale, (x, kw) in enumerate(inputs, 1):
            attn.in_proj_qkv.scale = scale
            y = mask(block.input_layernorm(x), kw.get("attention_mask"))
            yield attn.in_proj_qkv(y), attn.in_proj_z(y)

    with torch.inference_mode():
        expected = list(project())
        checks = []
        with joint._gdn_inputs(torch, block, *inputs, mask, checks):
            actual = list(project())
        assert checks and torch.stack(checks).all()
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, b)
        assert all("forward" not in vars(m) for m in (block.input_layernorm, *joint._gdn_bases(torch, attn)))


@pytest.mark.parametrize("fault", ["shape", "omitted", "duplicate", "interrupted", "hook", "values"])
def test_gdn_rejects_drift_and_restores_scoped_overrides(torch_cpu, fault):
    torch = torch_cpu
    block = gdn_block(torch)
    x = torch.randn(1, 3, 4)
    attn = block.linear_attn
    bases = joint._gdn_bases(torch, attn)
    if fault == "hook":
        attn.in_proj_z.register_forward_pre_hook(lambda *args: None)
    checks = []
    with torch.inference_mode(), pytest.raises(RuntimeError):
        with joint._gdn_inputs(torch, block, (x, {}), (x, {}), lambda y, _: y, checks):
            for _ in range(2):
                y = block.input_layernorm(x)
                attn.in_proj_qkv(y[:, :1] if fault == "shape" else y)
                if fault == "interrupted":
                    raise RuntimeError("interrupted")
                if fault != "omitted":
                    attn.in_proj_z(y + 1 if fault == "values" else y)
            if fault == "duplicate":
                attn.in_proj_z(y)
        joint._verify_inputs(torch, checks)
    assert all("forward" not in vars(m) for m in (block.input_layernorm, *bases))


def test_gdn_drift_discards_both_readouts_and_allows_clean_retry(torch_cpu):
    torch = torch_cpu

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            tiny = gdn_block(torch)
            self.input_layernorm = tiny.input_layernorm
            self.linear_attn = tiny.linear_attn
            self.mlp = torch.nn.ReLU()

        def forward(self, x, *, drift):
            y = self.input_layernorm(x)
            qkv = self.linear_attn.in_proj_qkv(y)
            z = self.linear_attn.in_proj_z(y + 1 if drift else y)
            return x + self.mlp(qkv[..., :4] + z)

    block = Block().eval()
    left, right = torch.randn(1, 2, 4), torch.randn(2, 3, 4)

    @torch.inference_mode()
    def run(x, drift=False):
        return block(x, drift=drift)

    def pair(drift):
        return joint._interleave(torch, [block], [[]], lambda: run(left), lambda: run(right, drift),
                                 timeout=1, gdn_mask=lambda y, _: y)

    with pytest.raises(RuntimeError, match="GDN input changed"):
        pair(True)
    modules = (block, block.mlp, block.input_layernorm, *joint._gdn_bases(torch, block.linear_attn))
    assert all("forward" not in vars(m) for m in modules)
    assert not any(t.name == "lamp-direction" for t in threading.enumerate())
    torch.testing.assert_close(pair(False), (run(left), run(right)))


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


@pytest.mark.parametrize("adapt_output,fault", [
    (False, None), (True, None), (False, "other"), (True, "other"), (True, "output")
])
def test_paired_output_uses_original_adapters_and_cleans_up(torch_cpu, adapt_output, fault):
    torch = torch_cpu

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(4, 4, bias=False)
            self._active_adapter = ["purpose"]

        @property
        def active_adapters(self):
            return self._active_adapter

        def get_base_layer(self):
            return self.base

        def forward(self, x):
            if fault == "output" and self.active_adapters == ["scene_intent"]:
                raise ValueError("output")
            return self.base(x) + (x if self.active_adapters == ["purpose"] else -x)

    adapted = Projection().eval()
    out = adapted if adapt_output else adapted.base
    norm = torch.nn.LayerNorm(4).eval()
    block = SimpleNamespace(linear_attn=SimpleNamespace(out_proj=out), post_attention_layernorm=norm,
                            mlp=torch.nn.Linear(4, 4).eval())
    lanes = [(torch.ones(1, n, 4) * n, {}) for n in (7, 5)]
    active = False

    def original(x):
        if active and fault == "other" and adapted.active_adapters == ["scene_intent"]:
            raise ValueError("other")
        features = x + (1 if adapted.active_adapters == ["purpose"] else -1)
        residual = x + out(features)
        return residual + block.mlp(block.post_attention_layernorm(residual))

    with torch.inference_mode():
        if not fault:
            first = original(lanes[0][0])
            adapted._active_adapter = ["scene_intent"]
            second = original(lanes[1][0])
            adapted._active_adapter = ["purpose"]
        active = True
        args = torch, block, original, [adapted], *lanes, ("purpose", "scene_intent")
        if fault:
            with pytest.raises(ValueError, match=fault):
                joint._gdn_pair(*args)
        else:
            a, b = joint._gdn_pair(*args)
            torch.testing.assert_close(a, first)
            torch.testing.assert_close(b, second)
        assert adapted.active_adapters == ["purpose"]
        assert all("forward" not in vars(m) for m in (adapted, adapted.base, norm, block.mlp))


@pytest.mark.parametrize("roles,left_rows,right_rows,full_inputs", [
    (("purpose", "scene_intent"), 1, 1, False),
    (("member", "default"), 2, 1, False),
    (("member", "default"), 1, 3, False),
    (("member", "default"), 2, 3, True),
])
def test_only_three_direction_rows_batch_self_attention_inputs(torch_cpu, monkeypatch, roles, left_rows,
                                                               right_rows, full_inputs):
    torch = torch_cpu
    left, right = (torch.ones(left_rows, 5, 4), {}), (torch.ones(right_rows, 3, 4), {})
    layer = SimpleNamespace(mlp=torch.nn.ReLU())
    calls = []

    def inputs(*args, member_inputs=False, reuse_mask=False):
        assert not reuse_mask
        calls.append(member_inputs)
        return nullcontext()

    monkeypatch.setattr(joint, "_gdn_inputs", inputs)
    with torch.inference_mode():
        joint._combine(torch, layer, lambda x: x + layer.mlp(x), [], left, right, roles, paired_prefill=True)
    assert calls == [full_inputs]


@pytest.mark.parametrize("change", ["none", "members", "remaining", "choice_order", "identity", "label", "prompt", "disabled"])
def test_repeated_scope_checks_exact_current_partition_once(change):
    from copy import deepcopy

    from home_room_selection import (
        family_review_questions,
        group_scope_question,
        power_group_check,
        room_power_groups,
    )

    raw = "  请关掉所有灯带 "
    room = {"devices": group_devices()}
    groups = room_power_groups(room)
    selected, pair = family_review_questions(raw, groups)
    full = power_group_check(raw, room, groups, selected, True)
    spec = group_scope_question(raw, True)
    seen = []

    def score(specs, role, ballot):
        assert specs[:3] == (spec, *pair) and role == "default"
        seen.append(len(specs))
        # The last vote must never be inferred from the prior call.
        return iter([True, "narrow", "narrow", "different"][:len(specs)]), 37

    scorer = SimpleNamespace(args=SimpleNamespace(joint_group_check=True), option_votes=score)
    initial = joint.GroupSchedule(scorer, raw, room)
    assert initial.scope(scorer, spec) is None
    initial.requested = initial.used_members = True
    assert initial.family(pair) is None
    assert initial.scope(scorer, full) is None
    initial.finish()
    scorer.args.joint_group_check = change != "disabled"
    plan = joint.GroupSchedule(scorer, raw, room)
    scope, ms = plan.scope(scorer, spec)
    assert next(scope) is True and ms == 37 and plan.pending_check is None
    plan.requested = plan.used_members = True
    votes, ms = plan.family(pair)
    assert next(votes) == "narrow" and ms == 0 and plan.pending_check is None
    assert list(votes) == ["narrow"]
    assert seen == [3 if change == "disabled" else 4]
    state, q, opts = deepcopy(full)
    if change == "members":
        state["将被操作的全部设备"].reverse()
    elif change == "remaining":
        state["其余会保持原状的灯"].pop()
    elif change == "choice_order":
        opts = dict(reversed(opts.items()))
    elif change == "identity":
        room["devices"][3]["display_name"] = "壁灯"
    elif change == "label":
        room["devices"][1]["label"] = "a-different-id"
    elif change == "prompt":
        state["员工原话"] = raw.strip()
    answer = plan.scope(scorer, (state, q, opts))
    if change == "none":
        result, elapsed = answer
        assert list(result) == ["different"] and elapsed == 0
    else:
        assert answer is None
    assert plan.pending_check is None and plan.scope(scorer, full) is None


def test_unused_check_not_prepared_again():
    from home_room_selection import family_review_questions, group_scope_question, room_power_groups

    raw = "打开所有灯带"
    room = {"devices": group_devices()}
    _, pair = family_review_questions(raw, room_power_groups(room))
    scope = group_scope_question(raw, False)
    seen = []

    def score(specs, *a, **kw):
        seen.append(len(specs))
        return iter([True, "wide", "narrow"]), 5

    scorer = SimpleNamespace(args=SimpleNamespace(joint_group_check=True), option_votes=score)
    plan = joint.GroupSchedule(scorer, raw, room)
    plan.requested = plan.used_members = plan.used_family = True
    assert plan.scope(scorer, plan._candidate_check()) is None
    plan.finish()
    for _ in range(2):
        plan = joint.GroupSchedule(scorer, raw, room)
        assert next(plan.scope(scorer, scope)[0])
        plan.requested = plan.used_members = True
        assert list(plan.family(pair)[0]) == ["wide", "narrow"]
        plan.finish()
    assert seen == [4, 3]


@pytest.mark.parametrize("fault", [None, "owner", "family", "check", "early", "short", "wrong_order", "foreign"])
def test_three_separate_batches_use_one_stream_and_restore_every_override(torch_cpu, monkeypatch, fault):
    torch = torch_cpu
    engine, adapters, _, _, score, layers = tiny_model(torch)
    adapters.select("default")
    adapters.gdn_mask = object()
    adapters.paired_prefill = True
    scorer = SimpleNamespace(engine=engine, room_adapters=adapters)
    rows = [3, 5, 11, 7]
    expected = score(engine, rows)[0]
    calls = []

    def combine(runtime, block, roles, lanes, mask, checks):
        assert runtime is torch and mask is adapters.gdn_mask
        assert [len(x) for x, _ in lanes] == [1, 2, 1]
        assert all(m.active_adapters == ["default"] for m in roles)
        calls.append(block.i)
        return [type(block).forward(block, x, **params) for x, params in lanes]

    def run(engine, batch):
        if fault == "short" and batch == [7]:
            score(engine, batch)
            return [], 0
        if fault == "early" and batch == [5, 11]:
            return [], 0
        if fault == "wrong_order" and batch == [7]:
            with torch.inference_mode():
                layers[1](torch.ones(1), offset=2)
        out = score(engine, batch)
        if (fault == "family" and batch == [5, 11] or fault == "owner" and batch == [3]
                or fault == "check" and batch == [7]):
            raise ValueError("interrupted")
        return out

    monkeypatch.setattr(joint, "_check_block", combine)
    if fault == "foreign":
        adapters.select("member")
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            joint._score_checked_scope(scorer, rows, run)
    else:
        actual, ms = joint._score_checked_scope(scorer, rows, run)
        assert actual == expected and ms > 0 and calls == list(range(32))
    assert not joint._exclusive.locked()
    assert not any(t.name in ("lamp-family", "lamp-check") for t in threading.enumerate())
    assert all("forward" not in vars(layer) for layer in layers)
    adapters.select("default")
    assert joint._score_checked_scope(scorer, rows, score)[0] == expected

@pytest.mark.parametrize("linear", [True, False])
def test_check_block_preserves_separate_padded_rows(torch_cpu, monkeypatch, linear):
    torch = torch_cpu

    def mask(x, m):
        return x if m is None else x * m.unsqueeze(-1)

    block = gdn_block(torch)
    block.mlp = torch.nn.Linear(4, 4).eval()
    block.post_attention_layernorm = torch.nn.LayerNorm(4).eval()
    if linear:
        projections = block.linear_attn

        class Attention:
            in_proj_qkv = projections.in_proj_qkv
            in_proj_z = projections.in_proj_z

            def __call__(self, hidden_states, cache_params, attention_mask):
                assert cache_params is None
                x = mask(hidden_states, attention_mask)
                return self.in_proj_qkv(x)[..., :4] + self.in_proj_z(x)

        block.linear_attn = Attention()
    else:
        del block.linear_attn
        block.self_attn = lambda hidden_states, attention_mask: (mask(hidden_states, attention_mask), None)
    monkeypatch.setattr(joint, "_direct_prefill", lambda b, paired: paired and b is block)
    lanes = [(torch.randn(n, length, 4), {"attention_mask": torch.arange(length).repeat(n, 1) > i})
             for i, (n, length) in enumerate(((1, 5), (2, 3), (1, 7)))]
    with torch.inference_mode():
        expected = []
        for x, kw in lanes:
            states = block.input_layernorm(x)
            z = block.linear_attn(states, None, kw["attention_mask"]) if linear else mask(states, kw["attention_mask"])
            y = x + z
            expected.append(y + block.mlp(block.post_attention_layernorm(y)))
        checks = []
        actual = joint._check_block(torch, block, [], lanes, mask, checks)
        joint._verify_inputs(torch, checks)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b)
        with pytest.raises(RuntimeError):
            joint._check_block(torch, block, [SimpleNamespace(active_adapters=["member"])], lanes, mask, [])


def reused_tiny(torch, *, staged=False, compact=False, one_hour=False, eight_hours=False, on_repeat=False,
                sixteen_entries=False):
    engine, adapters, left, right, score, layers = tiny_model(torch)
    root = engine.model.get_base_model()

    class Input(torch.nn.Module):
        def forward(self, **kwargs):
            pass

    root.model = Input()
    root.model.language_model = SimpleNamespace(layers=layers)
    adapters.layer_reuse = store = joint.LayerReuse(
        engine.model, staged=staged, compact=compact, one_hour=one_hour, eight_hours=eight_hours, on_repeat=on_repeat,
        sixteen_entries=sixteen_entries)
    calls = []
    values = {"token": 1, "offset": 0, "mask": 1}
    counts = [0] * len(layers)
    cls = type(layers[0])
    original_forward = cls.forward

    def record(self, *args, **kwargs):
        counts[self.i] += 1
        return original_forward(self, *args, **kwargs)
    cls.forward = record

    def traced(current, rows):
        with torch.inference_mode():
            kwargs = dict(input_ids=torch.tensor([rows]) * values["token"],
                          position_ids=torch.tensor([rows]) + values["offset"],
                          attention_mask=torch.ones((1, len(rows)), dtype=torch.long) * values["mask"])
            if values.get("extra"):
                kwargs["foreign_state"] = True
            root.model(**kwargs)
        calls.append(len(rows))
        output = score(current, rows)
        if values.get("fail") and rows is left:
            raise ValueError("incomplete test observation")
        return output

    def run():
        counts[:] = [0] * len(counts)
        calls.clear()
        try:
            return joint.score_pair(engine, adapters, left, right, traced)[:2]
        finally:
            assert not root.model._forward_pre_hooks
            check_idle(layers, adapters)

    return run, counts, values, calls, store, left, layers


@pytest.mark.parametrize("compact,expected", [(False, [0, 14, 15, 22, 23, 30, 31]), (True, [0, 30, 31])])
def test_paired_exact_hits_only_exchange_at_live_blocks_and_restores(torch_cpu, monkeypatch, compact, expected):
    exchanges = []
    previous = joint._LayerPass.previous

    def probe(self, index, lanes):
        exchanges.append(index)
        return previous(self, index, lanes)

    monkeypatch.setattr(joint._LayerPass, "previous", probe)
    run, _, keys, _, _, _, _ = reused_tiny(torch_cpu, staged=True, compact=compact)
    first = run()
    assert exchanges == list(range(32))
    exchanges.clear()
    assert run() == first
    assert exchanges == expected
    exchanges.clear()
    keys["token"] = 9
    run()
    assert exchanges == list(range(32))


@pytest.mark.parametrize("bad_lane", [None, 0, 1, 2])
def test_cached_group_keeps_each_lane_in_order_and_releases_workers(torch_cpu, monkeypatch, bad_lane):
    torch = torch_cpu
    engine, adapters, _, _, score, layers = tiny_model(torch)
    adapters.select("default")
    adapters.gdn_mask = object()
    adapters.paired_prefill = True
    scorer = SimpleNamespace(engine=engine, room_adapters=adapters)
    root = engine.model.get_base_model()

    class Input(torch.nn.Module):
        def forward(self, **kwargs):
            pass

    root.model = Input()
    root.model.language_model = SimpleNamespace(layers=layers)
    adapters.layer_reuse = joint.LayerReuse(engine.model, staged=True, compact=True)
    rows = [3, 5, 11, 7]
    expected = score(engine, rows)[0]
    calls, exchanges = [], []
    previous = joint._LayerPass.previous

    def probe(self, index, lanes):
        exchanges.append(index)
        return previous(self, index, lanes)

    def combine(runtime, block, roles, lanes, mask, checks):
        calls.append(block.i)
        return [type(block).forward(block, x, **params) for x, params in lanes]

    def trace(current, batch):
        with torch.inference_mode():
            root.model(input_ids=torch.tensor([batch]))
            if fail and batch == (rows[:1], rows[1:3], rows[3:])[bad_lane]:
                x = layers[0](torch.tensor(batch, dtype=torch.float32).reshape(-1, 1, 1), offset=2)
                layers[2](x, offset=2)
                pytest.fail("an out-of-order passthrough was accepted")
        return score(current, batch)

    monkeypatch.setattr(joint._LayerPass, "previous", probe)
    monkeypatch.setattr(joint, "_check_block", combine)
    fail = False
    assert joint._score_checked_scope(scorer, rows, trace)[0] == expected
    assert calls == exchanges == list(range(32))
    if bad_lane is not None:
        fail = True
        with pytest.raises(RuntimeError, match="family check"):
            joint._score_checked_scope(scorer, rows, trace)
        assert not joint._exclusive.locked()
        assert not any(t.name in ("lamp-family", "lamp-check") for t in threading.enumerate())
        assert all("forward" not in vars(layer) for layer in layers)
        fail = False
    calls.clear()
    exchanges.clear()
    assert joint._score_checked_scope(scorer, rows, trace)[0] == expected
    assert calls == [31] and exchanges == [0, 30, 31]
    assert not root.model._forward_pre_hooks


def test_reuse_runs_both_scoring_heads_and_all_attribution_layers(torch_cpu):
    run, counts, flags, calls, store, left, layers = reused_tiny(torch_cpu)
    first = run()
    assert all(counts) and len(store.entries) == 1
    assert first == run() and not any(counts[:15]) and all(counts[15:])
    assert len(calls) == 2
    left.reverse()
    assert run() != first and all(counts)
    left.reverse()
    assert run() == first and not any(counts[:15])
    layers[3].register_buffer("change", torch_cpu.ones(1))
    assert run() == first and all(counts)
    layers[3].change.add_(1)
    assert run() == first and all(counts)


@pytest.mark.parametrize("key", ["token", "offset", "mask", "extra"])
def test_reuse_compares_real_model_inputs(torch_cpu, key):
    run, counts, flags, _, store, *_ = reused_tiny(torch_cpu)
    run()
    flags[key] = 3
    run()
    assert all(counts)
    run()
    assert bool(counts[0]) is (key == "extra")
    assert len(store.entries) == (1 if key == "extra" else 2)


def test_repeat_admission_defers_capture_but_checks_tokens_and_adapters(torch_cpu):
    run, counts, flags, calls, store, left, layers = reused_tiny(
        torch_cpu, staged=True, compact=True, on_repeat=True)
    first = run()
    assert all(counts) and not store.entries and store.signature is None
    assert len(store.recent) == 1 and all(type(k) is bytes and len(k) == 32 for k in store.recent)
    assert run() == first and all(counts) and len(store.entries) == 1
    assert run() == first and not counts[0] and counts[-1] and len(calls) == 2
    flags["token"] = 2
    run()
    assert all(counts)
    run()
    assert not counts[0]
    layers[4].register_buffer("changed", torch_cpu.ones(1))
    run()
    assert all(counts)
    left.reverse()
    assert run() != first and all(counts) and len(store.recent) == 2


def test_repeated_group_hint_still_requires_matching_inputs(torch_cpu):
    run, counts, flags, calls, store, _, _ = reused_tiny(torch_cpu, staged=True, compact=True, on_repeat=True)
    collect = store.collect

    def scheduled(names, batches, *, scheduled_repeat):
        assert not scheduled_repeat
        return collect(names, batches, scheduled_repeat=True)

    store.collect = scheduled
    first = run()
    assert all(counts) and len(store.entries) == 1 and not store.recent
    assert first == run() and not counts[0] and counts[-1] and len(calls) == 2
    flags["mask"] = 2
    run()
    assert all(counts)
    run()
    assert not counts[0]
    flags["offset"] = 1
    run()
    assert all(counts)


def test_repeat_admission_expires_without_refresh_and_is_bounded(torch_cpu, monkeypatch):
    run, counts, _, _, store, *_ = reused_tiny(torch_cpu, on_repeat=True)
    clock = [0.]
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=joint.time.perf_counter))
    run()
    run()
    assert len(store.entries) == 1
    clock[0] = 59
    run()
    assert not counts[0]
    clock[0] = 60
    run()
    assert all(counts) and not store.entries
    store.capacity = 1
    for i in range(9):
        assert not store.collect(("default",) * 3, ([i], [1, 2], [3]))
    assert len(store.recent) == 8
    assert store.collect(("default",) * 3, ([8], [1, 2], [3]))
    assert not store.collect(("default",) * 3, ([0], [1, 2], [3]))
    assert not store.collect(("default",) * 3, ([8], [2, 1], [3]))
    assert not store.collect(("member",) * 3, ([8], [1, 2], [3]))


def test_failed_readout_cannot_publish_an_intermediate(torch_cpu):
    run, counts, flags, _, store, *_ = reused_tiny(torch_cpu)
    flags["fail"] = True
    with pytest.raises(ValueError, match="incomplete test"):
        run()
    assert not store.entries
    flags["fail"] = False
    run()
    assert all(counts) and len(store.entries) == 1


def test_layer_reuse_expiry_and_capacity(torch_cpu, monkeypatch):
    run, counts, flags, _, store, *_ = reused_tiny(torch_cpu)
    clock = [0.]
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=joint.time.perf_counter))
    store.capacity = 1
    run()
    clock[0] = 59
    run()
    assert not counts[0]
    clock[0] = 60
    run()
    assert counts[0]
    flags["token"] = 2
    run()
    assert len(store.entries) == 1
    flags["token"] = 1
    run()
    assert counts[0]
    clock[0] = 121
    store.budget = 1
    run()
    assert not store.entries


@pytest.mark.parametrize("extended, limit", [(False, 12), (True, 16)])
def test_mixed_activation_capacity_does_not_refresh_or_expand_admission(torch_cpu, monkeypatch, extended, limit):
    run, counts, flags, _, store, *_ = reused_tiny(
        torch_cpu, staged=True, compact=True, eight_hours=True, sixteen_entries=extended)
    clock = [0.]
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=joint.time.perf_counter))
    assert (store.capacity, store.budget, store.max_entry) == (limit, 96 * 2**20, 24 * 2**20)
    for token in range(1, 14):
        flags["token"] = token
        run()
        assert counts[0]
    flags["token"] = 1
    run()
    assert bool(counts[0]) is (not extended)
    assert counts[31] and len(store.entries) == min(limit, 13)
    for token in range(14, 18):
        flags["token"] = token
        run()
    assert len(store.entries) == limit
    clock[0] = store.lifetime - 1
    run()
    assert not counts[0]
    clock[0] = 8 * 3600
    run()
    assert counts[0] and len(store.entries) == 1
    store.recent = {}
    for i in range(110):
        assert not store.collect(("purpose",), ([i],))
    assert len(store.recent) == 96


def test_mixed_activation_byte_limit_still_evicts_oldest(torch_cpu):
    run, counts, flags, _, store, *_ = reused_tiny(torch_cpu, staged=True, compact=True, sixteen_entries=True)
    run()
    first = next(iter(store.entries))
    store.budget = store.entries[first][1] * 2
    for token in (2, 3):
        flags["token"] = token
        run()
    assert len(store.entries) == 2 and first not in store.entries
    assert sum(entry[1] for entry in store.entries.values()) == store.budget
    flags["token"] = 1
    run()
    assert counts[0]


@pytest.mark.parametrize("options", [{"compact": False}, {"sixteen_entries": 1}])
def test_mixed_activation_slots_require_explicit_compact_mode(options):
    with pytest.raises(ValueError, match="compact"):
        joint.LayerReuse(None, **{"staged": True, "compact": True, "sixteen_entries": True, **options})


def test_staged_reuse_recomputes_both_attribution_layers_and_the_final_block(torch_cpu):
    run, counts, _, calls, store, _, layers = reused_tiny(torch_cpu, staged=True)
    hooks = []
    # The queued owner and the sibling may report a block in either
    # order. Require exact features and layer order separately on both.
    owner = threading.current_thread()
    outputs = {True: [], False: []}

    def observe(index):
        def record(block, args, result):
            lane = threading.current_thread() is owner
            outputs[lane].append((index, tuple(result.flatten().tolist())))
        return record

    try:
        for index in (15, 23, 31):
            hooks.append(layers[index].register_forward_hook(observe(index)))
        first = run()
        assert all(counts)
        saved = outputs
        for lane, size in ((True, 2), (False, 3)):
            assert [(index, len(row)) for index, row in saved[lane]] == [(i, size) for i in (15, 23, 31)]
        outputs = {True: [], False: []}
        assert first == run() and saved == outputs
        assert [i for i, n in enumerate(counts) if n] == [15, 23, 31]
        assert calls == [2, 3]
        _, size, packed = next(iter(store.entries.values()))
        assert len(packed) == 6 and size == sum(h.element_size() * h.numel() for h in packed)
    finally:
        for handle in hooks:
            handle.remove()


@pytest.mark.parametrize("index", [0, 14, 15, 22, 23, 29, 30])
def test_staged_reuse_discards_all_lanes_after_change(torch_cpu, index):
    run, counts, _, _, store, _, layers = reused_tiny(torch_cpu, staged=True)
    layers[index].register_buffer("revision", torch_cpu.ones(1))
    reference = run()
    assert len(store.entries) == 1
    assert run() == reference and not counts[0]
    layers[index].revision.add_(1)
    assert run() == reference and all(counts)


def test_staged_entry_is_complete_or_omitted(torch_cpu):
    run, counts, flags, _, store, _, _ = reused_tiny(torch_cpu, staged=True)
    store.max_entry = 59  # Three pairs of (2 + 3) float32 values take 60 bytes.
    first = run()
    assert not store.entries and run() == first and all(counts)
    store.max_entry = 60
    flags["fail"] = True
    with pytest.raises(ValueError, match="incomplete test"):
        run()
    assert not store.entries
    flags["fail"] = False
    assert run() == first and all(counts)
    assert run() == first and not counts[0]
    key, (when, size, saved) = next(iter(store.entries.items()))
    store.entries[key] = when, size, saved[:-1]
    assert run() == first and all(counts)
    assert len(store.entries[key][2]) == 6
    assert run() == first and not counts[0]
    store.entries[key] = when, size, (*saved[:-1], saved[-1][:1])
    assert run() == first and all(counts)
    assert run() == first and not counts[0]


@pytest.mark.parametrize("key", ["token", "offset", "mask", "extra"])
def test_staged_reuse_requires_fresh_matching_inputs(torch_cpu, key):
    run, counts, flags, _, _, _, _ = reused_tiny(torch_cpu, staged=True)
    run()
    flags[key] = 5
    run()
    assert all(counts)
    run()
    assert bool(counts[0]) is (key == "extra")


@pytest.mark.parametrize("key", ["compact", "one_hour"])
def test_extended_activation_modes_require_staging(torch_cpu, key):
    with pytest.raises(ValueError, match="requires staged"):
        reused_tiny(torch_cpu, **{key: True})


def test_compact_member_reuse_keeps_final_block_and_both_heads(torch_cpu):
    run, counts, fields, calls, store, left, layers = reused_tiny(torch_cpu, staged=True, compact=True)
    expected = run()
    assert store.lifetime == 60
    assert all(counts)
    _, nbytes, saved = next(iter(store.entries.values()))
    assert nbytes == 20 and len(saved) == 2
    assert run() == expected and calls == [2, 3]
    assert [i for i, n in enumerate(counts) if n] == [31]
    fields["mask"] = 0
    assert run() == expected and all(counts)
    fields["mask"] = 1
    left.reverse()
    assert run() != expected and all(counts)
    left.reverse()
    layers[30].register_buffer("revision", torch_cpu.ones(1))
    assert run() == expected and all(counts)


def test_compact_reuse_never_skips_observed_blocks(torch_cpu):
    run, counts, _, _, store, _, layers = reused_tiny(torch_cpu, staged=True, compact=True)
    expected = run()
    assert run() == expected and not counts[0]
    owner = threading.current_thread()
    seen = {}

    def record(block, args, output):
        lane = threading.current_thread() is owner
        assert lane not in seen
        seen[lane] = output.tolist()

    hook = layers[15].register_forward_hook(record)
    try:
        assert run() == expected and all(counts)
        assert len(store.entries) == 2
        baseline = seen.copy()
        seen.clear()
        assert run() == expected and baseline == seen and len(seen) == 2
        assert [i for i, n in enumerate(counts) if n] == [15, 23, 31]
    finally:
        hook.remove()
    seen = []
    hook = layers[7].register_forward_pre_hook(lambda b, a: seen.append(a[0].tolist()))
    try:
        for _ in range(2):
            assert run() == expected and all(counts)
        assert len(seen) == 4 and len(store.entries) == 2
    finally:
        hook.remove()
    assert run() == expected and [i for i, n in enumerate(counts) if n] == [31]


@pytest.mark.parametrize("options", [
    {"compact": False}, {"one_hour": True}, {"eight_hours": 1}, {"staged": False},
])
def test_eight_hour_window_is_explicit_and_exclusive(options):
    with pytest.raises(ValueError):
        joint.LayerReuse(None, **{"staged": True, "compact": True, "eight_hours": True, **options})


def test_compact_eight_hour_window_expires_from_insertion(torch_cpu, monkeypatch):
    run, counts, _, _, store, *_ = reused_tiny(torch_cpu, staged=True, compact=True, eight_hours=True)
    clock = [0.]
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=joint.time.perf_counter))
    assert store.capacity == 12 and store.budget == 96 * 1024 * 1024
    expected = run()
    for now in (3600, 18000, 28799.99):
        clock[0] = now
        assert run() == expected and not counts[0] and counts[31]
    clock[0] = 28800
    assert run() == expected and all(counts)
    assert len(store.entries) == 1


def test_compact_opt_in_hour_is_not_renewed_by_hits(torch_cpu, monkeypatch):
    run, counts, _, _, store, *_ = reused_tiny(torch_cpu, staged=True, compact=True, one_hour=True)
    clock = [0.]
    monkeypatch.setattr(joint, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=joint.time.perf_counter))
    assert store.capacity == 12 and store.budget == 96 * 1024 * 1024
    expected = run()
    for now in (61, 900, 3599.9):
        clock[0] = now
        assert run() == expected and not counts[0]
    clock[0] = 3600
    assert run() == expected and all(counts)
    assert len(store.entries) == 1


@pytest.mark.parametrize("change", [
    "none", "skip", "class_order", "class_device", "family_order", "members", "unused", "choice_order", "device",
])
def test_staged_group_rechecks_the_requested_rows_and_consumes_them_once(change):
    from copy import deepcopy

    from home_room_selection import (
        group_device_class_question,
        group_scope_question,
        lamp_direction_question,
    )

    text = "  请关闭所有灯带  "
    room = {"devices": group_devices()}
    scope = group_scope_question(text, True)
    pair = (group_device_class_question(text), lamp_direction_question(text))
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True)
    calls = []

    def evaluate(specs, role, ballot):
        assert role == "default"
        calls.append(len(specs))
        if len(calls) == 1:
            assert specs == (scope, *pair)
            return iter((True, "lamp", "turn_off")), 19
        assert specs == (*ballot._family(), ballot._candidate_check())

        def answers():
            yield "narrow"
            yield "narrow"
            assert change == "none", "unexpected consumption of an unused final decision"
            yield "different"

        return answers(), 13

    scorer = SimpleNamespace(args=args, option_votes=evaluate)
    plan = joint.GroupSchedule(scorer, text, room)
    full = deepcopy(plan._candidate_check())
    assert plan.scope(scorer, full) is None
    vote, cost = plan.scope(scorer, scope)
    assert next(vote) and cost == 19 and calls == [3]
    assert plan.scope(scorer, scope) is None
    if change == "skip":
        plan.finish()
        assert not scorer._group_schedules
        return
    plan.requested = True
    if change == "class_device":
        room["devices"][1]["label"] = "replaced"
    held = plan.take_class(pair[::-1] if change == "class_order" else pair)
    assert plan.take_class(pair) is None
    if change.startswith("class_"):
        assert held is None and not plan.staged
        return
    assert list(held[0]) == ["lamp", "turn_off"] and held[1] == 0
    family = plan._family()
    assert plan.family(family, scorer) is None and len(calls) == 1
    plan.used_members = True
    if change == "family_order":
        assert plan.family(family[::-1], scorer) is None and len(calls) == 1
        return
    votes, cost = plan.family(family, scorer)
    assert calls == [3, 3] and cost == 13 and plan.pending_check is None
    assert next(votes) == "narrow" and plan.pending_check is None
    assert next(votes) == "narrow" and plan.pending_check is not None
    assert plan.family(family, scorer) is None
    if change == "unused":
        plan.finish()
        assert not plan.used_check
        return
    if change == "members":
        full[0]["将被操作的全部设备"].reverse()
    elif change == "choice_order":
        full = (*full[:2], dict(reversed(full[2].items())))
    elif change == "device":
        room["devices"][2]["demo_lamp"] = False
    answer = plan.scope(scorer, full)
    if change == "none":
        assert list(answer[0]) == ["different"] and answer[1] == 0
    else:
        assert answer is None
    assert plan.pending_check is None and plan.scope(scorer, full) is None


@pytest.mark.parametrize("category,review,action", [
    ("other", None, "clarify"), ("tie", None, "clarify"), ("lamp", "different", "clarify"),
    ("lamp", "exact", "turn_off"), ("lamp", "tie", "clarify"),
])
def test_staged_group_uses_model_class_and_preserves_final_veto(monkeypatch, category, review, action):
    from home_decision_provider import Scorer
    from home_room_selection import group_scope_question, select_power_group

    text = "  把灯带都关上吧  "
    snapshot = dict(devices=group_devices(), observed_at="fixture", completed_power_changes=[], latest_change=None)
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(joint_group_power=True, batch_group_direction=True, joint_staged_family=True,
                                  joint_group_check=True, relation_members=True, member_adapter="test",
                                  score_request_purpose=True)
    scorer.power_veto = None
    scorer.ensure_loaded = lambda: None
    scorer.room_adapters = SimpleNamespace(select=lambda _: None)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="prior"))
    calls = []

    def route(raw, room, *args, direction_pair, member_batch, use_member_direction, **kwargs):
        choose = args[-1]
        grouped, cost = choose(*group_scope_question(raw, True))
        assert grouped and cost == 11
        out = select_power_group(raw, room, choose, member_batch=member_batch,
                                 use_member_direction=use_member_direction, direction_pair=direction_pair)
        out["inference_ms"] += cost
        return out

    def score(engine, rows):
        assert len(rows) == 2 and "已登记灯具" in rows[0][0]
        calls.append("members")
        return [[1, 0, 0, 0], None], 8

    def together(engine, adapters, left, right, score, roles):
        assert roles == ("default", "default") and len(left) == 1 and len(right) == 2
        if not calls:
            calls.append("scope")
            assert left[0][0] == {"用户原话": text}
            if category == "tie":
                return [[0, 1]], [[0.5, 0.5, 0, 0, 0], None], 11
            if category == "other":
                return [[0, 1]], [[0, 0, 0, 0, 1], None], 11
            return [[0, 1]], [[1, 0, 0, 0, 0], [0, 1, 0]], 11
        assert calls == ["scope", "members"]
        assert left[0][0]["将被操作的全部设备"] == ["灯带1", "灯带2"]
        assert all("同类灯" in r[0] for r in right)
        calls.append("family")
        assert len(left[0][1]["options"]) == 2
        result = {"different": [0, 1], "exact": [1, 0], "tie": [0.5, 0.5]}
        return [result[review]], [[1, 0], [0, 1]], 13

    monkeypatch.setattr("home_room_request_purpose.select_purpose_action", route)
    monkeypatch.setattr("home_target_score.score_option_rows", score)
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    monkeypatch.setattr(joint, "_score_roles", together)
    advice = scorer.observed_room(text, snapshot)
    assert advice["action"] == action and not advice["executed"]
    assert calls == (["scope", "members", "family"] if review else ["scope"])
    assert advice["inference_ms"] == (32 if review else 11)
    assert scorer.engine.template.truncation_strategy == "prior"


@pytest.mark.parametrize("category,review,action", [
    ("other", None, "clarify"), ("tie", None, "clarify"), ("lamp", "different", "clarify"),
    ("lamp", "exact", "turn_off"), ("lamp", "tie", "clarify"),
    ("lamp", "remainder", "turn_off"), ("lamp", "disagree", "clarify"),
    ("lamp", "subset", "turn_off"),
])
def test_whole_group_keeps_the_check_independent_of_unneeded_references(monkeypatch, category, review, action):
    from home_decision_provider import Scorer
    from home_room_selection import group_scope_question, select_power_group

    remainder = review in ("remainder", "disagree", "subset")
    text = "除了筒灯，别的灯关了吧" if remainder else "  把灯全关上吧  "
    snapshot = dict(devices=group_devices(), observed_at="fixture", completed_power_changes=[], latest_change=None)
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(joint_group_power=True, batch_group_direction=True, joint_staged_family=True,
                                  joint_whole_review=True, ground_room_panel=True, joint_group_check=True,
                                  relation_members=True, member_adapter="test", score_request_purpose=True)
    scorer.power_veto = object()
    scorer.lamp_task_readouts = object()
    scorer.channel_readouts = scorer.utterance_readouts = None
    scorer.named_lamp_models = (object(), object())
    reviews = []

    def retain(advice, *args):
        reviews.append(advice["action"])
        return advice

    monkeypatch.setattr("home_power_veto.review_power", retain)
    monkeypatch.setattr("home_power_veto.review_single_pause", retain)
    monkeypatch.setattr("home_action_completeness.review_lamp_advice", retain)
    scorer.ensure_loaded = lambda: None
    scorer.room_adapters = SimpleNamespace(select=lambda _: None)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="prior"))
    calls = []

    def route(raw, room, *args, direction_pair, member_batch, use_member_direction, **kwargs):
        # Exercise the actual route from the projection to the schedule.
        # An opposite power prediction must never determine the final direction.
        kwargs["named_review"].vote = "rest/on" if review == "remainder" else "room/on"
        choose = args[-1]
        grouped, cost = choose(*group_scope_question(raw, True))
        assert grouped and cost == 11
        out = select_power_group(raw, room, choose, member_batch=member_batch,
                                 use_member_direction=use_member_direction, direction_pair=direction_pair)
        out["inference_ms"] += cost
        return out

    def score(engine, rows):
        assert calls == ["scope"] and len(rows) == 2
        calls.append("class")
        if category == "tie":
            return [[0.5, 0.5, 0, 0, 0], None], 7
        if category == "other":
            return [[0, 0, 0, 0, 1], None], 7
        return [[1, 0, 0, 0, 0], [0, 1, 0]], 7

    def together(engine, adapters, left, right, score, roles):
        assert calls == ["scope", "class"] and roles == ("member", "default")
        assert len(left) == 2 and len(right) == 1
        targets = ["灯带1", "灯带2", "阅读灯"] if review == "remainder" else ["灯带1", "灯带2", "筒灯", "阅读灯"]
        assert right[0][0]["将被操作的全部设备"] == targets
        if remainder:
            reference = [int(name == "筒灯（办公室演示灯）") for name in left[1][1]["options"]]
            assert sum(reference) == 1
            calls.append("members")
            # Discard a speculative tie for the wrong list without reading its winner.
            verdict = [1, 0] if review == "remainder" else [0.5, 0.5, 0, 0]
            return [[0, 0, 1, 0], reference], [verdict], 13
        assert len(right[0][1]["options"]) == 4
        calls.append("members")
        result = {"different": [0, 1, 0, 0], "exact": [1, 0, 0, 0], "tie": [0.5, 0.5, 0, 0]}
        # "All" must not access the unused reference head.
        return [[1, 0, 0, 0], None], [result[review]], 13

    def actual_list(state, question, actions, **kwargs):
        if not calls:
            assert state == {"用户原话": text} and actions == [False, True]
            calls.append("scope")
            return True, 11
        assert review in ("disagree", "subset")
        assert state["将被操作的全部设备"] == ["灯带1", "灯带2", "阅读灯"]
        assert state["其余会保持原状的灯"] == ["筒灯"]
        calls.append("rescore")
        return ("exact" if review == "subset" else "different"), 17

    scorer.choose = actual_list
    monkeypatch.setattr("home_room_request_purpose.select_purpose_action", route)
    monkeypatch.setattr("home_target_score.score_option_rows", score)
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    monkeypatch.setattr(joint, "_score_roles", together)
    advice = scorer.observed_room(text, snapshot)
    assert advice["action"] == action and not advice["executed"]
    assert reviews == [action] * 3
    rescore = review in ("disagree", "subset")
    assert calls == (["scope", "class", "members"] if review else ["scope", "class"]) + (["rescore"] if rescore else [])
    assert advice["inference_ms"] == (31 if review else 18) + (17 if rescore else 0)
    if remainder and action == "turn_off":
        assert advice["members"] == ["L0", "L1", "L3"]
    assert scorer.engine.template.truncation_strategy == "prior"


@pytest.mark.parametrize("mutation", [
    "inventory", "options", "description", "members", "partial", "skip", "same", "label",
])
def test_lamp_review_cannot_supply_a_different_or_later_verdict(monkeypatch, mutation):
    from copy import deepcopy

    from home_room_selection import (
        group_device_class_question,
        group_scope_question,
        lamp_direction_question,
        power_group_check,
        room_power_groups,
    )

    text = "请把办公室灯都打开"
    room = {"devices": group_devices()}
    observed = []

    def score(specs, role, ballot):
        assert role == "default"
        return iter((True, "lamp", "turn_on")), 11

    def observe(specs, role, ballot):
        assert role == "member"
        ballot.response = "untouched"
        return iter(("all", None)), 13

    def classify(value):
        assert value == "untouched"
        observed.append(value)
        return [1, 0, 0, 0]

    monkeypatch.setattr("home_target_score.option_probabilities", classify)
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True, joint_whole_review=True)
    scorer = SimpleNamespace(args=args, option_votes=score, winning_action=lambda p, opts, ms: opts[p.index(1)])
    plan = joint.GroupSchedule(scorer, text, room)
    pair = group_device_class_question(text), lamp_direction_question(text)
    full = deepcopy(power_group_check(text, room, room_power_groups(room), "全部灯具", True))
    ballot = joint.GroupBallot.prepare(text, room["devices"], *pair)
    assert plan.prepare_whole(scorer, ballot.questions, "room/on") is None
    assert plan.scope(scorer, group_scope_question(text, True), "room/on") is None
    plan.requested = True
    assert plan.take_class(pair) is None
    assert plan.prepare_whole(scorer, ballot.questions, "room/on") is None
    plan.used_members = True
    scorer.option_votes = observe
    assert plan.prepare_whole(scorer, ballot.questions[:1], "room/on") is None
    if mutation == "label":
        room["devices"][-1]["label"] = "changed"
        assert plan.prepare_whole(scorer, ballot.questions, "room/on") is None
        return
    votes, cost = plan.prepare_whole(scorer, ballot.questions, "room/on")
    assert cost == 13 and next(votes) == "all" and not observed
    assert plan.prepare_whole(scorer, ballot.questions, "room/on") is None
    if mutation == "inventory":
        room["devices"].reverse()
    elif mutation == "options":
        full = (*full[:2], dict(reversed(full[2].items())))
    elif mutation == "description":
        full = (full[0], full[1] + "?", full[2])
    elif mutation == "members":
        full[0]["将被操作的全部设备"].reverse()
    elif mutation == "partial":
        full = power_group_check(text, room, room_power_groups(room), "全部灯带", True)
    elif mutation == "skip":
        plan.finish()
        assert not observed
        # The next request starts clean and can score every vote again.
        assert joint.GroupSchedule(scorer, text, room).prepared_whole is None
        return
    answer = plan.scope(scorer, full, 'room/on')
    assert not observed
    if mutation == "same":
        assert answer[1] == 0 and list(answer[0]) == ["exact"]
        assert observed == ["untouched"]
    else:
        assert answer is None
    assert plan.prepared_whole is None and plan.scope(scorer, full, "room/on") is None
    assert plan.prepare_whole(scorer, ballot.questions, "room/on") is None


@pytest.mark.parametrize("hint", ["named/on", "named/off", "hold/hold", None, "rest/off"])
def test_only_identifiable_model_scope_hints_can_start_a_list_review(hint):
    from home_room_selection import group_scope_question

    room = {"devices": group_devices()}
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True, joint_whole_review=True)
    text = "请关上办公室所有灯"
    scorer = SimpleNamespace(args=args)
    plan = joint.GroupSchedule(scorer, text, room)
    assert plan.scope(scorer, group_scope_question(text, True), hint) is None
    assert not plan.staged
    plan.requested = plan.used_members = True
    assert plan.prepare_whole(scorer, (None, None), hint) is None
    assert not plan.scored_whole


@pytest.mark.parametrize("named", ["灯带1", "筒灯"])
def test_predicted_remainder_uses_the_canonical_inventory_partition(named):
    from home_lamp_relation import subset_key
    from home_room_selection import power_group_check, room_power_groups

    room = {"devices": group_devices()}
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True, joint_whole_review=True)
    text = "保留" + named + "，余下的灯现在都开"
    plan = joint.GroupSchedule(SimpleNamespace(args=args), text, room)
    groups = room_power_groups(room)
    keep = [r for r in room["devices"] if r["display_name"] != named]
    key = next((k for k, rows in groups.items() if rows == keep), None)
    if key is None:
        lamps = {r["label"]: r["display_name"] for r in room["devices"]}
        key = subset_key(lamps, {r["label"] for r in keep})
        groups[key] = keep
    expected = power_group_check(text, room, groups, key, True)
    assert plan._whole("rest/on") == expected
    assert plan._whole("room/on") != expected
    assert plan._whole(None) is None
    assert expected[0]["其余会保持原状的灯"] == [named]
    room["devices"][0]["display_name"] = room["devices"][1]["display_name"]
    assert plan._whole("rest/on") is None


@pytest.mark.parametrize("key", ["embed_tokens", "rotary_emb"])
def test_checkpoint_signature_tracks_upstream_changes(torch_cpu, key):
    run, counts, _, _, store, *_ = reused_tiny(torch_cpu, staged=True, compact=True)
    model = store.owner().get_base_model().model.language_model
    module = torch_cpu.nn.Module()
    module.register_buffer("state", torch_cpu.zeros(1), persistent=False)
    setattr(model, key, module)
    expected = run()
    assert run() == expected and not counts[0]
    module.state.add_(1)
    assert run() == expected and all(counts)
    assert run() == expected and not counts[0]
    delattr(model, key)
    assert run() == expected and all(counts)


@pytest.mark.parametrize("index", [0, 15, 26, 30, 31])
def test_reuse_checks_nested_parameters_and_buffers_in_one_traversal(torch_cpu, index, monkeypatch):
    run, counts, _, _, _, _, layers = reused_tiny(torch_cpu, staged=True, compact=True)
    role = layers[index].role
    role.register_buffer("sample", torch_cpu.ones(1))
    role.register_parameter("scale", torch_cpu.nn.Parameter(torch_cpu.ones(1), requires_grad=False))
    original = role.named_modules
    visits, skipped = [], []

    def trace(*args, **kwargs):
        # The outer attachment check enters named_modules again with this
        # role already in its memo. Count yielded modules separately.
        memo = args[0] if args else kwargs.get("memo")
        if role in (memo or ()):
            skipped.append(index)
        for name, module in original(*args, **kwargs):
            assert module is role
            visits.append(index)
            yield name, module

    monkeypatch.setattr(role, "named_modules", trace)
    expected = run()
    assert visits == [index]
    assert run() == expected and not counts[0] and visits == [index, index]
    role.scale.add_(3)
    assert run() == expected and all(counts)
    assert run() == expected and not counts[0]
    role.sample = role.sample.clone()
    assert run() == expected and all(counts)
    assert len(visits) == 5
    assert skipped == [index] * 5


def test_scene_checkpoints_use_spare_bytes_and_cannot_displace_regular_entries(torch_cpu):
    engine, _, _, _, _, _ = tiny_model(torch_cpu)
    store = joint.LayerReuse(engine.model, staged=True, compact=True)
    store.capacity, store.budget, store.max_entry = 2, 10, 8

    def data(size):
        return (torch_cpu.zeros(size, dtype=torch_cpu.uint8),)

    store.insert("a", data(4))
    store.insert_steps("first", data(6))
    store.insert_steps("too-large", data(7))
    assert list(store.steps) == ["first"]
    store.insert_steps("new", data(4))
    assert list(store.steps) == ["new"]
    store.insert("b", data(3))
    assert list(store.entries) == ["a", "b"] and not store.steps
    store.insert_steps("small", data(3))
    store.insert("c", data(4))
    assert list(store.entries) == ["b", "c"] and list(store.steps) == ["small"]
    store.expire(store.steps["small"][0] + store.lifetime)
    assert not store.steps
    store.insert_steps("oversize", data(9))
    assert not store.steps


@pytest.mark.parametrize("name,batch,scene_steps", [
    ("purpose", 2, False), ("default", 1, False), ("default", 2, False), ("scene_intent", 1, False),
    ("default", 1, True), ("default", 2, True),
])
def test_title_decoder_matches_input_and_runs_last_block_and_head(torch_cpu, name, batch, scene_steps):
    torch = torch_cpu
    engine, adapters, _, rows, _, blocks = tiny_model(torch)
    rows[:] = [2, 4] if batch == 2 else [4]
    for block in blocks:
        block.role.lora_A[name] = None
        block.role._active_adapter = [name]
    adapters.active = name
    engine.model.active_adapters = [name]
    root = engine.model.get_base_model()

    class Input(torch.nn.Module):
        def forward(self, **kwargs):
            pass

    root.model = Input()
    root.model.language_model = SimpleNamespace(layers=blocks)
    adapters.layer_reuse = store = joint.LayerReuse(engine.model, staged=True, compact=True)
    counts = [0] * 32
    cls = type(blocks[0])
    original = cls.forward

    def count(self, *args, **kw):
        counts[self.i] += 1
        return original(self, *args, **kw)
    cls.forward = count
    args = {"input_ids": torch.tensor([[1, 2]])}
    head = [0]

    def score(current, ordered):
        with torch.inference_mode():
            root.model(**args)
            x = torch.tensor([ordered])
            for block in blocks:
                x = block(x, offset=1)
            return (x + head[0]).flatten().tolist(), 0

    def run(hit):
        counts[:] = [0] * 32
        got, _ = joint.score_title_rows(engine, adapters, rows, score, name, scene_steps=scene_steps)
        assert counts == ([0] * 31 + [1] if hit else [1] * 32)
        assert not root.model._forward_pre_hooks and not joint._exclusive.locked()
        assert all("forward" not in vars(block) for block in blocks)
        assert got == score(engine, rows)[0]
        return got

    initial = run(False)
    assert (len(store.steps), len(store.entries)) == ((1, 0) if scene_steps else (0, 1))
    head[0] += 1
    assert run(True) == [x + 1 for x in initial]
    if batch == 2:
        rows.reverse()
        run(False)
        run(True)
        rows.reverse()
        run(not scene_steps)
    rows[0] += 1
    run(False)
    run(True)
    args["input_ids"][0, 0] += 1
    run(False)
    args["position_ids"] = torch.tensor([[1, 2]])
    run(False)
    args["attention_mask"] = torch.tensor([[True, True]])
    run(False)
    run(True)
    args["extra"] = 1
    run(False)
    del args["extra"]
    with blocks[7].mlp.register_forward_hook(lambda *a: None):
        run(False)
    blocks[6].role.register_buffer("change", torch.zeros(1))
    run(False)
    run(True)
    blocks[6].role.change.add_(1)
    run(False)
    run(True)
    store.entries.clear()
    store.steps.clear()

    def fail(current, ordered):
        score(current, ordered)
        raise ValueError("lost head")
    with pytest.raises(ValueError, match="lost head"):
        joint.score_title_rows(engine, adapters, rows, fail, name, scene_steps=scene_steps)
    assert not store.entries and not store.steps and not joint._exclusive.locked()
    assert not root.model._forward_pre_hooks and all("forward" not in vars(block) for block in blocks)
    run(False)
    blocks[0].role._active_adapter = ["other"]
    with pytest.raises(RuntimeError, match="inconsistent"):
        joint.score_title_rows(engine, adapters, rows, score, name)
    assert not joint._exclusive.locked()


@pytest.mark.parametrize("category,review,action", [
    ("other", None, "clarify"), ("tie", None, "clarify"),
    ("lamp", "different", "clarify"), ("lamp", "tie", "clarify"), ("lamp", "exact", "turn_off"),
])
def test_first_family_reuses_layout_but_not_decisions(monkeypatch, category, review, action):
    from home_decision_provider import Scorer
    from home_room_selection import group_scope_question, select_power_group

    raw = "  把灯带都关上吧  "
    snapshot = dict(devices=group_devices(), observed_at="t0", completed_power_changes=[], latest_change=None)
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(joint_group_power=True, batch_group_direction=True, joint_group_check=True,
                                  joint_staged_family=True, joint_whole_review=True, joint_first_family_check=True,
                                  relation_members=True, member_adapter="test", score_request_purpose=True)
    scorer.power_veto = None
    scorer.ensure_loaded = lambda: None
    scorer.room_adapters = SimpleNamespace(select=lambda _: None)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="prior"))
    calls = []

    def route(text, room, *args, direction_pair, member_batch, use_member_direction, **kwargs):
        choose = args[-1]
        grouped, cost = choose(*group_scope_question(text, True))
        assert grouped and cost == 11
        out = select_power_group(text, room, choose, member_batch=member_batch,
                                 use_member_direction=use_member_direction, direction_pair=direction_pair)
        out["inference_ms"] += cost
        return out

    def scope(owner, rows, score):
        assert owner is scorer and len(rows) == 4
        assert rows[0][0] == {"用户原话": raw}
        assert all("同类灯" in r[0] for r in rows[1:3])
        assert rows[3][0]["将被操作的全部设备"] == ["灯带1", "灯带2"]
        calls.append("scope")
        verdict = {"different": [0, 1], "exact": [1, 0], "tie": [0.5, 0.5]}.get(review)
        return [[0, 1], [1, 0], [0, 1], verdict], 11

    def paired(engine, adapters, left, right, score, roles, *, scheduled_repeat=False):
        assert roles == ("member", "default") and len(left) == len(right) == 2
        assert "已登记灯具" in left[0][0]
        assert scheduled_repeat
        calls.append("class")
        if category == "other":
            return [None, None], [[0, 0, 0, 0, 1], None], 8
        if category == "tie":
            return [None, None], [[0.5, 0.5, 0, 0, 0], None], 8
        return [[1, 0, 0, 0], None], [[1, 0, 0, 0, 0], [0, 1, 0]], 8

    monkeypatch.setattr("home_room_request_purpose.select_purpose_action", route)
    monkeypatch.setattr("home_target_score.option_probabilities", lambda x: x)
    monkeypatch.setattr(joint, "_score_roles", paired)
    monkeypatch.setattr(joint, "_score_checked_scope", scope)
    for index in range(2):
        snapshot["observed_at"] = str(index)
        advice = scorer.observed_room(raw, snapshot)
        assert advice["action"] == action and not advice["executed"]
        assert advice["observed_at"] == str(index)
        assert scorer.engine.template.truncation_strategy == "prior"
        if review is None:
            break
    assert calls == ["scope", "class"] * (2 if review else 1)


@pytest.mark.parametrize("change", ["membership", "order", "inventory", "skip", "none"])
def test_first_check_keeps_full_review_bound_to_current_request(change):
    from copy import deepcopy

    from home_room_selection import group_scope_question

    text = "  请关掉所有灯带  "
    room = {"devices": group_devices()}
    scope = group_scope_question(text, True)
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True, joint_first_family_check=True)

    def evaluate(specs, role, ballot):
        assert role == "default"
        assert specs == (scope, *ballot._family(), ballot._candidate_check())

        def answers():
            yield True
            yield "narrow"
            yield "narrow"
            assert change == "none", "unrequested check was consumed"
            yield "different"

        return answers(), 13

    scorer = SimpleNamespace(args=args, option_votes=evaluate)
    plan = joint.GroupSchedule(scorer, text, room)
    review = deepcopy(plan._candidate_check())
    first, cost = plan.scope(scorer, scope)
    assert next(first) and cost == 13 and plan.first_checked and not plan.repeat
    if change == "skip":
        plan.finish()
        assert not plan.used_check and not scorer._group_schedules
        return
    plan.requested = plan.used_members = True
    choices, cost = plan.family(plan._family(), scorer)
    assert list(choices) == ["narrow", "narrow"] and cost == 0
    if change == "membership":
        review[0]["将被操作的全部设备"].reverse()
    elif change == "order":
        review = (*review[:2], dict(reversed(review[2].items())))
    elif change == "inventory":
        room["devices"][2]["demo_lamp"] = False
    result = plan.scope(scorer, review)
    if change == "none":
        assert list(result[0]) == ["different"] and result[1] == 0
    else:
        assert result is None
    assert plan.pending_check is None and plan.scope(scorer, review) is None


@pytest.mark.parametrize("change", ["disabled", "unknown_device", "named", "ambiguous", "other_question"])
def test_first_family_only_schedules_eligible_votes(change):
    from home_room_selection import group_scope_question

    text = {"named": "请打开灯带1", "ambiguous": "请把灯打开"}.get(change, "把灯带一起打开")
    room = {"devices": group_devices()}
    if change == "unknown_device":
        room["devices"].pop()
    scope = group_scope_question(text, True)
    args = SimpleNamespace(joint_group_check=True, joint_staged_family=True,
                           joint_first_family_check=change != "disabled")

    def evaluate(specs, role, ballot):
        assert len(specs) == 3 and specs[0] == scope
        return iter((True, "lamp", "turn_on")), 9

    scorer = SimpleNamespace(args=args, option_votes=evaluate)
    plan = joint.GroupSchedule(scorer, text, room)
    if change == "other_question":
        scope = (scope[0], scope[1] + "?", scope[2])
    result = plan.scope(scorer, scope)
    assert not plan.first_checked
    if change in ("disabled", "unknown_device"):
        assert next(result[0]) and result[1] == 9
    else:
        assert result is None
