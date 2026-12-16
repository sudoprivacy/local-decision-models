"""The trained role contributes advice only after a group decision on the raw request."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from home_decision_provider import Scorer, last_token_readout
from home_partition_vote import ROLE, checked_checkpoint, group_members, reviewing
from manifest_lamp_partition import write_manifest


NAMES = ["壁光1", "地灯", "壁光2", "阅读灯"]


def response(*indices):
    return [{"probs": [float(i == idx) for i in range(4 if not j else 3)]}
            for j, idx in enumerate(indices)]


@pytest.mark.parametrize("left,right,want", [
    ((0, 2, 0), (0, 2, 0), ["turn_off", "preserve", "turn_off", "preserve"]),
    ((0, 1, 0), (0, 1, 0), ["turn_on", "preserve", "turn_on", "preserve"]),
    ((0, 2, 0), (0, 1, 0), ["unclear"] * 4),
    ((2, 1, 0), (2, 1, 0), ["unclear"] * 4),
    ((0, 1, 2), (0, 1, 2), ["unclear"] * 4),
    ((1, 2, 0), (0, 2, 0), ["unclear"] * 4),
])
def test_consensus_is_by_identity_not_discovery_position(left, right, want):
    raw = "  壁光现在怎样处理？  "

    def infer(batch):
        assert len(batch) == 2
        for item, expected in zip(batch, (NAMES, NAMES[::-1]), strict=True):
            state = json.loads(item["messages"][0]["content"])
            assert state == {"员工原话": raw, "可直接开关的房间灯具": expected}
        return [response(*left), response(*right)]

    assert group_members(raw, NAMES, infer)[0] == want


def test_never_turn_single_or_invalid_input_into_a_batch():
    def single(_):
        return [response(0, 1, 0)] * 2

    assert group_members("打开阅读灯", NAMES, single)[0] == ["unclear"] * 4
    assert group_members("打开壁光12", NAMES, None)[0] == ["unclear"] * 4
    assert group_members("开灯", ["灯", "灯"], None)[0] == ["unclear"] * 2
    with pytest.raises(ValueError):
        group_members("开灯", NAMES, lambda _: [response(0, 1)])


def test_does_not_drop_early_decisions_of_a_long_request():
    args = {"input_ids": SimpleNamespace(shape=(2, 1142)), "decision_meta": {"left_padding": True}}
    model = SimpleNamespace(training=False)
    assert last_token_readout(model, (), args)[1]["logits_to_keep"] == 1
    args["decision_meta"]["readout_positions"] = [21, 78]
    assert last_token_readout(model, (), args) is None


def test_restore_active_role_after_failures():
    model = SimpleNamespace(active_adapters=["purpose"])
    model.set_adapter = lambda name: setattr(model, "active_adapters", [name])
    adapters = SimpleNamespace(active="purpose", model=model)

    def select(name):
        adapters.active = name
        model.set_adapter(name)

    adapters.select = select
    with pytest.raises(RuntimeError):
        with reviewing(adapters):
            assert model.active_adapters == [ROLE]
            raise RuntimeError("incomplete answer")
    assert adapters.active == "purpose" and model.active_adapters == ["purpose"]


def test_manifest_pins_all_files_including_the_head_metadata(tmp_path):
    adapter = tmp_path / "trained"
    adapter.mkdir()
    hashes = {}
    for f in ("adapter_model.safetensors", "scoring_head.safetensors", "adapter_config.json", "scoring_head.json"):
        (adapter / f).write_bytes(f.encode())
        hashes[f] = hashlib.sha256(f.encode()).hexdigest()
    manifest = tmp_path / "run.json"
    manifest.write_text(json.dumps({"checkpoint": "trained", "candidate": hashes}), "utf8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert checked_checkpoint(manifest, digest) == adapter
    with pytest.raises(ValueError, match="manifest"):
        checked_checkpoint(manifest, "0" * 64)
    (adapter / "scoring_head.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact mismatch"):
        checked_checkpoint(manifest, digest)


def test_manifest_creation_checks_scope_completeness_and_never_overwrites(tmp_path):
    adapter = tmp_path / "candidate" / "adapter"
    adapter.mkdir(parents=True)
    output = tmp_path / "candidate" / "manifest.json"
    with pytest.raises(ValueError):
        write_manifest(tmp_path, output)
    with pytest.raises(FileNotFoundError):
        write_manifest(adapter, output)
    assert not output.exists()
    for name in ("adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors", "scoring_head.json"):
        (adapter / name).write_bytes(name.encode())
    digest = write_manifest(adapter, output)
    assert checked_checkpoint(output, digest) == adapter.resolve()
    assert json.loads(output.read_bytes())["checkpoint"] == "adapter"
    with pytest.raises(FileExistsError):
        write_manifest(adapter, output)


@pytest.mark.parametrize("validation,outcome", [("exact", "turn_on"), ("different", "clarify")])
def test_group_proposal_requires_final_membership_review(validation, outcome):
    raw = "把所有壁光都打开。"
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, purpose_adapter="purpose", relation_members=True,
                                  ground_room_panel=True, member_adapter="members", batch_group_direction=True)
    room = dict(observed_at="2026-11-01T13:00:00Z", completed_power_changes=[], latest_change=None,
                devices=[dict(label=f"色温灯{i}", display_name=n, product_type=3, online=True, state={"power": False})
                         for i, n in enumerate(NAMES, 1)])
    steps = ["operate", True, validation]

    def choose(inputs, spec, actions, **kwargs):
        answer = steps.pop(0)
        assert answer in actions
        if answer == validation:
            assert inputs["员工原话"] == raw
            assert inputs["将被操作的全部设备"] == ["壁光1", "壁光2"]
            assert inputs["其余会保持原状的灯"] == ["地灯", "阅读灯"]
        return answer, 3

    scorer.choose = choose
    scorer.kelvin_votes = lambda first, second: (iter(["lamp", "turn_on"]), 23)
    scorer.partition_infer = lambda questions: [response(0, 1, 0)] * 2
    result = scorer.observed_room(raw, room)
    assert not steps and result["executed"] is False and result["action"] == outcome
    assert result.get("members") == (["色温灯1", "色温灯3"] if validation == "exact" else None)
