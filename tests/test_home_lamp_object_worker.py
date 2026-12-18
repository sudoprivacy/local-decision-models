import hashlib
import json
from types import SimpleNamespace

import home_decision_worker as worker
import pytest


def profile(root):
    for module in worker.POWER_MODULES + worker.TASK_MODULES + worker.CHANNEL_MODULES + worker.OBJECT_MODULES:
        (root / module).write_text("# fixture", encoding="utf-8")
    config = dict(fixture="fixture", inference="inference", image="image", row_id="row",
                  room_history_package="room-v4-" + "0"*64, curtain_adapter="intent", member_adapter="member",
                  room_selection=True, choice_readout=True, last_token_readout=True, prefill_graph=True,
                  reuse_room_prefix=True, batch_group_direction=True)
    for key in ("power_review", "channel_review", "lamp_task_veto", "lamp_object_review"):
        prefix = "power" if key == "power_review" else key.replace("_", "-")
        views = ("outside", "suffix", "boundary") if key == "lamp_object_review" else worker.POWER_VIEWS
        config[key] = {}
        for view in reversed(views):
            name = f"{prefix}-{view}.npz"
            (root / name).write_bytes(name.encode())
            config[key][view] = hashlib.sha256(name.encode()).hexdigest()
    return config


def test_object_review_preserves_other_tasks_and_view_order(tmp_path, monkeypatch):
    config = profile(tmp_path)
    calls = []
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 10, getgid=lambda: 20,
                                                   execvp=lambda _, argv: calls.append(argv)))
    for settings in ({k: v for k, v in config.items() if k != "lamp_object_review"}, config):
        (tmp_path / "worker.json").write_text(json.dumps(settings), encoding="utf-8")
        worker.main()
    old, new = calls
    order = ("outside", "suffix", "boundary")
    files = [f"lamp-object-review-{v}.npz" for v in order]
    assert new[-8:] == ["--lamp-object-review", *(f"/app/{f}" for f in files),
                        "--lamp-object-review-sha256", *(config["lamp_object_review"][v] for v in order)]
    remainder = new[:-8]
    for module in ["home_lamp_object_guard.py", "home_lamp_name_context.py", "home_lamp_object_contrasts.py", *files]:
        idx = remainder.index(f"type=bind,src={tmp_path / module},dst=/app/{module},readonly")
        assert remainder[idx - 1] == "--mount"
        del remainder[idx-1:idx+1]
    assert remainder == old


@pytest.mark.parametrize("fault", ["missing_task", "module", "legacy_views", "swapped", "shared", "missing_view"])
def test_object_review_rejects_wrong_role_or_asset_before_launch(tmp_path, monkeypatch, fault):
    config = profile(tmp_path)
    pins = config["lamp_object_review"]
    if fault == "missing_task":
        del config["lamp_task_veto"]
    if fault == "module":
        (tmp_path / "home_lamp_name_context.py").rename(tmp_path / "elsewhere")
    if fault == "legacy_views":
        config["lamp_object_review"] = dict(zip(worker.POWER_VIEWS, pins.values(), strict=True))
    if fault == "swapped":
        pins["boundary"], pins["suffix"] = pins["suffix"], pins["boundary"]
    if fault == "shared":
        pins["outside"] = config["lamp_task_veto"]["decision"]
        (tmp_path / "lamp-object-review-outside.npz").write_bytes((tmp_path / "lamp-task-veto-decision.npz").read_bytes())
    if fault == "missing_view":
        del pins["suffix"]
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    wire = tmp_path / "wire"
    wire.mkdir()
    (wire / "model.sock").write_bytes(b"initial")
    with pytest.raises(ValueError, match="[Tt]ask review"):
        worker.main()
    assert (wire / "model.sock").read_bytes() == b"initial"
