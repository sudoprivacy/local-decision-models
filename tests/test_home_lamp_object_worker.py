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


def named_profile(root):
    config = profile(root)
    for name in worker.NAMED_MODULES:
        (root / name).write_text("# module", encoding="utf-8")
    pins = config["named_lamp_review"] = {}
    for view in reversed(worker.NAMED_VIEWS):
        filename = f"named-lamp-review-{view}.npz"
        (root / filename).write_bytes(filename.encode())
        pins[view] = hashlib.sha256(filename.encode()).hexdigest()
    return config


def test_named_open_batch_requires_review_and_mounts_the_shared_prompts_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 10, getgid=lambda: 20))
    config = named_profile(tmp_path)
    config.update(batch_kelvin_roles=True, batch_named_open=True)
    for key in ("batch_kelvin_roles", "named_lamp_review"):
        with pytest.raises(ValueError, match="Named power batching"):
            worker.review_flags({k: v for k, v in config.items() if k != key})
    with pytest.raises(ValueError, match="booleans"):
        worker.review_flags({**config, "batch_named_open": 1})
    with pytest.raises(ValueError, match="Missing task review module"):
        worker.task_review(tmp_path, config)
    (tmp_path / "home_room_brightness.py").write_text("# shared questions", encoding="utf-8")
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    argv = worker.build_argv(tmp_path)
    assert argv.count("--batch-named-open") == 1
    assert sum(x.endswith("dst=/app/home_room_brightness.py,readonly") for x in argv) == 1
    config["batch_named_open"] = False
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    assert all("home_room_brightness.py" not in x and x != "--batch-named-open" for x in worker.build_argv(tmp_path))


def test_joint_ballot_requires_named_review_and_keeps_the_base_profile_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 10, getgid=lambda: 20))
    config = named_profile(tmp_path)
    config.update(batch_kelvin_roles=True, batch_named_open=True)
    (tmp_path / "home_room_brightness.py").write_text("# prompts", encoding="utf-8")

    def launch(**values):
        (tmp_path / "worker.json").write_text(json.dumps({**config, **values}), encoding="utf-8")
        return worker.build_argv(tmp_path)

    original = launch()
    assert original == launch(joint_named_power=False)
    with pytest.raises(ValueError, match="booleans"):
        launch(joint_named_power=1)
    with pytest.raises(ValueError, match="Joint scoring"):
        launch(joint_named_power=True, batch_named_open=False)
    with pytest.raises(ValueError, match="Joint scoring"):
        launch(joint_named_power=True, defer_lamp_reference=True)
    with pytest.raises(ValueError, match="Missing task review module"):
        launch(joint_named_power=True)
    (tmp_path / "home_joint_ballot.py").write_text("# new module", encoding="utf-8")
    trial = launch(joint_named_power=True)
    assert trial.count("--joint-named-power") == 1
    mount, = [x for x in trial if "home_joint_ballot" in x]
    assert mount.endswith("dst=/app/home_joint_ballot.py,readonly")
    index = trial.index(mount)
    assert trial[index-1] == "--mount"
    del trial[index-1:index+1]
    trial.remove("--joint-named-power")
    assert trial == original
    assert launch(joint_scene_purpose=False) == original
    with pytest.raises(ValueError, match="Joint scene"):
        launch(joint_scene_purpose=True, scene_intent_adapter="/fixture/scene")
    with pytest.raises(ValueError, match="Joint scene"):
        launch(joint_scene_purpose=True, joint_named_power=True, scene_intent_adapter=None)
    with pytest.raises(ValueError, match="booleans"):
        launch(joint_scene_purpose=1, joint_named_power=True, scene_intent_adapter="/fixture/scene")
    scene = dict(joint_named_power=True, scene_intent_adapter="/fixture/scene")
    enabled = launch(joint_scene_purpose=True, **scene)
    enabled.remove("--joint-scene-purpose")
    assert enabled == launch(**scene)
    with pytest.raises(ValueError, match="Joint GDN"):
        launch(joint_gdn_inputs=True, **scene)
    with pytest.raises(ValueError, match="booleans"):
        launch(joint_gdn_inputs=1, joint_scene_purpose=True, **scene)
    enabled = launch(joint_scene_purpose=True, joint_gdn_inputs=True, **scene)
    enabled.remove("--joint-gdn-inputs")
    assert enabled == launch(joint_scene_purpose=True, **scene)
    paired = dict(scene, joint_scene_purpose=True, joint_gdn_inputs=True, idle_seconds=0, prefill_graph=True)
    assert launch(**paired) == launch(paired_prefill=False, **paired)
    for bad in ({"idle_seconds": 5}, {"prefill_graph": False}, {"joint_gdn_inputs": False}):
        with pytest.raises(ValueError, match="Paired prefill"):
            launch(**{**paired, **bad}, paired_prefill=True)
    with pytest.raises(ValueError, match="booleans"):
        launch(**paired, paired_prefill=1)
    candidate = launch(**paired, paired_prefill=True)
    assert launch(**paired, paired_prefill=True, gb10_pointwise=False) == candidate
    with pytest.raises(ValueError, match="GB10 pointwise"):
        launch(**paired, gb10_pointwise=True)
    with pytest.raises(ValueError, match="booleans"):
        launch(**paired, paired_prefill=True, gb10_pointwise=1)
    with pytest.raises(ValueError, match="Missing task review module"):
        launch(**paired, paired_prefill=True, gb10_pointwise=True)
    (tmp_path / "home_gb10_pointwise.py").write_text("# cuda helper", encoding="utf-8")
    fast = launch(**paired, paired_prefill=True, gb10_pointwise=True)
    assert launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_causal_conv=False) == fast
    with pytest.raises(ValueError, match="GB10 causal convolution"):
        launch(**paired, paired_prefill=True, gb10_causal_conv=True)
    with pytest.raises(ValueError, match="booleans"):
        launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_causal_conv=1)
    fused = launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_causal_conv=True)
    fused.remove("--gb10-causal-conv")
    assert fused == fast
    assert launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_row_norms=False) == fast
    with pytest.raises(ValueError, match="GB10 row norms"):
        launch(**paired, paired_prefill=True, gb10_row_norms=True)
    with pytest.raises(ValueError, match="booleans"):
        launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_row_norms=1)
    norms = launch(**paired, paired_prefill=True, gb10_pointwise=True, gb10_row_norms=True)
    norms.remove("--gb10-row-norms")
    assert norms == fast
    packed = dict(**paired, paired_prefill=True, gb10_pointwise=True, gb10_causal_conv=True,
                  gb10_row_norms=True)
    standard = launch(**packed)
    assert launch(**packed, gb10_packed_columns=False) == standard
    with pytest.raises(ValueError, match="booleans"):
        launch(**packed, gb10_packed_columns=1)
    for required in ("gb10_row_norms", "gb10_causal_conv"):
        with pytest.raises(ValueError, match="GB10 packed columns"):
            launch(**{**packed, required: False}, gb10_packed_columns=True)
    with pytest.raises(ValueError, match="Missing task review module"):
        launch(**packed, gb10_packed_columns=True)
    (tmp_path / "home_gb10_pack.py").write_text("# preparation helper", encoding="utf-8")
    accelerated = launch(**packed, gb10_packed_columns=True)
    assert launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=False) == accelerated
    with pytest.raises(ValueError, match="booleans"):
        launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=1)
    with pytest.raises(ValueError, match="require packed columns"):
        launch(**packed, gb10_direct_inputs=True)
    direct = launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True)
    assert launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True, gb10_short_tail=False) == direct
    with pytest.raises(ValueError, match="booleans"):
        launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True, gb10_short_tail=1)
    with pytest.raises(ValueError, match="require direct inputs"):
        launch(**packed, gb10_packed_columns=True, gb10_short_tail=True)
    shortened = launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True, gb10_short_tail=True)
    assert launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True, gb10_long_prefill=False) == direct
    with pytest.raises(ValueError, match="booleans"):
        launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True, gb10_long_prefill=1)
    with pytest.raises(ValueError, match="requires direct inputs"):
        launch(**packed, gb10_packed_columns=True, gb10_long_prefill=True)
    for use_short, baseline in ((True, shortened), (False, direct)):
        extended = launch(**packed, gb10_packed_columns=True, gb10_direct_inputs=True,
                          gb10_short_tail=use_short, gb10_long_prefill=True)
        extended.remove("--gb10-long-prefill")
        assert extended == baseline
    shortened.remove("--gb10-short-tail")
    assert shortened == direct
    direct.remove("--gb10-direct-inputs")
    assert direct == accelerated
    helper, = [x for x in accelerated if "home_gb10_pack.py" in x]
    pos = accelerated.index(helper)
    assert accelerated[pos - 1] == "--mount" and helper.endswith("dst=/app/home_gb10_pack.py,readonly")
    del accelerated[pos - 1:pos + 1]
    accelerated.remove("--gb10-packed-columns")
    assert accelerated == standard
    mount, = [x for x in fast if "home_gb10_pointwise" in x]
    assert mount.endswith("dst=/app/home_gb10_pointwise.py,readonly")
    index = fast.index(mount)
    assert fast[index - 1] == "--mount"
    del fast[index - 1:index + 1]
    fast.remove("--gb10-pointwise")
    assert fast == candidate
    candidate.remove("--paired-prefill")
    assert candidate == launch(**paired)


def test_named_review_order_is_pinned_and_all_additions_are_read_only(tmp_path, monkeypatch):
    config = named_profile(tmp_path)
    calls = []
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 10, getgid=lambda: 20,
                                                   execvp=lambda _, argv: calls.append(argv)))
    for settings in ({k: v for k, v in config.items() if k != "named_lamp_review"}, config):
        (tmp_path / "worker.json").write_text(json.dumps(settings), encoding="utf-8")
        worker.main()
    old, new = calls
    order = ["scope"] + [f"{layer}_{view}" for layer in ("layer16", "layer24", "final")
                         for view in ("decision", "utterance_end", "utterance_mean")]
    files = [f"named-lamp-review-{v}.npz" for v in order]
    assert new[-22:] == ["--named-lamp-review", *(f"/app/{f}" for f in files),
                         "--named-lamp-review-sha256", *(config["named_lamp_review"][v] for v in order)]
    rest = new[:-22]
    for module in (*worker.NAMED_MODULES, *files):
        idx = rest.index(f"type=bind,src={tmp_path / module},dst=/app/{module},readonly")
        assert rest[idx - 1] == "--mount"
        del rest[idx-1:idx+1]
    assert rest == old


@pytest.mark.parametrize("fault", ["missing_object", "missing_view", "early_swap", "shared", "missing_module",
                                   "unknown_layer", "corrupt"])
def test_bad_named_review_fails_before_socket_handling(tmp_path, monkeypatch, fault):
    config = named_profile(tmp_path)
    pins = config["named_lamp_review"]
    if fault == "missing_object":
        del config["lamp_object_review"]
    if fault == "missing_view":
        del pins["final_utterance_end"]
    if fault == "early_swap":
        a, b = "layer16_decision", "layer24_decision"
        pins[a], pins[b] = pins[b], pins[a]
    if fault == "shared":
        pins["scope"] = config["lamp_object_review"]["outside"]
        (tmp_path / "named-lamp-review-scope.npz").write_bytes((tmp_path / "lamp-object-review-outside.npz").read_bytes())
    if fault == "missing_module":
        (tmp_path / "home_group_scope_audit.py").rename(tmp_path / "old-audit.py")
    if fault == "unknown_layer":
        pins["layer15_decision"] = pins.pop("layer16_decision")
    if fault == "corrupt":
        (tmp_path / "named-lamp-review-layer24_utterance_mean.npz").write_bytes(b"corrupt")
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    (tmp_path / "worker.json").write_text(json.dumps(config), encoding="utf-8")
    wire = tmp_path / "wire"
    wire.mkdir()
    (wire / "model.sock").write_bytes(b"initial")
    with pytest.raises(ValueError, match="task review"):
        worker.main()
    assert (wire / "model.sock").read_bytes() == b"initial"


def test_named_worker_has_its_runtime_dependencies_in_the_mounts(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    settings = named_profile(tmp_path)
    mounts, _ = worker.task_review(tmp_path, settings)
    root = Path(worker.__file__).resolve().parent
    for src, dst, writable in mounts:
        assert not writable
        if dst.endswith(".py"):
            src.write_bytes((root / src.name).read_bytes())
    # Isolated mode keeps the checkout and its other scripts off sys.path.
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from home_named_lamp_review import NamedLampReview
from home_named_lamp_power import compare_with_fallback
from home_lamp_layer_review import review_layers
from home_group_shadow import incomplete_series
assert NamedLampReview and review_layers
catalog = {"全部灯具": [{"label": "strip1"}, {"label": "strip2"}, {"label": "spot"}]}
assert not incomplete_series("strip1", catalog, ["strip1"])
assert incomplete_series("strip1", catalog, ["strip1", "strip2"])
assert compare_with_fallback("test", {}, None, None, None, lambda: {
    "target": None, "action": "clarify", "inference_ms": 11,
})["inference_ms"] == 11
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(tmp_path)], check=True,
                   cwd=tmp_path, timeout=30)


def test_context_and_specialist_are_pinned_after_named_review(tmp_path):
    cfg = named_profile(tmp_path)
    pins = cfg["lamp_attribution"] = {}
    views = [f"{kind}_{v}" for kind in ("context", "task") for v in worker.NAMED_VIEWS[1:]]
    for view in reversed(views):
        name = f"lamp-attribution-{view}.npz"
        (tmp_path / name).write_bytes(name.encode())
        pins[view] = hashlib.sha256(name.encode()).hexdigest()
    mounts, argv = worker.task_review(tmp_path, cfg)
    paths = [f"/app/lamp-attribution-{v}.npz" for v in views]
    assert argv[-38:] == ["--lamp-attribution", *paths, "--lamp-attribution-sha256", *(pins[k] for k in views)]
    assert [(dest, rw) for _, dest, rw in mounts[-18:]] == [(dest, False) for dest in paths]
    with pytest.raises(ValueError, match="requires named"):
        worker.task_review(tmp_path, {k: v for k, v in cfg.items() if k != "named_lamp_review"})
    first = views[0]
    (tmp_path / f"lamp-attribution-{first}.npz").write_bytes((tmp_path / "named-lamp-review-scope.npz").read_bytes())
    pins[first] = cfg["named_lamp_review"]["scope"]
    with pytest.raises(ValueError, match="reused"):
        worker.task_review(tmp_path, cfg)
