"""Launch the residential scorer in the existing Spark image, with local-only model I/O."""

import errno
import hashlib
import json
import os
import re
import socket
import stat
from pathlib import Path

POWER_VIEWS = ("decision", "utterance_end", "utterance_mean")
POWER_MODULES = ("home_power_veto.py", "home_power_purpose_probe.py", "home_utterance_pool.py")
TASK_MODULES = ("home_action_completeness.py", "home_power_speech_probe.py", "pack_power_attribution.py")
OBJECT_VIEWS = ("outside", "suffix", "boundary")
OBJECT_MODULES = ("home_lamp_object_guard.py", "home_lamp_name_context.py", "home_lamp_object_contrasts.py")
CHANNEL_MODULES = ("home_contact_review.py", "home_missed_contact_probe.py")
NAMED_VIEWS = ("scope", *(f"{layer}_{view}" for layer in ("layer16", "layer24", "final")
                          for view in POWER_VIEWS))
NAMED_MODULES = (
    "home_named_lamp_review.py", "home_named_lamp_power.py", "home_lamp_layer_review.py",
    "home_family_review_cases.py", "home_group_shadow.py", "home_family_proposal_trial.py",
    "home_group_contrasts.py", "home_group_scope_audit.py",
)
TASK_VIEWS = {
    "channel_review": POWER_VIEWS,
    "lamp_task_veto": POWER_VIEWS,
    "lamp_object_review": OBJECT_VIEWS,
    "lamp_object_veto": OBJECT_VIEWS,
    "named_lamp_review": NAMED_VIEWS,
    "lamp_attribution": tuple(f"{task}_{view}" for task in ("context", "task") for view in NAMED_VIEWS[1:]),
}


def task_review(root, config):
    """Bind each task to its evaluated feature order before starting the scorer."""
    enabled = [name for name in TASK_VIEWS if name in config]
    if not enabled:
        return [], []
    if not config.get("room_history_package") or not config.get("power_review"):
        raise ValueError("Task review requires a history profile and pinned power review")
    modules = TASK_MODULES + (CHANNEL_MODULES if "channel_review" in enabled else ())
    if "lamp_object_veto" in enabled and "lamp_object_review" not in enabled:
        raise ValueError("Lamp object veto requires the original object review")
    if "lamp_object_review" in enabled:
        if "lamp_task_veto" not in enabled:
            raise ValueError("Object review requires lamp task review")
        modules += OBJECT_MODULES
    if "named_lamp_review" in enabled:
        if "lamp_object_review" not in enabled or config.get("reuse_room_prefix") is not True:
            raise ValueError("Named lamp task review requires lamp object review and the room purpose module")
        modules += NAMED_MODULES
        if config.get("batch_named_open") is True:
            modules += ("home_room_brightness.py",)
        if config.get("joint_named_power") is True:
            modules += ("home_joint_ballot.py",)
            if config.get("gb10_pointwise") is True:
                modules += ("home_gb10_pointwise.py",)
                if config.get("gb10_packed_columns") is True:
                    modules += ("home_gb10_pack.py",)
    if "lamp_attribution" in enabled and "named_lamp_review" not in enabled:
        raise ValueError("Lamp attribution requires named lamp task review")
    mounts, flags = [], []
    for module in modules:
        src = root / module
        if src.is_symlink() or not src.is_file():
            raise ValueError("Missing task review module")
        mounts.append((src, f"/app/{module}", False))
    seen = set(config["power_review"].values())
    for name in enabled:
        views = TASK_VIEWS[name]
        digests = config[name]
        if not isinstance(digests, dict) or set(digests) != set(views):
            raise ValueError(f"Expected all {len(views)} task review views for {name}")
        prefix = name.replace("_", "-")
        paths = []
        for view in views:
            src = root / f"{prefix}-{view}.npz"
            digest = digests[view]
            if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or digest in seen
                    or src.is_symlink() or not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != digest):
                raise ValueError("Missing, reused or changed task review projection")
            seen.add(digest)
            paths.append(f"/app/{src.name}")
            mounts.append((src, paths[-1], False))
        flags.extend([f"--{prefix}", *paths, f"--{prefix}-sha256", *(digests[k] for k in views)])
    return mounts, flags


def power_review(root, config):
    """Pin the evaluated feature order and files before touching the model socket."""
    if "power_review" not in config:
        return [], []
    digests = config["power_review"]
    if (config.get("reuse_room_prefix") is not True or not isinstance(digests, dict)
            or set(digests) != set(POWER_VIEWS)
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in digests.values())
            or len(set(digests.values())) != len(POWER_VIEWS)):
        raise ValueError("Expected the three pinned room power review projections")
    mounts = []
    for module in POWER_MODULES:
        src = root / module
        if src.is_symlink() or not src.is_file():
            raise ValueError("Missing power review module")
        mounts.append((src, f"/app/{module}", False))
    files = []
    for key in POWER_VIEWS:
        src = root / f"power-{key}.npz"
        if src.is_symlink() or not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != digests[key]:
            raise ValueError("Missing or changed power review projection")
        files.append(f"/app/{src.name}")
        mounts.append((src, files[-1], False))
    return mounts, ["--power-veto", files[0], "--power-veto-sha256", digests[POWER_VIEWS[0]],
                    "--utterance-veto", *files[1:], "--utterance-veto-sha256", *[digests[k] for k in POWER_VIEWS[1:]]]


SCENE_CONTEXT_FILES = ("home_scene_context.py", "scene_grounding_probe.py", "scene-context.npz")


def scene_review(root, config):
    """Bind the context modules and projection as a single opt-in set."""
    if "scene_context" not in config:
        return [], []
    pins = config["scene_context"]
    if (not config.get("room_history_package") or not config.get("power_review")
            or not config.get("scene_intent_adapter") or config.get("reuse_room_prefix") is not True):
        raise ValueError("Scene context requires the scene intent and attributed purpose profile")
    if not isinstance(pins, dict) or set(pins) != set(SCENE_CONTEXT_FILES):
        raise ValueError("Missing scene context pins")
    mounts = []
    for filename in SCENE_CONTEXT_FILES:
        src, pin = root / filename, pins[filename]
        if (not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)
                or src.is_symlink() or not src.is_file() or not 0 < src.stat().st_size <= 2_000_000
                or hashlib.sha256(src.read_bytes()).hexdigest() != pin):
            raise ValueError("Changed or missing scene context artifact")
        mounts.append((src, f"/app/{filename}", False))
    return mounts, ["--scene-context", "/app/scene-context.npz", "--scene-context-sha256", pins["scene-context.npz"]]


def review_flags(config):
    """Support the original combined switch and independent, opt-in batches."""
    legacy = config.get("defer_group_reference") is True
    keys = ("batch_group_direction", "defer_lamp_reference", "batch_kelvin_roles", "batch_named_open",
            "joint_named_power", "joint_scene_purpose", "joint_gdn_inputs", "paired_prefill", "gb10_pointwise",
            "gb10_causal_conv", "gb10_row_norms", "gb10_packed_columns", "joint_group_power", "joint_group_check",
            "reuse_early_layers", "reuse_staged_layers", "reuse_compact_layers", "reuse_layers_for_hour",
            "reuse_layers_for_eight_hours", "capture_repeated_layers", "joint_staged_family", "joint_whole_review",
            "gb10_direct_inputs", "reuse_scene_titles", "stage_group_purpose", "reuse_title_purpose",
            "reuse_title_steps", "reuse_sixteen_entries", "gb10_folded_chunks", "reuse_sensor_detail",
            "gb10_long_prefill")
    if not any(key in config for key in keys):
        return ["--batch-group-direction", "--defer-lamp-reference"] if legacy else []
    if "defer_group_reference" in config:
        raise ValueError("Choose either legacy or independent review switches")
    if not config.get("room_history_package"):
        raise ValueError("Independent review switches require the history-aware room profile")
    if any(type(config.get(key, False)) is not bool for key in keys):
        raise ValueError("Review switches must be booleans")
    if config.get("batch_named_open") and not (config.get("batch_kelvin_roles") and config.get("named_lamp_review")):
        raise ValueError("Named power batching requires both paired role checks and named lamp review")
    if config.get("joint_named_power") and (not config.get("batch_named_open") or config.get("defer_lamp_reference")):
        raise ValueError("Joint scoring requires named opening and full relation ballots")
    if config.get("joint_scene_purpose") and not all(config.get(k) for k in (
            "joint_named_power", "scene_intent_adapter", "curtain_adapter", "power_review")):
        raise ValueError("Joint scene scoring requires both adapters and complete named lamp review")
    if config.get("gb10_pointwise") and not config.get("paired_prefill"):
        raise ValueError("GB10 pointwise scoring requires paired prefill")
    if config.get("capture_repeated_layers") and not config.get("reuse_early_layers"):
        raise ValueError("Repeat admission requires early layer reuse")
    if config.get("reuse_layers_for_eight_hours") and (
            not config.get("reuse_compact_layers") or config.get("reuse_layers_for_hour")):
        raise ValueError("Eight-hour reuse requires compact checkpoints and a single retention period")
    if (config.get("reuse_compact_layers") or config.get("reuse_layers_for_hour")) and not config.get("reuse_staged_layers"):
        raise ValueError("Compact or extended reuse requires staged layers")
    if config.get("reuse_staged_layers") and not config.get("reuse_early_layers"):
        raise ValueError("Staged checkpoints require early layer reuse")
    if config.get("reuse_early_layers") and not config.get("joint_group_check"):
        raise ValueError("Early layer reuse requires resident joint group checks")
    if config.get("joint_whole_review") and not config.get("joint_staged_family"):
        raise ValueError("Whole lamp review requires staged group checks")
    if config.get("joint_staged_family") and not config.get("joint_group_check"):
        raise ValueError("Staged family scoring requires joint group checks")
    if config.get("joint_group_check") and not (config.get("joint_group_power") and config.get("gb10_packed_columns")):
        raise ValueError("Joint group checks require joint group power and packed GB10 scoring")
    if config.get("joint_group_power") and not (
            config.get("joint_named_power") and config.get("batch_group_direction") and config.get("paired_prefill")):
        raise ValueError("Joint lamp groups require paired prefill and named and group scoring")
    if config.get("gb10_causal_conv") and not config.get("gb10_pointwise"):
        raise ValueError("GB10 causal convolution requires pointwise scoring")
    if config.get("gb10_row_norms") and not config.get("gb10_pointwise"):
        raise ValueError("GB10 row norms require pointwise scoring")
    if config.get("gb10_packed_columns") and not (
            config.get("gb10_causal_conv") and config.get("gb10_row_norms")):
        raise ValueError("GB10 packed columns require causal convolution and row norms")
    if config.get("stage_group_purpose") and not (
            config.get("joint_group_power") and config.get("joint_scene_purpose")
            and config.get("capture_repeated_layers")):
        raise ValueError("Group purpose staging requires joint group power, scene purpose and repeated capture")
    if config.get("reuse_scene_titles") and not config.get("reuse_compact_layers"):
        raise ValueError("Scene title reuse requires compact layers")
    if config.get("reuse_title_purpose") and not config.get("reuse_scene_titles"):
        raise ValueError("Title purpose reuse requires scene title reuse")
    if config.get("reuse_title_steps") and not config.get("reuse_scene_titles"):
        raise ValueError("Title step reuse requires scene title reuse")
    if config.get("reuse_sensor_detail") and not config.get("reuse_compact_layers"):
        raise ValueError("Sensor detail reuse requires compact checkpoints")
    if config.get("reuse_sixteen_entries") and not config.get("reuse_compact_layers"):
        raise ValueError("Sixteen activation entries require compact checkpoints")
    if config.get("gb10_direct_inputs") and not config.get("gb10_packed_columns"):
        raise ValueError("Direct GB10 inputs require packed columns")
    if config.get("gb10_long_prefill") and not config.get("gb10_folded_chunks"):
        raise ValueError("Long prefill requires checked folded chunks")
    if config.get("gb10_folded_chunks") and not config.get("gb10_direct_inputs"):
        raise ValueError("Folded GB10 chunks require direct inputs")
    if config.get("paired_prefill") and not (
            config.get("joint_gdn_inputs") and config.get("prefill_graph") is True and config.get("idle_seconds") == 0):
        raise ValueError("Paired prefill requires resident joint GDN and prefill graph scoring")
    if config.get("joint_gdn_inputs") and not config.get("joint_scene_purpose"):
        raise ValueError("Joint GDN inputs require paired scene and named lamp scoring")
    return ["--" + key.replace("_", "-") for key in keys if config.get(key) is True]


def build_argv(root: Path) -> list[str]:
    """Inspect the configured launch without connecting to or changing the worker."""
    config = json.loads((root / "worker.json").read_bytes())
    fixture = Path(config["fixture"])
    inference = Path(config["inference"])
    history = config.get("room_history_package")
    if history is not None and (not re.fullmatch(r"room-v4-[0-9a-f]{64}", history)
                                or not config.get("member_adapter") or not config.get("curtain_adapter")):
        raise ValueError("Incomplete history-aware room profile")
    flags = review_flags(config)
    packed = config.get("dense_read_json", False)
    typed = config.get("typed_read_json", False)
    flat = config.get("flat_read_json", False)
    records = config.get("record_read_json", False)
    formats = (packed, typed, flat, records)
    if any(type(value) is not bool for value in formats) or sum(formats) > 1:
        raise ValueError("Choose at most one boolean read serialization option")
    dense = any(formats)
    if dense and (not history or config.get("room_selection") is not True
                  or config.get("score_room_reads_together") is not True):
        raise ValueError("Dense read JSON requires a history-aware room read vote")
    reuse = config.get("reuse_room_prefix", False)
    if type(reuse) is not bool or (reuse and (not history or not all(
            config.get(k) is True for k in ("room_selection", "prefill_graph", "choice_readout", "last_token_readout")))):
        raise ValueError("Room prefix reuse requires the history-aware serial choice and graph profile")
    power_mounts, power_flags = power_review(root, config)
    task_mounts, task_flags = task_review(root, config)
    scene_mounts, scene_flags = scene_review(root, config)
    direction_review = config.get("review_unclear_lamp_direction", False)
    if type(direction_review) is not bool:
        raise ValueError("The lamp direction review switch must be boolean")
    if direction_review:
        if not history or "--batch-group-direction" not in flags or not power_flags:
            raise ValueError("Direction review requires a history profile, batched direction and pinned power review")
        flags.append("--review-unclear-lamp-direction")
    argv = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        "sudoedge-home-decision-9b",
        "--init",
        "--network=none",
        "--gpus=all",
        "--cpus=1",
        "--memory=30g",
        "--memory-swap=30g",
        "--pids-limit=512",
        "--shm-size=512m",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    for source, destination, writable in [
        (inference / "venv", "/work/venv", False),
        (inference / "models/Qwen3.5-9B-Base", "/work/model", False),
        (fixture / "adapter", "/fixture/adapter", False),
        (fixture / "bundle", "/fixture/bundle", False),
        (fixture / "code/scripts", "/fixture/scripts", False),
        (root / "home_decision_provider.py", "/app/provider.py", False),
        *([(root / "home_target_score.py", "/app/home_target_score.py", False)] if dense else []),
        (root / "home_brightness_preview.py", "/app/home_brightness_preview.py", False),
        *([(root / "home_room_selection.py", "/app/home_room_selection.py", False)]
          if config.get("room_selection") is True else []),
        *([(root / "home_prefill_graph.py", "/app/home_prefill_graph.py", False)]
          if config.get("prefill_graph") is True else []),
        *([(root / "home_jev_choice_readout.py", "/app/home_jev_choice_readout.py", False)]
          if config.get("choice_readout") is True else []),
        *([(root / "home_room_curtain_position.py", "/app/home_room_curtain_position.py", False)]
          if config.get("curtain_position") is True else []),
        *([(root / "home_room_adapters.py", "/app/home_room_adapters.py", False)]
          if config.get("curtain_adapter") or config.get("scene_intent_adapter") else []),
        *([(root / "home_registered_scene.py", "/app/home_registered_scene.py", False),
           (Path(config["scene_intent_adapter"]), "/fixture/scene-intent", False)]
          if config.get("scene_intent_adapter") else []),
        *([(Path(config["curtain_adapter"]), "/fixture/curtain-intent", False)]
          if "curtain_adapter" in config else []),
        *([(root / history, "/opt/room-v4", False),
           (Path(config["member_adapter"]), "/fixture/lamp-members", False)]
          if history else []),
        *([(root / "compare_room_prefix.py", "/app/compare_room_prefix.py", False)] if reuse else []),
        *([(root / "home_room_request_purpose.py", "/app/home_room_request_purpose.py", False)]
          if reuse or dense else []),
        *power_mounts,
        *task_mounts,
        *scene_mounts,
        (root / "channel.key", "/app/channel.key", False),
        (root / "wire", "/wire", True),
        (root / "cache", "/cache", True),
    ]:
        argv += [
            "--mount",
            f"type=bind,src={source},dst={destination}"
            + ("" if writable else ",readonly"),
        ]
    env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MAX_JOBS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_DEACTIVATE_ASYNC_LOAD": "1",
        "USE_HF": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "XDG_CACHE_HOME": "/cache",
        "TRITON_CACHE_DIR": "/cache/triton",
        "CUDA_CACHE_PATH": "/cache/cuda",
        "CUPY_CACHE_DIR": "/cache/cupy",
        "PYTHONPATH": "/opt/room-v4:/fixture/scripts" if history else "/fixture/scripts",
    }
    for name, value in env.items():
        argv += ["--env", f"{name}={value}"]
    argv += [
        "--entrypoint",
        "/usr/bin/nice",
        config["image"],
        "-n",
        "10",
        "/work/venv/bin/python",
        "/app/provider.py",
        "--base-model",
        "/work/model",
        "--adapter",
        "/fixture/adapter",
        "--bundle",
        "/fixture/bundle",
        "--row-id",
        config["row_id"],
        "--socket",
        "/wire/model.sock",
        "--key-file",
        "/app/channel.key",
    ]
    if "idle_seconds" in config:
        seconds = config["idle_seconds"]
        if type(seconds) is not int or seconds < 0:
            raise ValueError("Invalid checkpoint retention")
        argv += ["--idle-seconds", str(seconds)]
    if config.get("expand_nf4") is True:
        argv.append("--expand-nf4")
    if config.get("last_token_readout") is True:
        argv.append("--last-token-readout")
    if config.get("prefill_graph") is True:
        argv.append("--prefill-graph")
    if config.get("choice_readout") is True:
        argv.append("--choice-readout")
    if reuse:
        argv.append("--reuse-room-prefix")
    if history:
        argv.extend(["--retain-room-v3", "--score-request-purpose", "--purpose-adapter", "/fixture/curtain-intent",
                     "--member-adapter", "/fixture/lamp-members", "--relation-members", "--review-room-inventory",
                     "--ground-room-panel", "--ground-room-kelvin", "--review-room-adjustments"])
        if config.get("score_room_reads_together") is True:
            argv.append("--score-room-reads-together")
        if records:
            argv.append("--record-read-json")
        elif flat:
            argv.append("--flat-read-json")
        elif dense:
            argv.append("--typed-read-json" if typed else "--dense-read-json")
        argv.extend(flags)
    elif "curtain_adapter" in config:
        argv.extend(["--curtain-adapter", "/fixture/curtain-intent"])
    if config.get("scene_intent_adapter"):
        argv.extend(["--scene-intent-adapter", "/fixture/scene-intent"])
    argv.extend(power_flags)
    argv.extend(task_flags)
    argv.extend(scene_flags)
    return argv


def remove_stale_socket(path: Path) -> None:
    """Only remove an abandoned Unix socket. Fail closed on an inconclusive probe."""
    try:
        original = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(original.st_mode):
        raise RuntimeError("unexpected file at model socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(1)
        result = client.connect_ex(str(path))
    if result != errno.ECONNREFUSED:
        raise RuntimeError("model socket is live or could not be verified as stale")
    if not os.path.samestat(original, path.lstat()):
        raise RuntimeError("model socket changed during startup")
    path.unlink()


def main():
    root = Path(__file__).resolve().parent
    argv = build_argv(root)
    remove_stale_socket(root / "wire" / "model.sock")
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
