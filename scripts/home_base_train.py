"""Bounded, offline LoRA + decision-head continuation in the project's Linux GPU runtime.

Never accepts held inputs, held labels, a serving directory or a network endpoint.
The caller provisions a local, read-only NF4 base and an isolated GPU container.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from home_base_prepare import encoded, private_path, sha, verify_interface
from home_base_replay import FILES, checked_adapter
from home_target_score import digest

ACCUMULATION = 4
MAX_STEPS = 80
TIMEOUT_SECONDS = 1200
PLUGIN = Path(__file__).with_name("home_swift_plugin.py").resolve()


def _check_joint(rows, interface, distinct):
    """Require a complete, unambiguous set of training roles per request after shuffle."""
    grouped = {}
    for state, question in rows:
        state = state.copy()
        if "指定对象" in state and (
            type(state["指定对象"]) is not str or state["指定对象"] not in state["点名对象"]
        ):
            raise ValueError("unknown_joint_device")
        device = state.pop("指定对象", None)
        key = json.dumps(state, ensure_ascii=False, sort_keys=True)
        roles = grouped.setdefault(key, {})
        role = ("device", device) if device is not None else ("route",)
        prompt = interface.review_question(state)["question"]
        if question["question"] == prompt["question"]:
            if device is not None or question != prompt | {"gold": question["gold"]}:
                raise ValueError("incorrect_review_training_row")
            role = ("review",)
        if role in roles:
            raise ValueError("duplicate_joint_role")
        roles[role] = question
    if type(distinct) is not int or len(grouped) != distinct:
        raise ValueError("incorrect_joint_count")
    for key, roles in grouped.items():
        state = json.loads(key)
        review = interface.review_question(state)
        if ("review",) not in roles:
            raise ValueError("missing_joint_review")
        category = review["codes"][roles[("review",)]["gold"]]
        expected = {("review",), ("route",)}
        if category not in ("hold", "defer"):
            expected.update(("device", name) for name in state["点名对象"])
        if set(roles) != expected:
            raise ValueError("incorrect_joint_roles")


def training_data(
    manifest, manifest_sha, train, *, lamp_groups=False, turn_review=False, joint_supervision=False
):
    if sha(manifest) != manifest_sha:
        raise ValueError("incorrect_manifest")
    m = json.loads(manifest)
    interface = verify_interface(m, lamp_groups=lamp_groups, turn_review=turn_review)
    if (
        type(joint_supervision) is not bool
        or (joint_supervision and not turn_review)
        or m.get("joint_supervision", False) is not joint_supervision
    ):
        raise ValueError("invalid_joint_supervision")
    if m["no_overlap"] is not True or m["files"]["train.jsonl"] != sha(train):
        raise ValueError("incorrect_training_input")
    rows = train.splitlines()
    if not 0 < len(rows) <= ACCUMULATION * MAX_STEPS or len(rows) != m["rows"] or len(rows) % ACCUMULATION:
        raise ValueError("expected_whole_optimizer_updates")
    joint_rows = []
    for line in rows:
        r = json.loads(line)
        if set(r) != {"state", "questions"} or type(r["state"]) is not str:
            raise ValueError("incorrect_training_record")
        state = json.loads(r["state"])
        if type(state) is not dict or set(state) not in (
            {"房间", "用户原话", "点名对象"},
            {"房间", "用户原话", "点名对象", "指定对象"},
        ):
            raise ValueError("incorrect_training_state")
        (q,) = r["questions"]
        if (
            set(q) != {"kind", "question", "options", "gold"}
            or q["kind"] != "choice"
            or type(q["options"]) is not list
            or type(q["gold"]) is not int
            or not 0 <= q["gold"] < len(q["options"])
        ):
            raise ValueError("incorrect_training_label")
        if joint_supervision:
            joint_rows.append((state, q))
        elif turn_review and (
            "指定对象" in state or q != interface.review_question(state)["question"] | {"gold": q["gold"]}
        ):
            raise ValueError("incorrect_review_training_row")
    if joint_supervision:
        _check_joint(joint_rows, interface, m["distinct"])
    return len(rows) // ACCUMULATION


def command(model, adapter, output, steps):
    return [
        sys.executable,
        "-m",
        "swift.cli.sft",
        "--external_plugins",
        str(PLUGIN),
        "--model",
        str(model),
        "--model_type",
        "home_qwen3_5_decision",
        "--task_type",
        "decision",
        "--loss_type",
        "scoring",
        "--adapters",
        str(adapter),
        "--load_args",
        "false",
        "--dataset",
        "home_pilot_train",
        "--split_dataset_ratio",
        "0",
        "--tuner_type",
        "lora",
        "--target_modules",
        "q_proj",
        "v_proj",
        "in_proj_qkv",
        "--lora_rank",
        "8",
        "--lora_alpha",
        "16",
        "--lora_dropout",
        "0",
        "--torch_dtype",
        "bfloat16",
        "--quant_method",
        "bnb",
        "--quant_bits",
        "4",
        "--bnb_4bit_quant_type",
        "nf4",
        "--bnb_4bit_compute_dtype",
        "bfloat16",
        "--bnb_4bit_use_double_quant",
        "true",
        "--attn_impl",
        "sdpa",
        "--freeze_vit",
        "true",
        "--max_steps",
        str(steps),
        "--per_device_train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        str(ACCUMULATION),
        "--gradient_checkpointing",
        "true",
        "--learning_rate",
        "0.00002",
        "--max_length",
        "2048",
        "--dataloader_num_workers",
        "0",
        "--dataset_num_proc",
        "1",
        "--logging_steps",
        "10",
        "--save_steps",
        str(steps),
        "--save_total_limit",
        "1",
        "--output_dir",
        str(output),
        "--report_to",
        "none",
        "--seed",
        "18",
        "--data_seed",
        "42",
    ]


def training_env(job):
    env = os.environ.copy()
    env.pop("HOME_OPTION_ORDER", None)
    env.update(
        HOME_PILOT_BUNDLE=str(job / "data"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HOME=str(job / "hf-cache"),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_DISABLED="true",
    )
    return env


def compare(adapter, checkpoint, steps):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if state["global_step"] != steps:
        raise ValueError("incomplete_training")
    changes = {}
    for name in ("adapter_model.safetensors", "scoring_head.safetensors"):
        with (
            safe_open(str(adapter / name), framework="pt") as original,
            safe_open(str(checkpoint / name), framework="pt") as result,
        ):
            if not original.keys() or set(original.keys()) != set(result.keys()):
                raise ValueError("incompatible_checkpoint")
            changed = 0
            for key in original.keys():
                a, b = original.get_tensor(key), result.get_tensor(key)
                if a.shape != b.shape or not torch.isfinite(b).all():
                    raise ValueError("invalid_candidate_tensor")
                changed += not torch.equal(a, b)
            if not changed:
                raise ValueError("weights_unchanged")
            changes[name] = {"changed": changed, "total": len(result.keys())}
    return changes


def validate_limits(root=Path("/sys/fs/cgroup")):
    # Run inside the same isolated cgroup-v2 GPU container as the standalone pilot.
    quota, period = (root / "cpu.max").read_text().split()
    memory = (root / "memory.max").read_text().strip()
    if (
        quota == "max"
        or not 0 < int(quota) <= int(period)
        or memory == "max"
        or not 0 < int(memory) <= 24 * 1024**3
    ):
        raise RuntimeError("configure_cpu_and_memory_limits")


def train_process(cmd, job):
    with (job / "train.private.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=job,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=training_env(job),
        )
        try:
            code = proc.wait(timeout=TIMEOUT_SECONDS)
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
        if code != 0:
            raise RuntimeError("trainer_failed")


def checked_result(job, adapter, steps, parent):
    output = job / "candidate"
    (checkpoint,) = output.rglob("checkpoint-" + str(steps))
    if output.is_symlink() or not checkpoint.resolve().is_relative_to(output.resolve()):
        raise ValueError("invalid_checkpoint_path")
    initial = {n: digest(checkpoint / n) for n in FILES}
    checked_adapter(checkpoint, {"candidate": initial})
    changes = compare(adapter, checkpoint, steps)
    checked_adapter(adapter, {"candidate": parent})
    checked_adapter(checkpoint, {"candidate": initial})
    return {
        "steps": steps,
        "changes": changes,
        "parent": parent,
        "candidate": initial,
        "checkpoint": str(checkpoint.relative_to(job)),
    }


def run(args):
    for key in ("model", "adapter", "receipt", "manifest", "train", "out"):
        setattr(args, key, private_path(getattr(args, key)).resolve())
    data = args.train.read_bytes()
    manifest = args.manifest.read_bytes()
    steps = training_data(
        manifest,
        args.digest,
        data,
        lamp_groups=getattr(args, "lamp_groups", False),
        turn_review=getattr(args, "turn_review", False),
        joint_supervision=getattr(args, "joint_supervision", False),
    )
    if json.loads((args.model / "config.json").read_bytes()).get("model_type") != "qwen3_5":
        raise ValueError("base_model_type")
    parent = checked_adapter(args.adapter, json.loads(args.receipt.read_bytes()))
    job = args.out
    if any(job.is_relative_to(p) for p in (args.model, args.adapter)) or job.exists():
        raise ValueError("new_private_output_required")
    if args.check_only:
        return {"steps": steps, "rows": steps * ACCUMULATION, "trained": False}
    if sys.platform != "linux":
        raise RuntimeError("linux_gpu_runtime_required")
    validate_limits()
    os.umask(0o077)
    os.nice(max(12 - os.nice(0), 0))
    job.mkdir(mode=0o700)
    (job / "data").mkdir(mode=0o700)
    (job / "data/train.jsonl").write_bytes(data)
    for split in ("test", "validation"):
        (job / "data" / (split + ".jsonl")).touch(exist_ok=False)
    inputs = dict(
        schema=json.loads(manifest)["version"],
        manifest_sha256=args.digest,
        train_sha256=sha(data),
        plugin_sha256=digest(PLUGIN),
        model_config_sha256=digest(args.model / "config.json"),
        seed=18,
        data_seed=42,
        accumulation=ACCUMULATION,
        learning_rate=2e-5,
    )
    (job / "inputs.json").write_bytes(encoded(inputs))
    start = time.monotonic()
    train_process(command(args.model, args.adapter, job / "candidate", steps), job)
    seconds = round(time.monotonic() - start, 2)
    result = checked_result(job, args.adapter, steps, parent)
    if (
        digest(job / "data/train.jsonl") != inputs["train_sha256"]
        or digest(PLUGIN) != inputs["plugin_sha256"]
        or digest(args.model / "config.json") != inputs["model_config_sha256"]
    ):
        raise ValueError("training_input_changed")
    result.update(inputs=inputs, seconds=seconds)
    with (job / "training.json").open("xb") as out:
        out.write(encoded(result))
    return {"steps": steps, "seconds": seconds, "trained": True, "device_commands": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "receipt", "manifest", "train", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--digest", required=True)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--lamp-groups", action="store_true")
    p.add_argument("--turn-review", action="store_true")
    p.add_argument("--joint-supervision", action="store_true")
    args = p.parse_args()
    try:
        print(json.dumps(run(args)))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.TimeoutExpired):
        p.error("Could not verify inputs or complete training. Check the private job directory.")


if __name__ == "__main__":
    main()
