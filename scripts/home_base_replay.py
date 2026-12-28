"""Run a private, local smart-home candidate against stored room observations.

Read JSONL records {room, snapshot, text[, registered_scenes, registered_rooms]}. The file is
an offline export, never a gateway endpoint. Output contains private proposals.
Use PYTHONPATH=src in the pinned 9B runtime. No networking or write transport.
"""

import argparse
import json
import os
from pathlib import Path

from home_target_score import digest, load_engine, option_probabilities, score_option_rows

from ldm.home_base_yeelight import advise, from_snapshot

FILES = ("adapter_config.json", "adapter_model.safetensors", "scoring_head.safetensors")


def checked_adapter(path, receipt):
    if (
        type(receipt) is not dict
        or type(receipt.get("candidate")) is not dict
        or set(receipt["candidate"]) != set(FILES)
    ):
        raise ValueError("invalid_training_receipt")
    if not path.is_dir() or any(
        (path / name).is_symlink()
        or not (path / name).is_file()
        or digest(path / name) != receipt["candidate"][name]
        for name in FILES
    ):
        raise ValueError("candidate_mismatch")
    return receipt["candidate"]


def runtime(model, adapter, receipt):
    from swift.model.decision_head import maybe_load_trained_scoring_head

    checked_adapter(adapter, receipt)
    engine = load_engine(model, adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise RuntimeError("missing_trained_scoring_head")
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    checked_adapter(adapter, receipt)

    def score(rows):
        responses, elapsed = score_option_rows(engine, rows)
        return [option_probabilities(response) for response in responses], round(elapsed)

    return score


def replay(record, score):
    if type(record) is not dict or not {"room", "snapshot", "text"} <= record.keys() <= {
        "room",
        "snapshot",
        "text",
        "registered_scenes",
        "registered_rooms",
    }:
        raise ValueError("invalid_private_input")
    scenes = record.get("registered_scenes", [])
    if type(scenes) is not list:
        raise ValueError("invalid_scene_registry")
    room = from_snapshot(record["room"], record["snapshot"], registered_scenes=tuple(scenes))
    names = record.get("registered_rooms", [])
    if type(names) is not list or ("registered_rooms" in record and not names):
        raise ValueError("invalid_site_rooms")
    return advise(room, record["text"], score, registered_rooms=tuple(names))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "receipt", "input", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if any(path.resolve().is_relative_to(root) for path in vars(args).values()):
        p.error("Keep all data, weights and private receipts outside the repository")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    receipt = json.loads(args.receipt.read_bytes())
    score = runtime(args.model, args.adapter, receipt)
    n = 0
    with (
        args.input.open(encoding="utf-8") as src,
        open(args.output, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as dst,
    ):
        for line in src:
            result = replay(json.loads(line), score)
            print(json.dumps(result, ensure_ascii=False), file=dst, flush=True)
            n += 1
    print(json.dumps({"proposals": n, "device_commands": 0}))


if __name__ == "__main__":
    main()
