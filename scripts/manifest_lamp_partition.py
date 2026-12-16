"""Pin an already staged, private lamp adapter for an isolated provider run."""
import argparse
import hashlib
import json
from pathlib import Path

from home_partition_vote import checked_checkpoint


def write_manifest(checkpoint, output):
    root = output.parent.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    relative = checkpoint.relative_to(root)
    if not relative.parts or not checkpoint.is_dir():
        raise ValueError("Expected a checkpoint directory below the manifest directory")
    hashes = {}
    for name in ("adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors", "scoring_head.json"):
        path = (checkpoint / name).resolve(strict=True)
        if path.parent != checkpoint or not path.is_file():
            raise ValueError("Expected a local checkpoint artifact")
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    data = json.dumps({"checkpoint": relative.as_posix(), "candidate": hashes}, sort_keys=True).encode()
    with output.open("xb") as stream:
        stream.write(data)
    digest = hashlib.sha256(data).hexdigest()
    if checked_checkpoint(output, digest) != checkpoint:
        raise ValueError("Unexpected staged checkpoint")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Verified private adapter directory")
    parser.add_argument("output", type=Path, help="New manifest in an ancestor of the adapter directory")
    args = parser.parse_args()
    print(write_manifest(args.checkpoint, args.output))
