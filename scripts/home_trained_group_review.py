"""Serve a trained per-lamp decision role over a private local socket on the model host."""
import argparse
import json
import os
import socketserver
from datetime import datetime
from pathlib import Path

from group_power_verifier import group_inventory


def checked_checkpoint(adapter_manifest, weights_path, weights_sha256):
    from home_target_score import digest

    metadata = json.loads(adapter_manifest.read_bytes())
    adapter = adapter_manifest.parent / metadata["checkpoint"]
    digests = metadata["candidate"]
    required = {"adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors"}
    if not required.issubset(digests) or any(digest(adapter / k) != v for k, v in digests.items()):
        raise ValueError("Group decision adapter does not match its manifest")
    if digest(weights_path) != weights_sha256:
        raise ValueError("Group decision readout digest differs")
    return adapter


def load_review(base, adapter_manifest, weights_path, weights_sha256, *, prefill_graph=False, choice_readout=False):
    from safetensors.torch import load_file
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head
    import home_joint_swift_plugin as joint
    from home_target_score import load_engine
    from family_context import with_family_context
    from score_power_polarity import score_polarity_group

    adapter = checked_checkpoint(adapter_manifest, weights_path, weights_sha256)
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Group decision scoring head missing")
    if prefill_graph:
        from home_prefill_graph import enable_prefill_graph

        enable_prefill_graph(engine.model)
    if choice_readout:
        from home_joint_choice_readout import enable_joint_choice_readout

        enable_joint_choice_readout(engine.model)
    engine.max_batch_size = 2
    engine.template.truncation_strategy = "raise"
    head = get_scoring_head(engine.model)
    weights = load_file(str(weights_path), device="cuda")
    def review(frame, text):
        result, _ = score_polarity_group(engine, head, weights, frame, text, context=with_family_context)
        return result["fitted"]
    return review


class GroupReviewHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        try:
            data = self.rfile.readline(32769)
            if len(data) > 32768 or not data.endswith(b"\n"):
                raise ValueError("Incomplete group review")
            query = json.loads(data)
            if not isinstance(query, dict) or set(query) != {"observation", "text"}:
                raise ValueError("Unexpected group review fields")
            frame, text = query["observation"], query["text"]
            group_inventory(frame)
            if datetime.fromisoformat(frame["observed_at"]).tzinfo is None:
                raise ValueError("Missing observation time zone")
            if not isinstance(text, str) or not text.strip() or len(text) > 4096:
                raise ValueError("Missing or oversized employee text")
            result = self.server.review(frame, text)
        except (TypeError, KeyError, ValueError, RuntimeError, OSError):
            result = {"error": "group_review_unavailable"}
        self.wfile.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode() + b"\n")


def serve(path, review):
    if not path.is_absolute() or path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory owned by the model service")
    os.umask(0o077)
    with socketserver.UnixStreamServer(str(path), GroupReviewHandler) as server:
        server.review = review
        try:
            server.serve_forever()
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter-manifest", type=Path, required=True)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--readout-sha256", required=True)
    parser.add_argument("--choice-readout", action="store_true", help="Project only the joint choice columns.")
    parser.add_argument(
        "--prefill-graph", action="store_true",
        help="Use the verified Qwen3.5 prefill implementation for the independent lamp review.",
    )
    args = parser.parse_args()
    serve(args.socket, load_review(
        args.base, args.adapter_manifest, args.readout, args.readout_sha256,
        prefill_graph=args.prefill_graph, choice_readout=args.choice_readout,
    ))
