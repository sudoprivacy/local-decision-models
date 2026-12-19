"""Score the private synthetic bundle with a freshly loaded target model/adapter."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_engine(model, adapter):
    import torch

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("target_gpu_required")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 25 * 2**30 / total))
    import home_swift_plugin
    from swift.infer_engine import TransformersEngine
    from transformers import BitsAndBytesConfig

    engine = TransformersEngine(
        str(model),
        model_type=home_swift_plugin.MODEL_TYPE,
        task_type="decision",
        adapters=[str(adapter)] if adapter else None,
        torch_dtype=torch.bfloat16,
        attn_impl="sdpa",
        device_map={"": 0},
        max_batch_size=1,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["model.visual", "model.visual.merger", "lm_head"],
        ),
    )
    engine.template.max_length = 2048
    return engine


def _typed_json(value, *, room=True, device_map=False):
    """Keep the original separators between devices and around the room envelope."""
    if not isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    envelope = room and isinstance(value.get("设备"), dict)
    parts = []
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("Expected string field names in a room observation")
        keep = envelope or device_map or isinstance(item, (dict, list, str))
        nested = _typed_json(item, room=False, device_map=envelope and key == "设备")
        parts.append(json.dumps(key, ensure_ascii=False) + (": " if keep else ":") + nested)
    return "{" + (", " if envelope or device_map else ",").join(parts) + "}"


def _flat_read_json(state):
    """Only compact flat rows. Preserve the original layout of channel maps."""
    def encode(value, level):
        if (not isinstance(value, dict) or level > 2
                or (level == 2 and any(isinstance(item, dict) for item in value.values()))):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        entries = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Expected string field names in a room observation")
            scalar = not isinstance(item, (list, str, dict))
            separator = ":" if level == 2 and scalar else ": "
            entries.append(json.dumps(key, ensure_ascii=False) + separator + encode(item, level + 1))
        return "{" + ("," if level == 2 else ", ").join(entries) + "}"

    return encode(state, 0)


def _record_read_json(state):
    """Preserve room-level separators and compact the records within each map."""
    def name(key):
        if not isinstance(key, str):
            raise ValueError("Expected string field names in a room observation")
        return json.dumps(key, ensure_ascii=False)

    def emit(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    def record(value):
        if not isinstance(value, dict):
            return emit(value)
        return "{" + ",".join(
            name(key) + (": " if isinstance(item, (str, list, dict)) else ":") + emit(item)
            for key, item in value.items()
        ) + "}"

    def field(value):
        if not isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        return "{" + ",".join(name(key) + ":" + record(item) for key, item in value.items()) + "}"

    return "{" + ", ".join(name(key) + ": " + field(value) for key, value in state.items()) + "}"


def _read_request(request, state, *, typed=False, flat=False, records=False):
    # Preserve the exact token content inside all strings, in particular the
    # original utterance. Fall back unchanged for any other plugin contract.
    messages = request.get("messages")
    if (isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict)
            and messages[0].get("role") == "user"
            and messages[0].get("content") == json.dumps(state, ensure_ascii=False, allow_nan=False)):
        if records:
            packed = _record_read_json(state)
        elif flat:
            packed = _flat_read_json(state)
        else:
            packed = _typed_json(state) if typed else json.dumps(
                state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return {**request, "messages": [{**messages[0], "content": packed}]}
    return request


def score_option_rows(engine, rows, *, dense_read_json=False):
    import home_swift_plugin
    import torch
    from swift.infer_engine import RequestConfig

    requests = [home_swift_plugin.home_decision_request(state, question) for state, question in rows]
    if dense_read_json:
        (request,) = requests
        requests = [_read_request(request, rows[0][0], typed=dense_read_json == "typed",
                                  flat=dense_read_json == "flat", records=dense_read_json == "records")]
    torch.cuda.synchronize()
    started = time.perf_counter()
    responses = engine.infer(requests, RequestConfig(stream=False), use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000
    if len(responses) != len(requests):
        raise ValueError("decision response count mismatch")
    return responses, elapsed


def option_probabilities(response):
    if isinstance(response, Exception):
        raise response
    content = response.choices[0].message.content
    if isinstance(content, str):
        content = json.loads(content)
    return content[0]["probs"]


def score_options(engine, state, question, *, dense_read_json=False):
    kwargs = {"dense_read_json": dense_read_json} if dense_read_json else {}
    responses, elapsed = score_option_rows(engine, [(state, question)], **kwargs)
    return {"probabilities": option_probabilities(responses[0]), "latency_ms": elapsed}


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "bundle.json").read_text())
    if digest(args.bundle / "records.json") != manifest["records_sha256"]:
        raise RuntimeError("bundle_integrity_failed")
    rows = json.loads((args.bundle / "records.json").read_text())
    if args.limit:
        rows = rows[: args.limit]
    engine = load_engine(args.model, args.adapter)
    results = []
    for row in rows:
        state, question = row["model_input"]["state"], row["model_input"]["questions"][0]
        results.append({"id": row["id"], **score_options(engine, state, question)})
        print(json.dumps({"scored": len(results), "total": len(rows)}), flush=True)
    adapter_files = {}
    if args.adapter:
        for name in ("adapter_model.safetensors", "scoring_head.safetensors", "scoring_head.json"):
            adapter_files[name] = digest(args.adapter / name)
    output = {
        "schema_version": 1,
        "decision_source": "ms_swift_qwen3_5_9b_single_forward",
        "model_id": "Qwen/Qwen3.5-9B-Base",
        "model_revision": "modelscope:f3507de96f70f0056e2d441fe4cc6e9ded117382",
        "backbone_precision": "bitsandbytes_nf4_double_quant_bf16_compute",
        "bundle_sha256": digest(args.bundle / "bundle.json"),
        "checkpoint_sha256": adapter_files.get("adapter_model.safetensors"),
        "adapter_artifacts": adapter_files,
        "gpu": torch.cuda.get_device_name(0),
        "loaded_parameter_count": sum(p.numel() for p in engine.model.parameters()),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "calibration_established": False,
        "rows": results,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
