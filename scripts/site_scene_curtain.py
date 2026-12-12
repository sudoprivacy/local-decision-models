"""Use the site's existing model credential for a commissioned, site-scored curtain."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from office_scene_plan import catalog, verified_actions
from site_curtain_turn import curtain_policy, curtain_turn


def registration_path(config, scene_id, revision):
    scope = [config["actor"], config["thread"], scene_id, revision]
    key = hashlib.sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()
    return Path(config["ledger"]).parent / ("curtain-scene-" + key + ".json")


def registration(binding_path, config, status, scene):
    step, = (s for s in scene["steps"] if s["targets"] == "room_curtains")
    motors = [r for r in status["read_nodes"] if r["product_type"] == 6]
    if "labels" in step:
        selected = step["labels"]
        if not isinstance(selected, list) or len(selected) != 1:
            raise ValueError("Site-scored curtain requires a single commissioned motor")
        motors = [r for r in motors if r["label"] == selected[0]]
    motor, = motors
    goal = step["goal"]
    grant = curtain_policy(config)
    if (grant["node_id"] != motor["node_id"] or grant["room_id"] != motor["room_id"]
            or grant["gateway_identity"] != status["gateway_identity"] or goal not in grant["positions"]):
        raise ValueError("Registered scene differs from the commissioned motor")
    return {"binding": str(binding_path.resolve(strict=True)), "scene_id": scene["id"], "revision": scene["revision"],
            "label": motor["label"], "goal": goal, "curtain_policy_sha256": config["curtain_policy_sha256"],
            **{key: grant[key] for key in ("node_id", "room_id", "gateway_identity")}}


def run(config, body, still_enrolled, model, *, connect):
    if (config.get("curtain_web_score_key_file") or not config.get("curtain_policy_sha256")
            or not isinstance(body, dict) or set(body) != {"actor", "thread", "message", "text", "scene"}
            or any(body[k] != config[k] for k in ("actor", "thread")) or not still_enrolled()):
        raise PermissionError("Expected the enrolled employee's site-scored curtain")
    proof = body["scene"]
    if (not isinstance(proof, dict) or set(proof) != {"scene_id", "revision", "catalog_revision"}
            or not isinstance(proof["scene_id"], str)
            or any(not isinstance(proof[k], str) or not re.fullmatch("[a-f0-9]{64}", proof[k])
                   for k in ("revision", "catalog_revision"))):
        raise ValueError("Expected a registered scene reference")
    path = registration_path(config, proof["scene_id"], proof["revision"])
    if not path.is_file():
        raise PermissionError("Scene is not registered at the field service")
    record = json.loads(path.read_bytes())
    grant = curtain_policy(config)
    if (any(record[k] != grant[k] for k in ("node_id", "room_id", "gateway_identity"))
            or record["curtain_policy_sha256"] != config["curtain_policy_sha256"]
            or record["scene_id"] != proof["scene_id"] or record["revision"] != proof["revision"]
            or type(record["goal"]) is not int or record["goal"] not in grant["positions"]):
        raise PermissionError("Motor registration changed")
    binding_file = Path(record["binding"])
    binding_bytes = binding_file.read_bytes()
    binding = json.loads(binding_bytes)
    directory = catalog(binding)
    if (any(binding[k] != config[k] for k in ("actor", "thread")) or directory["revision"] != proof["catalog_revision"]
            or binding.get("room_batch_control") is not True or binding.get("curtain_control") is not True
            or binding.get("curtain_policy_sha256") != config["curtain_policy_sha256"]
            or binding.get("curtain_web_score_key_file")
            or not any(s["id"] == record["scene_id"] and s["revision"] == record["revision"] for s in binding["registered_scenes"])):
        raise PermissionError("Scene was replaced or withdrawn")
    meta, = (s for s in directory["scenes"] if s["id"] == record["scene_id"])
    goal = record["goal"]

    def current_grant():
        try:
            return still_enrolled() and binding_file.read_bytes() == binding_bytes
        except OSError:
            return False

    def score(cfg, text, _schema, observation):
        selected = model(cfg, text, "residential.scene.catalog.v1", directory)
        if (selected.get("action") != "run_scene" or selected.get("revision") != directory["revision"]
                or selected.get("scene_id") != meta["id"] or type(selected.get("inference_ms")) is not int
                or selected["inference_ms"] < 0):
            raise ValueError("Site model did not select the registered scene")
        before = observation["position"]
        elapsed = selected["inference_ms"]
        if before != goal:
            step = {"label": record["label"], "property": "position_percent", "channel": None, "before": before, "goal": goal}
            frame = {"scene": meta, "revision": record["revision"], "observed_at": datetime.now(UTC).isoformat(), "steps": [step]}
            advice = model(cfg, text, "residential.scene.steps.v1", frame)
            verified_actions(frame, advice)
            elapsed += advice["inference_ms"]
        return {"model_action": "keep" if before == goal else "set_position", "position_before": before,
                "proposed_position": goal, "inference_ms": elapsed}

    request = {k: body[k] for k in ("actor", "thread", "message", "text")}
    return curtain_turn(config, request, score, current_grant, connect=connect, signed_goal=goal, raw_request=True,
                        source_scope=proof)
