"""Time two score-only passes of the sole registered office scene before a demo.

Use the installed Windows gateway interpreter and the native employee binding.
This does not submit a chat turn, score steps, query the room or request a write.
The first pass can prime model activations. Neither pass proves a cache hit.
"""

import argparse
import hashlib
import http.client
import json
import sys
import time
import uuid
from pathlib import Path

from ldm.site_approval import approval_active

sys.path.append(str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))


def registration(binding):
    import office_site as site
    from provision_office_lamp_credentials import require_private_paths

    data = site.DATA
    folder = data / "read-profile"
    pointer, active = data / "enrolled.json", data / "turn.json"
    require_private_paths([data, folder, pointer, active, binding.parent, binding])
    profile = Path(json.loads(pointer.read_bytes())["profile"])
    if profile.parent != folder or profile.resolve(strict=True) != profile:
        raise ValueError("Unexpected profile")
    require_private_paths([profile])
    # The installer probes each registered lamp with the field CLI. A model-only
    # check needs only the active actor, approval and pinned model credential.
    files = [binding, pointer, profile, active]
    before = [p.read_bytes() for p in files]
    employee, enrolled, doc, turn = map(json.loads, before)
    if (Path(enrolled["profile"]) != profile or "model_endpoint_sha256" in doc
            or any(doc.get(k) != turn.get(k) for k in ("actor", "thread", "expires_at", "grant_lifetime"))):
        raise ValueError("Registration changed")
    if "grant_lifetime" in doc:
        proof = site.durable_binding(profile, doc)
        if any(turn.get(k) != v for k, v in proof.items()):
            raise ValueError("Approval changed")
        require_private_paths([Path(proof["approval_file"])])
    key = (folder / doc["control"]["model_key_file"]).absolute()
    if key.parent != folder or Path(turn["model_key_file"]) != key or key.resolve(strict=True) != key:
        raise ValueError("Unexpected model credential")
    require_private_paths([key])
    raw = key.read_bytes().strip()
    if len(raw) < 32:
        raise ValueError("Missing model credential")
    digest = hashlib.sha256(raw).hexdigest()
    if turn.get("model_key_sha256", digest) != digest:
        raise ValueError("Credential changed")
    turn["model_key_sha256"] = digest

    def current():
        return (all(p.read_bytes() == original for p, original in zip(files, before, strict=True))
                and hashlib.sha256(key.read_bytes().strip()).hexdigest() == digest)

    return turn, employee, current


def measure(turn, employee, current, report):
    from office_scene_plan import catalog
    from site_lamp_turn import MODEL, model_decision

    if (turn.get("model_origin") != "http://127.0.0.1:18769" or "model_endpoint_sha256" in employee
            or not employee.get("scene_booking")
            or any(not turn.get(k) or turn[k] != employee.get(k) for k in ("actor", "thread"))):
        raise ValueError("Expected the registered native office scene route")
    visible = catalog(employee)
    entry, = visible["scenes"]
    target = {"revision": visible["revision"], "scene_id": entry["id"]}

    def check():
        if not current() or not approval_active(turn):
            raise ValueError("Inactive or changed registration")

    def ask(stage, schema, payload, fields):
        report["stage"] = stage
        check()
        start = time.perf_counter_ns()
        reply = model_decision(turn, entry["name"], schema, payload)
        elapsed = time.perf_counter_ns() - start
        check()
        expected = {"model": MODEL, "mode": "advice", "executed": False, **fields}
        duration = reply["inference_ms"]
        if (set(reply) != set(expected) | {"inference_ms"} or type(duration) is not int or duration < 0
                or reply["executed"] is not False or any(reply[k] != v for k, v in expected.items() if v is not None)):
            raise ValueError("Unexpected scene advice")
        timings[stage] = {"inference_ms": duration, "client_ms": round(elapsed / 1e6, 3)}
        return reply

    previous = None
    for label in ("first", "repeat"):
        timings = {}
        report[label] = timings
        ask("catalog", "residential.scene.catalog.v1", dict(visible, office_turn=uuid.uuid4().hex),
            {**target, "action": "run_scene"})
        purpose = ask("purpose", "residential.request.purpose.v1", {}, {"purpose": None, "operation": None})
        decision = purpose["purpose"], purpose["operation"]
        if decision[0] not in ("operate", "hold") or not isinstance(decision[1], str) or not decision[1]:
            raise ValueError("Scene purpose unavailable")
        if previous is not None and decision != previous:
            raise ValueError("Scene decision changed")
        previous = decision
        if decision[0] == "hold":
            ask("name_review", "residential.scene.name_review.v1",
                {"catalog": visible, "scene_id": entry["id"]}, {**target, "purpose": "operate"})
        timings["sum"] = {k: round(sum(v[k] for v in timings.values()), 3) for k in ("inference_ms", "client_ms")}
    report["stage"] = "scores_checked"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args()
    report = {"stage": "registration", "device_commands_sent": 0}
    try:
        measure(*registration(args.binding.absolute()), report)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, ImportError,
            RuntimeError, http.client.HTTPException) as exc:
        report["error_type"] = type(exc).__name__
    print(json.dumps(report))
    return 0 if report["stage"] == "scores_checked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
