"""Overlap a catalog-only model vote with a fresh room read, without field effects."""

import json
from concurrent.futures import ThreadPoolExecutor


def catalog_decision(score, request, text, catalog):
    frame = "residential.scene.catalog.v1\n" + json.dumps(catalog, ensure_ascii=False)
    result = json.loads(score(request, frame, text).text)
    if (not isinstance(result, dict) or result.get("mode") != "advice" or result.get("executed") is not False
            or result.get("model") != "home-decision-9b" or result.get("revision") != catalog["revision"]
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0):
        raise ValueError("Scene vote does not match this catalog")
    action, scene = result["action"], result["scene_id"]
    if action == "run_scene":
        if scene not in {s["id"] for s in catalog["scenes"]}:
            raise ValueError("Unregistered scene")
    elif action not in ("delegate", "clarify_scene") or scene is not None:
        raise ValueError("Unknown scene routing decision")
    return result


def read_with_vote(read, select):
    # Run the room read in the worker. Model calls stay in the original request context.
    with ThreadPoolExecutor(max_workers=1) as pool:
        read_result = pool.submit(read)
        vote = select()
        return read_result.result(), vote
