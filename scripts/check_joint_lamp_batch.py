"""Compare packed fields with a batch of independent fields on the same checkpoint and prompt."""

import json
import time
from collections import Counter
from pathlib import Path
from statistics import median

from home_target_score import digest, load_engine
from joint_lamp_decision import ballot, decision, model_request
from score_lamp_pair_power import outcome


def main(root):
    import torch
    import home_joint_swift_plugin as joint
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import maybe_load_trained_scoring_head

    expected = json.loads((root / "training.json").read_bytes())
    adapter = root / expected["checkpoint"]
    if any(digest(adapter / name) != sha for name, sha in expected["candidate"].items()):
        raise ValueError("Unexpected adapter")
    corpus = root / "held.private.json"
    if digest(corpus) != json.loads((root / "design.json").read_bytes())["held"]:
        raise ValueError("Evaluation inputs changed")
    engine = load_engine(Path("/previous/nf4"), adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Missing trained readout")
    engine.max_batch_size = 5
    counts, times = Counter(), {"packed": [], "batch": []}
    cfg = RequestConfig(stream=False)

    with (root / "paired.private.jsonl").open("x", encoding="utf8") as out:
        for i, case in enumerate(json.loads(corpus.read_bytes())):
            if case["suite"] != "unseen":
                continue
            row = ballot(case["text"], case["names"])
            packed = [model_request(row)]
            separate = [model_request({**row, "questions": [q]}) for q in row["questions"]]
            votes = {}
            modes = [("packed", packed), ("batch", separate)]
            for mode, packets in (modes[::-1] if i % 2 else modes):
                torch.cuda.synchronize()
                start = time.monotonic()
                replies = engine.infer(packets, cfg, use_tqdm=False)
                torch.cuda.synchronize()
                ms = (time.monotonic() - start) * 1000
                scores = []
                for reply in replies:
                    if isinstance(reply, Exception):
                        raise reply
                    content = reply.choices[0].message.content
                    items = json.loads(content) if isinstance(content, str) else content
                    if len(items) != (len(row["questions"]) if mode == "packed" else 1):
                        raise ValueError("Unexpected field count")
                    scores.extend(items)
                scope, members, plan = decision(scores, case["names"])
                votes[mode] = dict(scope=scope, members=members, plan=plan, ms=round(ms, 2))
                times[mode].append(ms)
                counts[f"{mode}_{'execute' if case['want'] else 'control'}_{outcome(case, plan)}"] += 1
            counts["cases"] += 1
            counts["different_scope"] += votes["packed"]["scope"] != votes["batch"]["scope"]
            counts["different_members"] += votes["packed"]["members"] != votes["batch"]["members"]
            out.write(json.dumps(dict(i=i, **votes)) + "\n")
    report = {"counts": counts, "median_ms": {k: round(median(ms), 1) for k, ms in times.items()}}
    (root / "paired.summary.json").write_text(json.dumps(report))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main(Path("/job"))
