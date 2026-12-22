"""Derive a site-local lamp repeat grant from an operator-selected native approval.

This read-only helper never enumerates candidates or grants by itself. Review the
complete employee request first, including any additional targets, conditions
or scheduling. Supply the operator's expected verb and exact device names and
the digest of the reviewed original words separately from the journal.
"""

import hashlib
import json


def derive_key(batch, policy, snapshot, reviews, batches, message, *, text_digest, action, names):
    identity = (policy["actor"], policy["thread"], message)
    row = reviews.execute("SELECT offer FROM reviews WHERE actor=? AND thread=? AND message=? AND status='claimed'",
                          identity).fetchone()
    saved = batches.execute("SELECT plan FROM batches WHERE actor=? AND thread=? AND source=? AND state='complete'",
                            identity).fetchone()
    if not row or not saved:
        raise ValueError("Missing human review or completed batch")
    offer, plan = json.loads(row[0]), json.loads(saved[0])
    final = plan.pop("final_readback")
    count = len(names)
    if (set(offer) != {"batch", "raw_digest"} or offer["batch"] != plan or offer["raw_digest"] != text_digest
            or hashlib.sha256(plan["text"].encode()).hexdigest() != text_digest
            or action != plan["action"] or [m["name"] for m in plan["members"]] != list(names)
            or final.get("status") != "verified" or final.get("retained_lamps_changed", 0) != 0
            or any(final.get(k) != count for k in ("targets", "at_goal", "verified_writes"))):
        raise ValueError("Unverified or different operation")
    return batch.repeat_key(policy, plan, snapshot)
