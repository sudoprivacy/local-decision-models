"""Isolated MossWork client for office_power_native.py. Only test credentials exist here."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def load_web(checkout, *, hold_note=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()

    revision = "fd3cab8479cde8bc5d1d2cff953201d9fe2b9876"
    if hold_note is True:
        revision = "5db6a226babac51663c5843744df5e3c9eff940e"
    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
        raise RuntimeError("expected_clean_plugin_checkout")
    source = checkout / "plugins" / "office-lamp" / "main.py"
    spec = importlib.util.spec_from_file_location(
        "fixture_web_plugin", source, submodule_search_locations=[str(source.parent)]
    )
    web = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = web
    spec.loader.exec_module(web)
    return web


def submit(web, policy, row):
    message, text, goals = row["message"], row["text"], row["goals"]
    observed, handles = row["observed"], row["handles"]
    score = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=row["elapsed"])
    if "level" in row:
        return submit_level(web, policy, row)
    if len(goals) == 1:
        ((name, goal),) = goals
        if observed[name][0] is goal:
            raise ValueError("unexpected_unchanged_single")
        named = dict(name=name, online=True, bound=True, power=observed[name][0])
        if handles[name] is not None:
            named["target_handle"] = handles[name]
        score["action"] = "turn_on" if goal else "turn_off"
        signed = web.sign_named_room_power(policy, message, text, named, score)
        receipt = {}
        web.request_lamp(
            None,
            policy,
            message,
            [],
            text,
            room_named=named,
            absolute_goal=goal,
            prepared_score=signed,
            receipt_out=receipt,
        )
        receipt.pop("web_timing_ms", None)
        return [receipt]
    batch = importlib.import_module("fixture_web_plugin.room_batch")
    if len(goals) != 2:
        raise ValueError("unsupported_scope")
    mixed = goals[0][1] is not goals[1][1]
    score["action"] = "set_member_power" if mixed else ("turn_on" if goals[0][1] else "turn_off")
    members = []
    for i, (name, goal) in enumerate(goals):
        member = dict(
            name=name, handle=handles[name], message=batch.child_id(message, i), before=observed[name][0]
        )
        if mixed:
            member["goal"] = goal
        members.append(member)
    return web.dispatch_lamp_group(policy, message, text, members, score)


def submit_level(web, policy, row):
    scores = importlib.import_module("fixture_web_plugin.lamp_score_receipt")
    name, goal = row["level"]
    before = row["observed"][name][1]
    (literal,) = scores.brightness_mentions(row["text"])
    assert literal["value"] == goal and row["observed"][name][0] is True
    lamps = [
        dict(
            product_type=3,
            label=row["labels"][n],
            display_name=n,
            online=True,
            state=dict(power=p, brightness_percent=level, color_temperature_kelvin=k),
        )
        for n, (p, level, k) in row["observed"].items()
    ]
    (selected,) = [r for r in lamps if r["display_name"] == name]
    decision = dict(
        target=selected["label"],
        inference_ms=row["elapsed"],
        action=scores.property_action("brightness_percent", before, goal),
        room_brightness=dict(before=before, goal=goal, mode="set", amount=goal, literal=literal["literal"]),
    )
    policy = dict(
        policy,
        property_policy_sha256=row["enrollment"],
        room_property_receipts=True,
        property_web_score_key_file=str(Path(policy["web_score_key_file"]).with_name("property.key")),
    )
    summary = web.request_property(policy, row["message"], row["text"], lamps, selected, decision)
    if row.get("once") and summary == "该员工会话尚无此设备属性或目标值的有效登记。":
        return [{}]
    if not isinstance(summary, str) or "\n\n" not in summary:
        raise ValueError("missing_signed_property_receipt")
    return [json.loads(summary.rsplit("\n\n", 1)[1])]


def main():
    web = load_web(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as root:
        key = Path(root) / "fixture.key"
        key.write_bytes(b"test-only-scoring-key" * 3)
        key.with_name("property.key").write_bytes(b"test-only-property-key" * 3)
        for line in sys.stdin.buffer:
            row = json.loads(line)
            policy = dict(
                host="127.0.0.1",
                port=row["port"],
                actor="employee",
                thread="room",
                service_key="fixture-replay-only",
                web_score_key_file=str(key),
            )
            first = submit(web, policy, row)
            if not row.get("once") and submit(web, policy, row) != first:
                raise ValueError("changed_replay_receipt")
            print(json.dumps(first, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
