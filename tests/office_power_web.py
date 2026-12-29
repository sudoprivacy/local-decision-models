"""Isolated MossWork client for office_power_native.py. Only test credentials exist here."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def load_web(checkout):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()

    if git("rev-parse", "HEAD") != "fd3cab8479cde8bc5d1d2cff953201d9fe2b9876" or git("status", "--porcelain"):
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


def main():
    web = load_web(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as root:
        key = Path(root) / "fixture.key"
        key.write_bytes(b"test-only-scoring-key" * 3)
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
            if submit(web, policy, row) != first:
                raise ValueError("changed_replay_receipt")
            print(json.dumps(first, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
