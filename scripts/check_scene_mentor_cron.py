"""Check mentor-produced proposals with MossWork's native cron tools in a temporary, paused instance."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from langgraph.config import var_child_runnable_config
from octop.config import MossworkConfig
from octop.infra.cron.manager import CronManager
from octop.infra.cron.tools import build_cronjob_tools
from octop.infra.db.migrate import run_migrations
from octop.infra.db.pool import SqlitePool
from octop.infra.db.services import build_shared_services
from octop.infra.utils.paths import PathLayout
from octop.infra.utils.ulid import new_ulid

from scene_booking_mentor import native_proposal


async def check(root, packet, answers, *, check_create_retries=False):
    db = SqlitePool(root / "mosswork.db")
    run_migrations(db)
    services = build_shared_services(db=db, paths=PathLayout(root), config=MossworkConfig())
    uid = services.repos.user_repo.create(username="synthetic", password_hash="unused", role="user")
    aid = new_ulid()
    services.repos.agent_repo.create(agent_id=aid, user_id=uid, name="scene test")
    session = f"{aid}:dashboard:{uid}:dm"
    registry = SimpleNamespace(get_session=lambda key: SimpleNamespace(agent_id=aid, user_id=uid) if key == session else None)
    mgr = CronManager(gateway=SimpleNamespace(thread_registry=registry), delivery_service=None,
                      repos=services.repos, timezone="UTC")
    token = var_child_runnable_config.set({"configurable": {"agent_id": aid, "user": str(uid), "session_key": session}})
    counts = Counter()
    tools = {tool.name: tool for tool in build_cronjob_tools(mgr)}
    now = datetime.fromisoformat(packet["now"])
    scenes, bookings = packet["scenes"], packet["bookings"]
    by_id = {row["id"]: row for row in packet["rows"]}
    if len(answers) != len(by_id) or {r["id"] for r in answers} != set(by_id):
        raise ValueError("missing or duplicate model receipts")

    async def invoke(name, args):
        result = json.loads(await tools[name].ainvoke(args))
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"{name} failed in the isolated instance")
        return result

    await mgr.boot(paused=True)
    try:
        for result in answers:
            sample = by_id[result["id"]]
            calls = result.get("calls", [])
            proposal = None
            try:
                proposal = native_proposal(calls, scenes, bookings, now)
                fn = calls[0]["function"]
                exact = [fn["name"], json.loads(fn["arguments"])] == sample["wanted"]
            except (TypeError, KeyError, ValueError):
                exact = False
                counts["invalid_or_incomplete"] += 1
            if not exact:
                counts["incorrect"] += 1
                counts["incorrect_write_proposal"] += int(proposal is not None)
                continue
            counts["exact"] += 1
            counts["exact_" + fn["name"]] += 1
            if proposal is None:
                assert await invoke("cronjob_list", {}) == []
                continue
            name, args = proposal
            if name == "cronjob_create":
                cfg = {"agent_id": aid, "user": str(uid), "session_key": session}
                if check_create_retries:
                    cfg["cron_creation_request_key"] = f"synthetic-turn-{result['id']}"
                key_token = var_child_runnable_config.set({"configurable": cfg})
                try:
                    created = await invoke(name, args)
                    if check_create_retries:
                        retried = await invoke(name, args)
                        assert retried["id"] == created["id"] and len(await invoke("cronjob_list", {})) == 1
                    job = await invoke("cronjob_get", {"cron_id": created["id"]})
                    assert all(job[k] == v for k, v in args.items()) and job["session_key"] == session
                    await invoke("cronjob_delete", {"cron_id": job["id"]})
                    if check_create_retries:
                        replay = json.loads(await tools[name].ainvoke(args))
                        assert "error" in replay and await invoke("cronjob_list", {}) == []
                        counts["verified_create_retry_and_cancel"] += 1
                finally:
                    var_child_runnable_config.reset(key_token)
            else:
                # A model sees scoped booking aliases; only the DB supplies real job IDs.
                existing = next(b for b in bookings if b["id"] == args["cron_id"])
                seed = [{"type": "function", "function": {"name": "create_booking", "arguments": json.dumps({
                    "scene_id": existing["scene_id"], "local_time": existing["local_time"]})}}]
                seed_name, seed_args = native_proposal(seed, scenes, bookings, now)
                before = await invoke(seed_name, seed_args)
                args = {**args, "cron_id": before["id"]}
                await invoke(name, args)
                if name == "cronjob_update":
                    job = await invoke("cronjob_get", {"cron_id": before["id"]})
                    assert job["trigger"] == args["trigger"]
                    assert all(job[k] == before[k] for k in ("id", "name", "session_key", "prompt", "task_type", "fresh_thread"))
                    await invoke("cronjob_delete", {"cron_id": job["id"]})
            assert await invoke("cronjob_list", {}) == []
            counts["native_" + name] += 1
        counts["jobs_left"] = len(await invoke("cronjob_list", {}))
    finally:
        await mgr.shutdown()
        var_child_runnable_config.reset(token)
        await asyncio.sleep(0)
        db.close()
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--check-create-retries", action="store_true")
    args = parser.parse_args()
    packet = json.loads(args.packet.read_bytes())
    answers = [json.loads(s) for s in args.answers.read_bytes().splitlines()]
    with TemporaryDirectory() as tmp:
        result = asyncio.run(check(Path(tmp), packet, answers, check_create_retries=args.check_create_retries))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
