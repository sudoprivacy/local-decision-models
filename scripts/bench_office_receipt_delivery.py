"""Offline comparison of two pinned receipt handlers, including the SQLite append.

Run in an isolated portable Python with --packages, --agents and --core pointing
at trusted release files. No chat requests, models, browser sockets or devices.
The worker result and notification consumer are synthetic. Times stop on entry
to the dashboard owner's socket callback, before transport or browser rendering.
"""

import argparse
import asyncio
import hashlib
import json
import os
import site
import sqlite3
import statistics
import sys
import tempfile
import time
import types
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import office_history_ready as history  # noqa: E402
import office_receipt_spans as spans  # noqa: E402

CORE = "1ada7462c1e2bfa7fc57215c971f034d300519faa0b9edb95b58d69cd34dc424"
ACCESS = "5439380e12ae15c8550b20e89082aaf8c31b2887ff1b8418dd9762cc68379ed2"
AGENT, THREAD, SESSION, MODEL = "fixture", "room", "desk", "fixture/model"
# Coprime with the eight graph updates per group, to rotate snapshot boundaries.
SNAPSHOT_INTERVAL = 13
WAIT_MS = {"quick": 4, "overlap": 65, "before": 110, "edge": 145, "poll": 250, "short": 350}
POLL_MS = {"first_read": 270, "after_first": 350, "second_read": 520, "third_read": 770}


def pinned(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("unverified input " + path.name)
    return data


def module(name, source):
    mod = types.ModuleType(name)
    mod.__file__ = name + ".py"
    sys.modules[name] = mod
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def load_versions(args):
    from moss_memory.storage.backends import sqlite_checkpoint as sc
    from octop.infra import agents

    memory = module("moss_memory.offline_batch", pinned(args.core, CORE)).Memory
    read = pinned(args.agents / "dashboard_read.py", ACCESS)
    receipt = pinned(args.agents / "dashboard_receipt.py", history.RECEIPT_SHA)
    if getattr(args, "pilot", False):
        from octop.infra.agents import dashboard_read
        from octop.infra.agents import dashboard_receipt as candidate

        if Path(dashboard_read.__file__) != args.agents / "dashboard_read.py":
            raise ValueError("unexpected office access checks")
        if not isinstance(getattr(candidate, "_office_receipt_pilot", None), history.ReceiptPilot):
            raise ValueError("missing isolated office pilot")
        checkpoint, delivery = history.pilot_sources(args.agents.parents[2]).values()
        if (Path(sc.__file__).read_bytes() != checkpoint[1]
                or Path(candidate.__file__).read_bytes() != delivery[1]):
            raise ValueError("office pilot differs from pinned copies")
        return memory, [
            (module("original_saver", checkpoint[0].read_bytes()), module("original_delivery", receipt)),
            (sc, candidate),
        ]
    module(agents.__name__ + ".dashboard_read", read)
    saver = pinned(Path(sc.__file__), history.CHECKPOINT_SHA)
    return memory, [
        (sc, module("original_delivery", receipt)),
        (
            module("prepared_saver", history.build_checkpoint_overlay(saver)),
            module("prepared_delivery", history.build_receipt_overlay(receipt)),
        ),
    ]


def dashboard(root, stack, harness):
    from moss_gateway.manager import ChannelManager
    from octop.infra.db.migrate import run_migrations
    from octop.infra.db.pool import SqlitePool
    from octop.infra.db.services import RepoBundle
    from octop.infra.gateway.gateway import Gateway
    from octop.infra.gateway.ws.ws_channel import WebSocketChannel
    from octop.infra.gateway.ws.ws_hub import WebSocketHub

    db = SqlitePool(root / "dashboard.db")
    stack.callback(db.close)
    run_migrations(db)
    repos = RepoBundle.from_pool(db)
    uid = repos.user_repo.create(username="fixture", role="user")
    repos.user_policy_repo.set(uid, "model_access", json.dumps({"model_refs": [MODEL]}))
    repos.agent_repo.create(agent_id=AGENT, user_id=uid, name="lab", default_model=MODEL)
    keys = dict(session_key=SESSION, agent_id=AGENT, user_id=uid, channel_type="dashboard", thread_id=THREAD)
    repos.session_repo.upsert(**keys, chat_type="direct")
    repos.thread_repo.insert(**keys)
    repos.thread_message_repo.mark_projection(THREAD, "ready")
    lock = asyncio.Lock()
    mgr = NS(
        get_agent=lambda _: harness,
        _thread_execution_lock=lambda a, t: lock,
        _repos=repos,
        employee_resources=None,
    )
    frames, others = [], []

    async def receive(frame):
        frames.append((time.perf_counter_ns(), frame))

    async def unrelated(frame):
        others.append(frame)

    hub = WebSocketHub()
    hub.register("owner", receive, user_id=uid)
    hub.register("other", unrelated, user_id=uid + 1)
    hub.register("chat", unrelated)
    hub.subscribe(THREAD, "chat")
    gw = object.__new__(Gateway)
    gw._ws_hub = hub
    gw._channel_manager = ChannelManager(channels={gw.dashboard_channel_id: WebSocketChannel(None, hub=hub)})
    gw._agent_manager = NS(get_row=repos.agent_repo.get)
    gw._thread_registry = NS(get_session=repos.session_repo.get)
    return NS(manager=mgr, gateway=gw, uid=uid, repos=repos, frames=frames, others=others)


async def fixture(root, stack, memory, pair, prepared, size, prepare_pair):
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.channels.delta import DeltaChannel
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import _messages_delta_reducer
    from moss_harness.agent import HarnessAgent

    sc, rc = pair
    conn = sqlite3.connect(root / "graph.db", check_same_thread=False)
    stack.callback(conn.close)
    saver = sc.CompactSqliteSaver(conn)
    saver.setup()
    mem = object.__new__(memory)
    BaseCheckpointSaver.__init__(mem, serde=saver.serde)
    mem._checkpointer = saver

    # Produce real delta snapshots regularly, including a turnover in longer trials.
    class State(TypedDict):
        messages: Annotated[
            list, DeltaChannel(_messages_delta_reducer, list, snapshot_frequency=SNAPSHOT_INTERVAL)
        ]
        memory_contents: dict

    graph = StateGraph(State)
    graph.add_node("desk", lambda _: {})
    graph.add_edge(START, "desk")
    graph.add_edge("desk", END)
    harness = object.__new__(HarnessAgent)
    harness._config = NS(middleware=[])
    harness._graph = graph.compile(checkpointer=mem)
    harness._checkpointer_instance = mem
    env = dashboard(root, stack, harness)
    env.harness, env.rc = harness, rc
    env.scope = (env.uid, AGENT, THREAD, SESSION, MODEL)
    env.owner = None
    if prepared and hasattr(rc, "_office_receipt_pilot"):
        env.owner = rc._office_receipt_pilot
        stack.callback(env.owner.close)
        assert env.owner._scope == env.scope and not hasattr(env.manager, "office_receipt_history")
    elif prepared:
        env.owner = env.manager.office_receipt_history = history.ReceiptHistory(
            *env.scope, prepare_pair=prepare_pair
        )
        stack.callback(env.owner.close)

    # All messages are invented here. No imported thread, credentials or employee records.
    for batch in range(SNAPSHOT_INTERVAL):
        rows = [
            (HumanMessage, AIMessage)[i % 2](content="sample " * 18 + str(i), id=f"old{i}")
            for i in range(batch * size // SNAPSHOT_INTERVAL, (batch + 1) * size // SNAPSHOT_INTERVAL)
        ]
        # One shared content field makes the saver use its compact envelope.
        state = {"messages": rows, "memory_contents": {"fixture": "A" * 1024}}
        await harness._graph.ainvoke(state, {"configurable": {"thread_id": THREAD}})
    env.length = size
    return env


async def transcript(env):
    return await env.harness._read_history_from_graph_state(
        {"configurable": {"thread_id": THREAD, "checkpoint_ns": ""}}
    )


async def trial(env, index, mode, recorder=None, wait_ms=350, *, overlap_ack=False):
    from langchain_core.messages import AIMessage, HumanMessage

    mid = f"request-{index}"
    receipt = env.rc.DashboardPowerReceipt(env.manager, env.gateway, *env.scope, mid)
    # Keep only a reference for accounting. The owner's timer may detach and
    # clear this object during the wait. Never reattach or extend the deadline.
    meter = env.owner._history if env.owner else None
    submissions = meter.submissions if meter else 0
    if meter and (mode == "normal" or mode in WAIT_MS or mode in POLL_MS):
        # Model an expired preparation, even if a previous trial just completed.
        meter.clear()
    before = await transcript(env)
    assert len(before) == env.length
    pair = [
        HumanMessage(content="fixture", id=mid),
        AIMessage(content="provisional", id=f"ack-{index}", additional_kwargs={"office_power_ack_for": mid}),
    ]
    if mode == "unmatched":
        pair[1].additional_kwargs["office_power_ack_for"] = "another-request"
    worker = asyncio.get_running_loop().create_future()
    pending = None
    if overlap_ack:
        from moss_gateway.models import InboundMessage

        manager = env.gateway.channel_manager
        channel = env.gateway.dashboard_channel_id
        key = manager.get_channel(channel).get_debounce_key(
            InboundMessage(channel_id=channel, channel_type="dashboard", content=[],
                           metadata={"session_key": SESSION, "thread_id": THREAD})
        )
        offered = asyncio.Event()

        async def save_ack():
            # The real dashboard starts waiting for readback as soon as the
            # gateway accepts, while this session still owns the first write.
            assert receipt.offer(mid, "fixture", True, worker)
            offered.set()
            await env.harness.aappend_messages(THREAD, pair)
            assert not env.frames
            return time.perf_counter_ns()

        pending = asyncio.create_task(manager.run_in_session(channel, key, save_ack))
        try:
            await asyncio.wait_for(offered.wait(), 5)
        except BaseException:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            if not pending.cancelled():
                pending.result()
            raise
    else:
        await env.harness.aappend_messages(THREAD, pair)
        assert receipt.offer(mid, "fixture", True, worker)
    env.length += 2
    tasks = tuple(env.rc._deliveries)
    assert len(tasks) == 1
    delay_ms = POLL_MS.get(mode, WAIT_MS.get(mode, wait_ms))
    scheduled = (receipt._origin if overlap_ack else time.perf_counter_ns()) + delay_ms * 1_000_000
    # Windows timers can fire early. Use a bounded worker sleep for the
    # simulated device. Include event-loop wakeup slippage in the comparison.
    def ready():
        time.sleep(max(0, scheduled - time.perf_counter_ns()) / 1e9)
        return time.perf_counter_ns()

    ready_at = await asyncio.to_thread(ready)
    resumed = time.perf_counter_ns()
    if mode == "revoked":
        env.repos.user_repo.set_disabled(env.uid, True)
    hits = meter.hits if meter else 0
    if recorder:
        recorder.start()
    start = time.perf_counter_ns()
    worker.set_result(mode != "unknown")
    saved_at = await pending if pending else None
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    events = recorder.stop() if recorder else None
    delta = meter.hits - hits if meter else 0
    if mode == "quick":
        assert delta == 0, "early completion reused an unrelated preparation"
    after = await transcript(env)
    assert not env.others
    assert before == after[: len(before)]
    assert after[len(before)].id == mid and after[len(before) + 1].id == pair[1].id
    records, _ = env.repos.thread_message_repo.page(THREAD, limit=2)
    rid = "lamp-readback:" + mid
    if mode in ("revoked", "unmatched"):
        assert not env.frames and len(after) == env.length
        assert all(rec.message_id != rid for rec in records)
        if mode == "revoked":
            env.repos.user_repo.set_disabled(env.uid, False)
        return None
    env.length += 1
    assert len(env.frames) == 1 and len(after) == env.length
    arrival, frame = env.frames.pop()
    assert frame["type"] == "dashboard_push" and frame["thread_id"] == THREAD
    assert records[-1].message_id == after[-1].id == rid
    assert frame["text"] == after[-1].content
    assert ("仍待核对" if mode == "unknown" else "已读回") in frame["text"]
    marks = receipt._times
    if isinstance(env.owner, history.ReceiptPilot) and meter and env.owner._history is meter:
        assert "receipt_pilot" in marks or worker.done() and not delta
        assert ("receipt_reused" in marks) == (delta > 0)
        assert ("receipt_submitted" in marks) == (meter.submissions > submissions)
    if saved_at is not None:
        assert saved_at <= arrival
    return dict(
        ack_save=(saved_at - receipt._origin) / 1e6 if saved_at is not None else 0,
        spans=spans.measure(events, start, arrival) if recorder else None,
        total=(arrival - start) / 1e6,
        from_due=(arrival - scheduled) / 1e6,
        wakeup=(start - scheduled) / 1e6,
        resume=(resumed - ready_at) / 1e6,
        submissions=meter.submissions - submissions if meter else 0,
        history=marks["history"] - marks["agent"],
        tail=(arrival - receipt._origin) / 1e6 - marks["checked"],
        hits=delta,
        detached=meter is not None and meter is not env.owner._history,
        text=frame["text"],
    )


async def run(args, root):
    memory, versions = load_versions(args)
    with ExitStack() as stack:
        recorder = stack.enter_context(spans.instrument()) if args.profile else None
        sides = [
            await fixture(
                root / str(k), stack, memory, versions[variant], variant, args.size, args.prepare_pair
            )
            for k, variant in enumerate((0, 0 if args.control else 1))
        ]
        results = {"normal": [], "reuse": [], "quick": [], "overlap": []}
        if getattr(args, "boundary", False):
            results.update({k: [] for k in WAIT_MS if k not in results})
        if getattr(args, "cadence", False):
            results.update({k: [] for k in POLL_MS})
        overlap_ack = getattr(args, "overlap_ack", False)
        for i, mode in enumerate(
            ["warmup"] + list(results) * args.pairs + ["unknown", "unmatched", "revoked"]
        ):
            order = (0, 1) if (i + i // len(results)) % 2 == 0 else (1, 0)
            rows = {k: await trial(sides[k], i, mode, recorder, args.wait_ms, overlap_ack=overlap_ack) for k in order}
            if mode not in ("revoked", "unmatched"):
                assert rows[0]["text"] == rows[1]["text"]
            if mode in results:
                results[mode].append((rows[0], rows[1]))
        if recorder:
            groups = [[pair[k]["spans"] for pairs in results.values() for pair in pairs] for k in (0, 1)]
            print(
                json.dumps(
                    dict(
                        mode="breakdown",
                        wait_ms=args.wait_ms,
                        waiting=[
                            spans.summary(
                                [pair[k]["spans"] for mode in ("normal", "reuse") for pair in results[mode]]
                            )
                            for k in (0, 1)
                        ],
                        sides=[spans.summary(g) for g in groups],
                        combined=spans.summary(groups[0] + groups[1]) if args.control else None,
                    )
                )
            )
        for mode, pairs in results.items():
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        wait_ms=POLL_MS.get(mode, WAIT_MS.get(mode, args.wait_ms)),
                        overlap_ack=overlap_ack,
                        by_condition=[
                            spans.summary([row[k]["spans"] for row in pairs]) for k in (0, 1)
                        ] if recorder else None,
                        comparison="baseline_baseline"
                        if args.control
                        else ("baseline_pair" if args.prepare_pair else "baseline_candidate"),
                        pairs=len(pairs),
                        seed=args.size,
                        medians_ms=[
                            {
                                f: round(statistics.median(pair[k][f] for pair in pairs), 2)
                                for f in ("ack_save", "total", "history", "tail", "wakeup", "from_due", "resume")
                            }
                            for k in (0, 1)
                        ],
                        faster=sum(b["total"] < a["total"] for a, b in pairs),
                        faster_from_due=sum(b["from_due"] < a["from_due"] for a, b in pairs),
                        paired_saving_ms=round(
                            statistics.median(a["total"] - b["total"] for a, b in pairs), 2
                        ),
                        saving_from_due_ms=round(
                            statistics.median(a["from_due"] - b["from_due"] for a, b in pairs), 2
                        ),
                        prepared_receipts=sum(b["hits"] > 0 for _, b in pairs),
                        submissions=sum(b["submissions"] for _, b in pairs),
                        worst_resume_ms=[round(max(pair[k]["resume"] for pair in pairs), 2) for k in (0, 1)],
                        detached=sum(b["detached"] for _, b in pairs),
                        hits=sum(b["hits"] for _, b in pairs),
                    )
                )
            )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This diagnostic requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packages", "agents", "core"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pairs", type=int, choices=range(1, 31), default=13)
    parser.add_argument("--size", type=int, choices=(120, 1200, 2400), default=1200)
    parser.add_argument("--profile", action="store_true", help="Collect GC, commit and executor timing.")
    parser.add_argument("--boundary", action="store_true", help="Also sample around preparation and poll times.")
    parser.add_argument("--cadence", action="store_true", help="Include the first three simulated lamp readbacks.")
    parser.add_argument(
        "--overlap-ack", action="store_true",
        help="Save the provisional turn under its session lock while waiting.",
    )
    parser.add_argument(
        "--wait-ms",
        type=int,
        choices=(350, 1200),
        default=350,
        help="Synthetic worker delay for normal and reuse runs.",
    )
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument(
        "--prepare-pair", action="store_true", help="Prepare two single-use message snapshots."
    )
    strategy.add_argument(
        "--control",
        action="store_true",
        help="Use the original handler for both sides to measure run-to-run variation.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            MOSSWORK_HOME=tmp,
            HF_HUB_OFFLINE="1",
            MOSSWORK_PRELOAD_OPENAI_RESOURCES="1",
            MOSSWORK_PRELOAD_FILE_MODEL_TYPES="1",
        )
        site.addsitedir(str(args.packages.resolve()))
        for k in range(2):
            (Path(tmp) / str(k)).mkdir()
        asyncio.run(run(args, Path(tmp)))
