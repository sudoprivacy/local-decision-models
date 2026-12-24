"""Check that only read-only work overlaps an authenticated employee turn."""

import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel


class Resident(FakeMessagesListChatModel):
    model_name: str = "home-decision-9b"
    openai_api_base: str = "http://127.0.0.1:18769/v1"


class EarlyReadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("early_plugin", src, submodule_search_locations=[str(src.parent)])
        self.mod = p = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: p}))
        spec.loader.exec_module(p)
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.binding = Path(root) / "binding.json"
        # A speculative read may finish after the reply. Windows cannot
        # remove its SQLite file until the test's workers have all exited.
        pools = []
        executor = p.ThreadPoolExecutor

        def track_pool(*args, **kwargs):
            pool = executor(*args, **kwargs)
            pools.append(pool)
            return pool

        def join_readers():
            for pool in pools:
                pool.shutdown(wait=True)

        self.enterContext(patch.object(p, "ThreadPoolExecutor", track_pool))
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=root, MOSSWORK_LAMP_BINDING=str(self.binding)))
        self.addCleanup(join_readers)
        self.policy = dict(
            actor="test", thread="thread", room_advice=True, web_score_key_file="key", room_lamp_control=True,
            room_property_receipts=True, property_control=True, property_web_score_key_file="key",
            lamp_kelvin_choices=[3000], scene_booking=True,
            registered_scenes=[dict(id="scene", name="夜晚", description="dim lights", revision="0" * 64, steps=[])])
        self.binding.write_text(json.dumps(self.policy), encoding="utf8")
        from early_plugin import lamp_review, room_power_history

        self.history = room_power_history
        with room_power_history.open_turn() as db:
            room_power_history.begin(self.policy, "earlier", "hello", connection=db)
            room_power_history.finish(self.policy, "earlier", "read", connection=db)
            lamp_review.lookup(self.policy, "earlier", connection=db)
        self.model = Resident(responses=[])
        self.context = SimpleNamespace(model_factory=Mock(get_chat_model=Mock(return_value=self.model)))
        self.cfg = dict(thread_id="thread", user="test", model="provider/home-decision-9b")
        self.runtime = SimpleNamespace(control=object(), config={"configurable": self.cfg})
        self.state = dict(messages=[p.HumanMessage(id="message", content="有哪些设备")])
        self.req = SimpleNamespace(state=self.state, model=self.model, runtime=self.runtime)
        self.mw = p.LampTurn(self.context)

        def snapshot(*args, **kwargs):
            return dict(observed_at=datetime.now(timezone.utc).isoformat(),
                        devices=[{"label": "desk", "product_type": 3, "online": True, "state": {"power": False}}])

        def catalog(req, text, directory):
            return dict(revision=directory["revision"], action="delegate", inference_ms=1)

        self.read = self.enterContext(patch.object(p, "read_status", side_effect=snapshot))
        self.initial_vote = p.initial_scene_vote
        self.vote = self.enterContext(patch.object(p, "initial_scene_vote", side_effect=catalog))
        self.score = self.enterContext(patch.object(p, "score_room",
                                                   return_value=dict(action="list_devices", target="room",
                                                                     inference_ms=1)))
        self.send = self.enterContext(patch.object(p, "request_lamp", side_effect=AssertionError("unexpected write")))

    def test_prepare_separates_replay_review_and_overlapping_turns(self):
        from early_plugin import lamp_review

        can = self.mod._can_prepare
        policy, log = self.policy, self.history
        for other in (dict(policy, thread="other"), dict(policy, actor="other")):
            log.begin(other, "next", "change")
            lamp_review.lookup(other, "next", offer={"test": True})
        self.assertTrue(can(policy, "next"))
        self.assertFalse(can(policy, "earlier"))
        lamp_review.lookup(policy, "proposed", offer={"test": True})
        self.assertFalse(can(policy, "proposed"))
        log.begin(policy, "live", "on")
        self.assertFalse(can(policy, "next"))
        self.assertFalse(can(policy, "live", reading_during="live"))
        self.assertFalse(can(policy, "proposed", reading_during="live"))
        self.assertTrue(can(policy, "next", reading_during="live"))
        log.begin(policy, "another", "off")
        self.assertFalse(can(policy, "next", reading_during="live"))

    def test_index_upgrade_preserves_existing_pending_and_older_power(self):
        log, policy, can = self.history, self.policy, self.mod._can_prepare
        log.begin(policy, "first", "on")
        self.assertTrue(log.finish(policy, "first", ("power", "a", False, True)))
        log.begin(policy, "live", "on")
        with log.open_turn() as db:
            for name in ("room_power_pending", "room_power_changes"):
                db.execute(f"DROP INDEX IF EXISTS {name}")
            self.assertFalse(can(policy, "next"))
            log.record_read(policy, "next", "check")
            self.assertFalse(can(policy, "new"))
            self.assertTrue(can(policy, "new", reading_during="live"))
            self.assertTrue(log.finish(policy, "live", ("power", "b", False, True)))
            self.assertTrue(can(policy, "new"))
            result, latest = log.observed(policy, "new", {"first", "live"}, {"a": "A", "b": "B"}, connection=db)
            self.assertEqual((latest, list(result)), ("B", ["B", "A"]))

    def test_finish_detects_newer_change_even_when_no_pending_turn_remains(self):
        log, policy = self.history, self.policy
        log.begin(policy, "slow", "on")
        log.begin(policy, "fast", "off")
        self.assertFalse(log.finish(policy, "fast", ("power", "b", True, False)))
        self.assertFalse(log.finish(policy, "slow", ("power", "a", False, True)))
        self.assertEqual(log.observed(policy, "third", {"fast", "slow"}, {"a": "A", "b": "B"}), ({}, None))

    def test_recent_history_work_stays_bounded_on_a_long_thread(self):
        # Count SQLite operations instead of depending on elapsed time or a particular query plan.
        log, policy = self.history, self.policy
        actor, thread = policy["actor"], policy["thread"]
        ticks = []
        connect = self.mod.sqlite3.connect

        def measured(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_progress_handler(lambda: ticks.append(1), 1000)
            return db

        with log.open_turn() as db:
            with db:
                db.executemany(
                    "INSERT INTO room_power_history VALUES (?,?,?,'x','power','a',0,1)",
                    ((actor, thread, f"lamp-{i}") for i in range(2500)))
            log.begin(policy, "now", "off", connection=db)
        with patch.object(self.mod.sqlite3, "connect", measured):
            self.assertTrue(self.mod._can_prepare(policy, "next", reading_during="now"))
            self.assertTrue(log.finish(policy, "now", ("power", "a", True, False)))
            _, latest = log.observed(policy, "next", {"now"}, {"a": "A"})
            self.assertEqual(latest, "A")
        self.assertLess(len(ticks), 5)

    def test_collection_timing_is_opt_in_and_time_limited(self):
        import gc

        observer = self.mod._collection_timings
        marker = self.binding.with_name("office-lamp-collection-timing")
        with patch.object(self.mod.threading, "Timer") as timer:
            observer.arm()
            self.assertNotIn(observer, gc.callbacks)
            marker.touch()
            with patch.object(self.mod.time, "time", return_value=marker.stat().st_mtime + 601):
                observer.arm()
            timer.assert_not_called()
            try:
                observer.arm()
                observer.arm()
                self.assertEqual(gc.callbacks.count(observer), 1)
                timer.assert_called_once()
                self.assertGreater(timer.call_args.args[0], 0)
                self.assertLessEqual(timer.call_args.args[0], 600)
                self.assertTrue(timer.return_value.daemon)
                gc.collect(0)
                self.assertGreaterEqual(observer.report(self.mod.time.time_ns() // 1_000_000)["collection_count_3s"], 1)
                timer.call_args.args[1]()
                self.assertNotIn(observer, gc.callbacks)
                self.assertEqual(observer.report(5000), {})
            finally:
                observer.stop()

    def test_only_recent_collection_durations_are_reported(self):
        observer = self.mod._collection_timings
        observer.armed = True
        observer.spans.extend([(1000, 800000000, 2), (4600, 19000000, 1), (4830, 11000000, 0),
                               (5100, 1000000000, 2)])
        self.assertEqual(observer.report(5000), dict(collection_count_3s=2, collection_longest_ms=19,
                                                     collection_end_before_entry_ms=400, collection_generation=1))
        self.assertEqual(observer.report(8200), dict(collection_count_3s=0))

    def test_idle_maintenance_requires_opt_in_and_an_idle_scheduler(self):
        import gc
        import sqlite3

        idle = self.mod._idle_collection
        root = self.binding.parent / "native"
        state = root / "state"
        state.mkdir(parents=True)
        marker = root / ".mosswork" / "office-lamp-idle-trial"
        marker.parent.mkdir()
        db = self.enterContext(closing(sqlite3.connect(state / "office.db")))
        db.executescript("CREATE TABLE execution_runs(state); CREATE TABLE cron_jobs(enabled);")
        with patch.dict(os.environ, MOSSWORK_LAMP_BINDING=str(marker.parent / "office-lamp-binding.json")), \
                patch.object(self.mod.threading, "Timer") as timer, patch.object(gc, "collect") as collect, \
                patch.object(gc, "get_count", return_value=(43, 2, 10)), \
                patch.object(gc, "get_threshold", return_value=(700, 10, 10)), \
                patch.object(gc, "get_freeze_count", return_value=200):
            idle.arm()
            idle.schedule()
            timer.assert_not_called()
            marker.touch()
            # Windows file timestamps can lead the process clock just after creation.
            # Exercise both sides of the boundary deterministically.
            stamp = marker.stat().st_mtime
            with patch.object(self.mod.time, "time", return_value=stamp - 1):
                idle.arm()
                idle.schedule()
                timer.assert_not_called()
            with patch.object(self.mod.time, "time", return_value=stamp + 1):
                idle.arm()
            self.assertGreater(idle.deadline, self.mod.time.monotonic())

            def tick():
                idle.schedule()
                timer.call_args.args[1](*timer.call_args.args[2])

            db.execute("INSERT INTO execution_runs VALUES ('running')")
            db.commit()
            tick()
            db.execute("UPDATE execution_runs SET state='completed'")
            db.execute("INSERT INTO cron_jobs VALUES (1)")
            db.commit()
            tick()
            db.execute("UPDATE cron_jobs SET enabled=0")
            db.commit()
            with patch.object(gc, "get_count", return_value=(43, 2, 1)):
                tick()
            with patch.object(gc, "isenabled", return_value=False):
                tick()
            with patch.object(gc, "get_freeze_count", return_value=0):
                tick()
            idle.schedule()
            old = timer.call_args.args
            self.assertEqual(old[0], 0.35)
            idle.schedule()
            old[1](*old[2])
            active = timer.call_args.args
            idle.cancel_pending()
            active[1](*active[2])
            # The next turn may start while the scheduler query is running.
            with patch.object(idle, "idle", side_effect=lambda: idle.cancel_pending() or True):
                tick()
            collect.assert_not_called()
            collect.return_value = 18
            tick()
            tick()
            collect.assert_called_once_with(2)
            self.assertEqual(idle.report()["idle_collections"], 1)
            self.assertEqual(idle.report()["idle_reclaimed"], 18)
            idle.deadline = 0
            self.assertEqual(idle.report(), {})

    def test_persistent_idle_setting_survives_reload_but_can_be_removed_while_armed(self):
        import gc
        import sqlite3

        root = self.binding.parent / "native"
        folder = root / ".mosswork"
        state = root / "state"
        state.mkdir(parents=True)
        folder.mkdir()
        setting = folder / "office-lamp-idle-maintenance"
        db = self.enterContext(closing(sqlite3.connect(state / "office.db")))
        db.executescript("CREATE TABLE execution_runs(state); CREATE TABLE cron_jobs(enabled);")
        with patch.dict(os.environ, MOSSWORK_LAMP_BINDING=str(folder / "office-lamp-binding.json")), \
                patch.object(self.mod.threading, "Timer") as timer, patch.object(gc, "collect") as collect, \
                patch.object(gc, "get_count", return_value=(43, 2, 9)), \
                patch.object(gc, "get_threshold", return_value=(700, 10, 10)), \
                patch.object(gc, "get_freeze_count", return_value=200):
            def fire():
                args = timer.call_args.args
                args[1](*args[2])

            idle = self.mod._IdleCollection()
            for data in (b"", b"idle-v2\n", b"idle-v1\r\n"):
                setting.write_bytes(data)
                idle.arm()
                idle.schedule()
                timer.assert_not_called()
            setting.write_bytes(b"idle-v1\n")
            os.utime(setting, (1000, 1000))
            idle.arm()
            timer.assert_called_once()
            self.assertEqual(0.35, timer.call_args.args[0])
            idle.cancel_pending()
            fire()
            collect.assert_not_called()

            reloaded = self.mod._IdleCollection()
            reloaded.arm()
            fire()
            collect.assert_called_once_with(2)
            self.assertEqual(reloaded.report()["idle_collections"], 1)
            reloaded.schedule()
            fire()
            collect.assert_called_once()
            idle.arm()
            setting.unlink()
            fire()
            self.assertEqual(idle.report(), {})
            idle.schedule()
            self.assertIsNone(idle.pending)
            collect.assert_called_once()

    def test_idle_setting_never_runs_at_startup_when_scheduler_is_busy(self):
        import gc
        import sqlite3

        root = self.binding.parent / "native"
        marker = root / ".mosswork" / "office-lamp-idle-maintenance"
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b"idle-v1\n")
        idle = self.mod._idle_collection
        with patch.dict(os.environ, MOSSWORK_LAMP_BINDING=str(marker.with_name("office-lamp-binding.json"))), \
                patch.object(self.mod.threading, "Timer") as timer, patch.object(gc, "collect") as collect, \
                patch.object(gc, "get_count", return_value=(43, 2, 10)), \
                patch.object(gc, "get_freeze_count", return_value=200), \
                patch.object(gc, "get_threshold", return_value=(700, 10, 10)):
            idle.arm()
            timer.assert_not_called()
            state = root / "state"
            state.mkdir()
            db = self.enterContext(closing(sqlite3.connect(state / "office.db")))
            db.executescript("CREATE TABLE execution_runs(state); CREATE TABLE cron_jobs(enabled);"
                             "INSERT INTO execution_runs VALUES ('running');")
            idle.arm()
            timer.call_args.args[1](*timer.call_args.args[2])
            db.executescript("UPDATE execution_runs SET state='completed'; INSERT INTO cron_jobs VALUES (1);")
            idle.schedule()
            timer.call_args.args[1](*timer.call_args.args[2])
            collect.assert_not_called()
            self.assertIsNone(idle.pending)

    def test_failed_idle_check_preserves_automatic_collection(self):
        idle = self.mod._idle_collection
        idle.db = (self.binding.parent / "missing.db").as_uri() + "?mode=ro"
        self.assertFalse(idle.idle())
        self.assertFalse((self.binding.parent / "missing.db").exists())

    async def prepare(self):
        await self.mw.abefore_model(self.state, self.runtime)
        slot = self.mod._early_read.slot
        if slot:
            await asyncio.wrap_future(slot[2])
        return slot

    def enable_advice(self):
        encoded = json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode()
        marker = self.binding.with_name("office-lamp-advice.txt")
        marker.write_bytes(b"advice-v1 " + hashlib.sha256(encoded).hexdigest().encode())
        return marker

    async def offered(self):
        await self.prepare()
        for _ in range(300):
            if self.mod._early_read.advice is not None:
                return self.mod._early_read.advice[-1]
            await asyncio.sleep(.005)
        self.fail("no early model offer")

    async def test_advice_is_read_only_and_requires_a_real_claim_before_consumption(self):
        self.enable_advice()
        with patch.object(self.history, "begin", wraps=self.history.begin) as begin:
            outcome = await self.offered()
            await asyncio.wrap_future(outcome)
            begin.assert_not_called()
            self.score.assert_called_once()
            self.assertEqual(self.score.call_args.args[2], self.state["messages"][-1].content)
            reply = await self.mw.awrap_model_call(self.req, None)
            begin.assert_called_once()
        self.assertIn("desk", reply.result[0].content)
        self.assertIn("advice_overlap_ms", reply.result[0].response_metadata["office_room_timing"])
        self.score.assert_called_once()
        self.assertIsNone(self.mod._early_read.advice)
        self.send.assert_not_called()

    async def test_advice_rejects_changed_history_even_when_snapshot_matches(self):
        self.enable_advice()
        await asyncio.wrap_future(await self.offered())
        with patch.object(self.mod, "current_room_history", return_value=({}, "later")):
            reply = await self.mw.awrap_model_call(self.req, None)
        self.assertEqual(self.score.call_count, 2)
        self.assertEqual(self.score.call_args.kwargs["latest"], "later")
        self.assertNotIn("advice_overlap_ms", reply.result[0].response_metadata["office_room_timing"])
        self.send.assert_not_called()

    async def test_disabling_advice_drops_prepared_result_and_preserves_regular_score(self):
        marker = self.enable_advice()
        await asyncio.wrap_future(await self.offered())
        marker.write_bytes(marker.read_bytes() + b"x")
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertEqual(self.score.call_count, 2)
        self.assertNotIn("advice_overlap_ms", reply.result[0].response_metadata["office_room_timing"])
        self.send.assert_not_called()

    async def test_advice_failure_is_not_retried_or_reused(self):
        self.enable_advice()
        self.score.side_effect = ValueError("bad response")
        outcome = await self.offered()
        with self.assertRaises(ValueError):
            await asyncio.wrap_future(outcome)
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertNotIn("desk", reply.result[0].content)
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_no_advice_if_another_handler_claimed_the_turn(self):
        self.enable_advice()
        await asyncio.wrap_future(await self.offered())
        self.history.begin(self.policy, "message", self.state["messages"][-1].content)
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("已受理", reply.result[0].content)
        self.assertIsNone(self.mod._early_read.advice)
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_drain_while_scoring_invalidates_an_inflight_offer(self):
        self.enable_advice()
        control = SimpleNamespace(drain_requested=False)
        self.runtime.control = control
        go = threading.Event()
        original = self.score.return_value

        def score(*args, **kwargs):
            self.assertTrue(go.wait(timeout=4))
            return original

        def stop(*args, **kwargs):
            control.drain_requested = True
            go.set()

        self.score.side_effect = score
        await self.offered()
        with patch.object(self.mod, "_schedule_identity", side_effect=stop):
            reply = await self.mw.awrap_model_call(self.req, None)
        self.assertNotIn("desk", reply.result[0].content)
        self.score.assert_called_once()
        self.send.assert_not_called()

    def enable_identity(self):
        self.policy.update(host="127.0.0.1", port=18770, service_key="test")
        self.binding.write_text(json.dumps(self.policy), encoding="utf8")
        encoded = json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode()
        marker = self.binding.with_name("office-lamp-identity.txt")
        marker.write_bytes(b"udp-v1 " + hashlib.sha256(encoded).hexdigest().encode())
        return marker

    def test_gateway_hint_only_sends_bound_identifiers(self):
        marker = self.enable_identity()
        p = self.mod
        with patch.object(p.http.client, "HTTPConnection") as http:
            p._hint_gateway(self.policy, "message", self.runtime.control)
            http.assert_called_once_with("127.0.0.1", 18770, timeout=1)
            call = http.return_value.request
            call.assert_called_once()
            method, path, body, headers = call.call_args.args
            self.assertEqual((method, path), ("POST", "/prepare-lamp-identity"))
            self.assertEqual(json.loads(body), dict(actor="test", thread="thread", message="message"))
            self.assertEqual(headers["Authorization"], "Bearer test")
            http.return_value.close.assert_called_once()
            http.reset_mock()
            p._hint_gateway(self.policy, "message", SimpleNamespace(drain_requested=True))
            self.binding.write_text("{}", encoding="utf8")
            p._hint_gateway(self.policy, "message", self.runtime.control)
            marker.unlink()
            self.binding.write_text(json.dumps(self.policy), encoding="utf8")
            p._hint_gateway(self.policy, "message", self.runtime.control)
            http.assert_not_called()
        self.send.assert_not_called()

    def test_hint_requires_opt_in_and_ordinary_delegated_turn(self):
        p = self.mod
        marker = self.enable_identity()
        with patch.object(p.threading, "Timer") as timer:
            for vote in (None, {"action": "run_scene"}, {"action": "clarify_scene"}):
                self.assertIsNone(p._schedule_identity(self.req, self.policy, "msg", vote))
            delegated = {"action": "delegate"}
            for key in ("", "cron:future", None):
                self.assertIsNone(p._schedule_identity(self.req, self.policy, key, delegated))
            for delta in (dict(host="localhost"), dict(port=18774), dict(thread="wrong"), dict(service_key="")):
                self.assertIsNone(p._schedule_identity(self.req, {**self.policy, **delta}, "msg", delegated))
            marker.write_bytes(marker.read_bytes() + b"x")
            self.assertIsNone(p._schedule_identity(self.req, self.policy, "msg", delegated))
            timer.assert_not_called()

    def test_paired_vote_starts_identity_during_shorter_room_call(self):
        self.enable_identity()
        p = self.mod
        ordinary = {"action": "delegate"}
        paired = p._SceneVote(ordinary, "a" * 32)
        with patch.object(p.threading, "Timer") as timer, patch.object(p.time, "perf_counter", return_value=10):
            for vote, started, delay in (
                (ordinary, None, .350), (paired, None, .180),
                (ordinary, 9.900, .250), (paired, 9.900, .080), (paired, 9.800, 0),
            ):
                with self.subTest(paired=vote is paired, started=started):
                    timer.reset_mock()
                    handle = p._schedule_identity(self.req, self.policy, "msg", vote, score_started=started)
                    timer.assert_called_once()
                    wait, callback, args = timer.call_args.args
                    self.assertAlmostEqual(wait, delay)
                    self.assertIs(callback, p._hint_gateway)
                    self.assertEqual(args, (self.policy, "msg", self.runtime.control))
                    self.assertIs(handle, timer.return_value)
                    handle.start.assert_called_once_with()
        self.send.assert_not_called()

    async def test_hint_cancelled_after_return_and_after_model_failure(self):
        self.enable_identity()
        p = self.mod
        with patch.object(p, "_schedule_identity") as schedule:
            await self.mw.awrap_model_call(self.req, None)
            schedule.assert_called_once()
            schedule.return_value.cancel.assert_called_once()
            schedule.reset_mock()
            self.state["messages"][-1].id = "other"
            self.score.side_effect = ValueError("invalid decision")
            await self.mw.awrap_model_call(self.req, None)
            schedule.assert_called_once()
            schedule.return_value.cancel.assert_called_once()
        self.send.assert_not_called()

    async def test_real_score_can_overlap_one_unavailable_identity_request(self):
        self.enable_identity()
        p = self.mod
        arrived = threading.Event()

        def unavailable(*args, **kwargs):
            arrived.set()
            raise OSError("no probe server")

        def wait_for_hint(*args, **kwargs):
            self.assertTrue(arrived.wait(3))
            return dict(action="list_devices", target="room", inference_ms=1)

        self.score.side_effect = wait_for_hint
        with patch.object(p.http.client, "HTTPConnection", side_effect=unavailable) as http:
            reply = await self.mw.awrap_model_call(self.req, None)
            self.assertIn("office_room_timing", reply.result[0].response_metadata)
            http.assert_called_once()
        self.send.assert_not_called()
        self.score.assert_called_once()

    async def test_real_graph_consumes_exactly_one_read_and_vote(self):
        graph = create_agent(self.model, middleware=[self.mw])
        result = await graph.ainvoke(self.state, {"configurable": self.cfg})
        reply = result["messages"][-1]
        self.assertIn("desk", reply.content)
        self.assertIn("early_overlap_ms", reply.response_metadata["office_room_timing"])
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()
        self.assertIsNone(self.mod._early_read.slot)
        await graph.ainvoke(self.state, {"configurable": self.cfg})
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_scoped_to_one_run_and_one_consumption(self):
        await self.prepare()
        self.score.assert_not_called()
        self.send.assert_not_called()
        take = self.mod._early_read.take
        args = (self.policy, "message", "有哪些设备", {}, {})
        other = SimpleNamespace(runtime=SimpleNamespace(control=object()), model=self.model)
        self.assertIsNone(take(other, *args))
        self.assertIsNotNone(take(self.req, *args))
        self.assertIsNone(take(self.req, *args))
        self.vote.assert_called_once()

    async def test_agent_read_reaches_graph_once_before_claim_and_does_not_consume_it(self):
        self.runtime.stream_writer = Mock()
        await self.mw.abefore_agent(self.state, self.runtime)
        slot = self.mod._early_read.slot
        await asyncio.wrap_future(slot[2])
        self.mw.prepare_read_before_recall(self.state, self.runtime)
        self.runtime.stream_writer.assert_not_called()
        await self.mw.abefore_model(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        self.assertIs(self.mod._early_read.slot, slot)
        self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        self.score.assert_not_called()
        self.send.assert_not_called()
        self.assertTrue(self.mod._can_prepare(self.policy, "message"))
        reply = await self.mw.awrap_model_call(self.req, None)
        timings = reply.result[0].response_metadata["office_room_timing"]
        self.assertGreaterEqual(timings["graph_read_lead_ms"], 0)
        self.assertNotIn("entry_read_notice_ms", timings)
        self.assertNotIn("early_read_notice_ms", timings)
        self.runtime.stream_writer.assert_called_once()
        self.read.assert_called_once()
        self.score.assert_called_once()
        self.vote.assert_called_once()
        self.send.assert_not_called()
        self.assertIsNone(self.mod._early_read.slot)
        self.assertIsNone(self.mod._early_read.graph_notice)

    async def test_graph_stream_rejects_changed_or_unverifiable_inputs(self):
        self.runtime.stream_writer = Mock()
        self.runtime.control = SimpleNamespace(drain_requested=False)
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.wrap_future(self.mod._early_read.slot[2])
        report = self.mod._early_read.report_before_model
        for key, replacement in (("user", "other"), ("thread_id", "other"), ("model", "other"),
                                 ("mosswork_cron_occurrence", "job")):
            with patch.dict(self.cfg, {key: replacement}):
                report(self.context, self.state, self.runtime)
        for msg in (self.mod.HumanMessage(content="changed", id="message"),
                    self.mod.HumanMessage(content="有哪些设备", id="different"),
                    self.mod.HumanMessage(content="有哪些设备", id="message",
                                          additional_kwargs={"mosswork_cron_occurrence": "job"})):
            report(self.context, {"messages": [msg]}, self.runtime)
        for name, value in (("room_sample_current", False), ("registered_model", False), ("_load_binding", {})):
            with patch.object(self.mod, name, return_value=value):
                report(self.context, self.state, self.runtime)
        with patch.object(self.runtime, "control", object()):
            report(self.context, self.state, self.runtime)
        with patch.object(self.runtime.control, "drain_requested", True):
            report(self.context, self.state, self.runtime)
        with patch.object(self.context.model_factory, "get_chat_model", return_value=Resident(responses=[])):
            report(self.context, self.state, self.runtime)
        self.runtime.stream_writer.assert_not_called()
        self.score.assert_not_called()
        self.send.assert_not_called()
        self.assertIsNone(self.mod._early_read.graph_notice)
        self.mod._early_read.discard(self.runtime.control)

    async def test_failed_graph_writer_leaves_the_route_notice_available(self):
        self.runtime.stream_writer = Mock(side_effect=OSError("gone"))
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.wrap_future(self.mod._early_read.slot[2])
        await self.mw.abefore_model(self.state, self.runtime)
        self.runtime.stream_writer.assert_called_once()
        self.assertIsNone(self.mod._early_read.graph_notice)
        self.runtime.stream_writer = Mock()
        response = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("entry_read_notice_ms", response.result[0].response_metadata["office_room_timing"])
        self.runtime.stream_writer.assert_called_once()
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()

    async def test_delayed_read_does_not_hold_up_model_hook(self):
        started, release = threading.Event(), threading.Event()
        original = self.read.side_effect

        def delayed(*args, **kwargs):
            started.set()
            if not release.wait(2):
                raise RuntimeError("blocked before_model")
            return original(*args, **kwargs)

        self.runtime.stream_writer = Mock()
        self.read.side_effect = delayed
        await self.mw.abefore_agent(self.state, self.runtime)
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        try:
            await self.mw.abefore_model(self.state, self.runtime)
            self.runtime.stream_writer.assert_not_called()
        finally:
            release.set()
        await asyncio.wrap_future(self.mod._early_read.slot[2])
        await self.mw.awrap_model_call(self.req, None)
        self.runtime.stream_writer.assert_called_once()
        self.read.assert_called_once()
        self.send.assert_not_called()

    def enable_history_read(self):
        marker = self.binding.with_name("office-lamp-history-read.txt")
        encoded = json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode()
        marker.write_bytes(b"history-v1 " + hashlib.sha256(encoded).hexdigest().encode())
        return marker

    def start_history_read(self):
        last = self.state["messages"][-1]
        return self.mw.prepare_read_before_history(
            self.cfg["user"], self.cfg["thread_id"], last.id, last.content, self.cfg["model"])

    def start_live(self):
        marker = self.enable_history_read()
        marker.write_bytes(marker.read_bytes().replace(b"history-v1 ", b"live-v1 "))
        close = self.start_history_read()
        self.assertTrue(callable(close))
        self.addCleanup(close)
        return marker, close

    async def overlap_turn(self, *, action="delegate", interrupt=None):
        p = self.mod
        release, built, done = threading.Event(), threading.Event(), threading.Event()
        vote, options, offer = self.vote.side_effect, p._score_options, p._early_read._offer

        def held_vote(*args):
            self.assertTrue(release.wait(3))
            return {**vote(*args), "action": action}

        def build(*args):
            result = options(*args)
            built.set()
            return result

        def worker(*args):
            try:
                return offer(*args)
            finally:
                done.set()

        self.vote.side_effect = held_vote
        self.runtime.stream_writer = Mock()
        marker = self.enable_history_read()
        marker.write_bytes(marker.read_bytes().replace(b"history-v1 ", b"overlap-v1 "))
        with (patch.object(p, "_score_options", side_effect=build),
              patch.object(p._early_read, "_offer", side_effect=worker),
              patch.object(self.history, "begin", wraps=self.history.begin) as begin):
            self.addCleanup(self.start_history_read())
            try:
                await asyncio.wrap_future(p._early_read.pending.observed)
                self.assertFalse(built.is_set())
                self.mw.prepare_read_before_recall(self.state, self.runtime)
                self.assertTrue(await asyncio.to_thread(built.wait, 2))
                self.score.assert_not_called()
                self.runtime.stream_writer.assert_called_once()
                if interrupt:
                    interrupt(marker)
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(done.wait, 2))
            begin.assert_not_called()
            self.send.assert_not_called()
        return marker

    async def test_overlap_builds_context_during_vote_but_scores_only_after_delegation(self):
        await self.overlap_turn()
        self.score.assert_called_once()
        reply = await self.mw.awrap_model_call(self.req, None)
        metrics = reply.result[0].response_metadata["office_room_timing"]
        self.assertEqual(metrics["score_context_ms"], metrics["score_context_hidden_ms"])
        self.assertGreaterEqual(metrics["after_scene_ms"], 0)
        self.assert_stage_sum(metrics)
        parts = [metrics[k] for k in ("score_key_ms", "score_binding_stat_ms", "score_binding_read_ms",
                                      "score_binding_decode_ms", "score_model_check_ms")]
        self.assertTrue(all(type(v) is int and v >= 0 for v in parts))
        self.assertEqual(sum(parts), metrics["score_binding_ms"])
        self.assertIn("advice_overlap_ms", metrics)
        self.score.assert_called_once()
        self.vote.assert_called_once()
        self.send.assert_not_called()

    async def test_overlap_cannot_delegate_a_scene(self):
        await self.overlap_turn(action="run_scene")
        self.score.assert_not_called()

    async def test_overlap_stops_on_discard_before_vote(self):
        await self.overlap_turn(interrupt=lambda _: self.mod._early_read.discard(self.runtime.control))
        self.score.assert_not_called()

    async def test_overlap_rechecks_expiration_before_score(self):
        await self.overlap_turn(interrupt=lambda marker: os.utime(marker, (1, 1)))
        self.score.assert_not_called()

    async def test_overlap_rechecks_mode_at_consumption(self):
        marker = await self.overlap_turn()
        self.score.assert_called_once()
        marker.write_bytes(marker.read_bytes().replace(b"overlap-v1 ", b"live-v1 "))
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertNotIn("advice_overlap_ms", reply.result[0].response_metadata["office_room_timing"])
        self.assertEqual(self.score.call_count, 2)
        self.send.assert_not_called()

    async def prepare_notice(self):
        marker = self.enable_history_read()
        marker.write_bytes(marker.read_bytes().replace(b"history-v1 ", b"notice-v1 "))
        self.runtime.stream_writer = Mock()
        original = self.vote.side_effect

        def catalog(*args, paired=False):
            self.assertTrue(paired)
            return self.mod._SceneVote(original(*args), "a" * 32)

        self.vote.side_effect = catalog
        close = self.start_history_read()
        self.addCleanup(close)
        signal = Mock(return_value=True)
        self.assertTrue(close.bind_read_notice(signal))
        self.assertFalse(close.bind_read_notice(Mock()))
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        signal.assert_not_called()
        return marker, close, signal

    def register_dashboard(self, **changes):
        self.policy.update(status={"host": "127.0.0.1", "port": 18774})
        self.policy.update(changes)
        self.enable_identity()
        digest = hashlib.sha256(json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode())
        marker = self.binding.with_name("office-lamp-dashboard.txt")
        manifest = Path(self.mod.__file__).with_name("plugin.yaml").read_bytes()
        key = hashlib.sha256(manifest + b"\0" + digest.hexdigest().encode()).hexdigest().encode()
        marker.write_bytes(b"dashboard-v1 " + key)
        return marker

    def test_dashboard_requires_the_local_release_and_both_matching_bindings(self):
        mode = self.mod._history_read_mode
        marker = self.register_dashboard()
        encoded = marker.read_bytes()
        for bad in (b"", encoded + b"x", encoded.replace(b"v1", b"v2"), encoded[:-1]):
            marker.write_bytes(bad)
            self.assertFalse(mode(self.policy))
        marker.write_bytes(encoded)
        for change in (dict(actor="new"), dict(thread="new"), dict(registered_scenes=[])):
            self.assertFalse(mode({**self.policy, **change}))
        self.assertEqual(mode(self.policy), "overlap")
        self.binding.with_name("plugin.yaml").write_bytes(b"another release")
        with patch.object(self.mod, "__file__", str(self.binding.with_name("main.py"))):
            self.assertFalse(mode(self.policy))
        self.binding.with_name("office-lamp-identity.txt").unlink()
        self.assertFalse(mode(self.policy))
        for change in (dict(status={"host": "other", "port": 18774}),
                       dict(status={"host": "127.0.0.1", "port": 18775}),
                       dict(status=None), dict(model_endpoint_sha256="0" * 64)):
            self.register_dashboard(**change)
            self.assertFalse(mode(self.policy))
        self.read.assert_not_called()
        self.vote.assert_not_called()

    def test_trial_and_its_expiry_preempt_the_released_dashboard(self):
        self.register_dashboard()
        marker = self.enable_history_read()
        now = marker.stat().st_mtime_ns
        with patch.object(self.mod.time, "time_ns", return_value=now):
            self.assertEqual(self.mod._history_read_mode(self.policy), "history")
            self.assertFalse(self.mod._history_read_mode(self.policy, paired_only=True))
            self.assertFalse(self.mod._history_read_mode(self.policy, notice_only=True))
        with patch.object(self.mod.time, "time_ns", return_value=now + 600_000_000_000):
            self.assertFalse(self.mod._history_read_mode(self.policy))
            self.assertIsNone(self.start_history_read())
        marker.write_bytes(b"bad")
        self.assertFalse(self.mod._history_read_mode(self.policy))
        self.send.assert_not_called()

    async def test_registered_dashboard_uses_one_read_one_notice_and_one_scored_turn(self):
        marker = self.register_dashboard()
        os.utime(marker, (1, 1))
        for key in ("notice_only", "paired_only"):
            self.assertEqual(self.mod._history_read_mode(self.policy, **{key: True}), "overlap")
        original = self.vote.side_effect
        def catalog(*args, paired=False):
            self.assertTrue(paired)
            return self.mod._SceneVote(original(*args), "b" * 32)
        self.vote.side_effect = catalog
        self.runtime.stream_writer = Mock()
        close = self.start_history_read()
        self.addCleanup(close)
        signal = Mock(return_value=True)
        self.assertTrue(close.bind_read_notice(signal))
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        await asyncio.sleep(0)
        signal.assert_called_once_with()
        self.score.assert_not_called()
        await self.mw.abefore_agent(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        response = await self.mw.awrap_model_call(self.req, None)
        timing = response.result[0].response_metadata["office_room_timing"]
        self.assertEqual(timing["before_history"], 1)
        self.assertEqual(timing["dashboard_read_notice"], 1)
        ends = [timing[k] for k in ("notice_end_ms", "ledger_open_end_ms", "ledger_claim_end_ms",
                                    "review_lookup_end_ms", "model_check_end_ms", "before_room_read")]
        self.assertEqual(ends, sorted(ends))
        self.assertEqual(ends[-1], ends[-2])
        self.assertGreaterEqual(timing["prepared_wait_ms"], 0)
        self.assertNotIn("prepared_expired", timing)
        self.read.assert_called_once()
        self.score.assert_called_once()
        self.assertEqual(self.score.call_args.kwargs["office_turn"], "b" * 32)
        signal.assert_called_once_with()
        self.runtime.stream_writer.assert_not_called()
        self.send.assert_not_called()

    async def test_dashboard_registration_removed_before_notice(self):
        marker = self.register_dashboard()
        self.vote.side_effect = lambda *a, **kw: None
        close = self.start_history_read()
        self.addCleanup(close)
        signal = Mock(return_value=True)
        self.assertTrue(close.bind_read_notice(signal))
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        marker.unlink()
        await asyncio.sleep(0)
        signal.assert_not_called()
        self.score.assert_not_called()
        self.send.assert_not_called()

    async def early_hint(self, fetch=None, *, cancel=None):
        _, close, signal = await self.prepare_notice()
        ticket = self.mod._early_read.pending.ticket
        self.assertTrue(close.supports_history_hint)
        self.assertTrue(close.arm_read_notice(
            cancel or asyncio.Event(), offer_power=Mock(), recent_ids=fetch or (lambda: ("previous",))))
        await asyncio.sleep(0)
        signal.assert_called_once_with()
        return ticket, close

    async def hint_reply(self):
        await self.mw.abefore_agent(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        response = await self.mw.awrap_model_call(self.req, None)
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.send.assert_not_called()
        return response.result[0].response_metadata["office_room_timing"]

    async def graph_identity(self):
        marker = self.enable_identity()
        p = self.mod
        cancel = asyncio.Event()
        send = self.enterContext(patch.object(p, "_hint_gateway"))
        ticket, close = await self.early_hint(cancel=cancel)
        await asyncio.wrap_future(ticket.prefetch)
        # Even completed advice from the dashboard cannot start a check.
        self.assertIsNone(p._early_read.identity_timer)
        send.assert_not_called()
        with patch.object(p.threading, "Timer") as timer:
            await self.mw.abefore_agent(self.state, self.runtime)
            timer.assert_called_once()
            delay, callback, args = timer.call_args.args
            self.assertGreaterEqual(delay, 0)
            self.assertLessEqual(delay, .250)
            self.assertIs(p._early_read.identity_timer, timer.return_value)
            timer.return_value.start.assert_called_once()
        return send, lambda: callback(*args), cancel, close, marker, timer.return_value

    def ready_lamp(self):
        room = self.read.side_effect()
        room.update(absolute_lamp_power=True, lamp_bindings={"台灯": {"bound": True}})
        room["devices"][0]["display_name"] = "台灯"
        result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=7,
                      observed_at=room["observed_at"], target="desk", action="turn_on")
        self.read.side_effect = None
        self.read.return_value = room
        self.score.return_value = result
        return room, result

    def test_identity_advancement_needs_one_actual_power_change(self):
        ready = self.mod._single_power_ready
        room, vote = self.ready_lamp()
        self.assertTrue(ready(room, vote))
        for delta in (dict(target="group"), dict(target="room"), dict(action="read"), dict(action="turn_off"),
                      dict(action="hold"), dict(target="missing"), dict(executed=True), dict(observed_at="old"),
                      dict(room_brightness={}), dict(room_kelvin={}), dict(model="other"), dict(mode="other")):
            with self.subTest(fields=delta):
                self.assertFalse(ready(room, {**vote, **delta}))
        row, = room["devices"]
        for delta in (dict(lamp_bindings={}), dict(absolute_lamp_power=False), dict(devices=[row, row]),
                      dict(devices=[dict(row, product_type=6)]), dict(devices=[dict(row, online=False)]),
                      dict(devices=[dict(row, state={"power": 0})])):
            with self.subTest(fields=delta):
                self.assertFalse(ready({**room, **delta}, vote))
        row["state"]["power"] = True
        self.assertFalse(ready(room, vote))
        self.assertTrue(ready(room, dict(vote, action="turn_off")))

    async def test_completed_single_vote_arms_only_on_graph_admission(self):
        self.ready_lamp()
        self.enable_identity()
        p = self.mod
        ticket, close = await self.early_hint()
        with patch.object(p, "_hint_gateway") as send:
            await asyncio.wrap_future(ticket.prefetch)
            send.assert_not_called()
            with patch.object(p.threading, "Timer") as timer:
                await self.mw.abefore_agent(self.state, self.runtime)
                delay, callback, args = timer.call_args.args
                self.assertEqual(delay, 0)
                callback(*args)
                callback(*args)
            meta = {}
            p._early_read.take(self.req, self.policy, "message", self.state["messages"][-1].content, meta, {})
            self.assertEqual(meta["identity_after_score"], 1)
            self.assertGreaterEqual(meta["graph_identity_lead_ms"], 0)
            send.assert_called_once_with(self.policy, "message", self.runtime.control)
        close()
        self.send.assert_not_called()

    async def advance_inflight(self, case):
        room, result = self.ready_lamp()
        self.enable_identity()
        p = self.mod
        scoring, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def score(*args, **kwargs):
            scoring.set()
            if not release.wait(5):
                raise TimeoutError()
            return result

        self.score.side_effect = score
        cancel = asyncio.Event()
        with patch.object(p, "_hint_gateway") as send:
            ticket, close = await self.early_hint(cancel=cancel)
            self.assertTrue(await asyncio.to_thread(scoring.wait, 3))
            with patch.object(p.threading, "Timer") as timer:
                await self.mw.abefore_agent(self.state, self.runtime)
                _, fallback, args = timer.call_args.args
            send.assert_not_called()
            if case == "cancel":
                cancel.set()
            if case == "discard":
                p._early_read.discard(self.runtime.control)
            if case == "timer_first":
                fallback(*args)
            if case == "read":
                result.update(action="read")
            if case == "group":
                result.update(target="group")
            release.set()
            await asyncio.wait_for(asyncio.wrap_future(ticket.prefetch), 3)
            if case in ("cancel", "discard", "read", "group"):
                send.assert_not_called()
            else:
                send.assert_called_once_with(self.policy, "message", self.runtime.control)
                self.assertEqual(p._early_read.identity_from_score, case != "timer_first")
                fallback(*args)
                send.assert_called_once()
            close()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_advance_while_graph_is_preparing(self):
        await self.advance_inflight("advance")

    async def test_advance_loses_to_original_timer(self):
        await self.advance_inflight("timer_first")

    async def test_advance_never_uses_cancelled_graph(self):
        await self.advance_inflight("cancel")

    async def test_advance_loses_to_discard(self):
        await self.advance_inflight("discard")

    async def test_query_does_not_bring_identity_forward(self):
        await self.advance_inflight("read")

    async def test_group_does_not_bring_identity_forward(self):
        await self.advance_inflight("group")

    async def test_completed_group_skips_graph_and_late_identity_without_rescoring(self):
        self.score.return_value = dict(action="turn_off", target="group", inference_ms=1)
        send, invoke, _, _, _, timer = await self.graph_identity()
        invoke()
        with patch.object(self.mod, "_start_identity") as late:
            timings = await self.hint_reply()
        send.assert_not_called()
        late.assert_not_called()
        timer.cancel.assert_called_once()
        self.assertNotIn("graph_identity_lead_ms", timings)
        self.assertEqual(timings["early_history_score"], 1)
        self.score.assert_called_once()

    def test_completed_group_does_not_compete_with_resident_group_worker(self):
        self.enable_identity()
        p = self.mod
        vote = p._SceneVote({"action": "delegate"}, "a" * 32)
        with patch.object(p.threading, "Timer") as timer, patch.object(p, "_hint_gateway") as send:
            for target in ("group", "desk"):
                for ready in (False, True):
                    with self.subTest(target=target, ready=ready):
                        timer.reset_mock()
                        send.reset_mock()
                        answer = p.Future()
                        result = ({"target": target, "action": "turn_off"}, 1., {})
                        if ready:
                            answer.set_result(result)
                        handle = p._schedule_identity(self.req, self.policy, "msg", vote,
                                                      score_started=p.time.perf_counter() - .2, outcome=answer)
                        if ready and target == "group":
                            self.assertIsNone(handle)
                            timer.assert_not_called()
                            continue
                        if not ready:
                            answer.set_result(result)
                        delay, callback, args = timer.call_args.args
                        self.assertEqual(delay, 0)
                        callback(*args)
                        if target == "group":
                            send.assert_not_called()
                        else:
                            send.assert_called_once_with(self.policy, "msg", self.runtime.control)
        self.send.assert_not_called()

    async def test_graph_probe_replaces_only_the_hint_never_the_read_or_score(self):
        send, invoke, _, _, _, timer = await self.graph_identity()
        invoke()
        invoke()
        with patch.object(self.mod, "_schedule_identity") as regular:
            timings = await self.hint_reply()
            regular.assert_not_called()
        invoke()
        timer.cancel.assert_called_once()
        send.assert_called_once_with(self.policy, "message", self.runtime.control)
        self.assertGreaterEqual(timings["graph_identity_lead_ms"], 0)
        self.assertEqual(timings["early_history_score"], 1)
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_normal_turn_wins_before_graph_timer_and_cancels_it(self):
        send, invoke, _, _, _, timer = await self.graph_identity()
        with patch.object(self.mod, "_schedule_identity") as regular:
            timings = await self.hint_reply()
            regular.assert_called_once()
        invoke()
        timer.cancel.assert_called_once()
        send.assert_not_called()
        self.assertNotIn("graph_identity_lead_ms", timings)

    async def test_graph_probe_rechecks_opt_in_and_expiry(self):
        send, invoke, _, _, marker, _ = await self.graph_identity()
        with patch.object(self.mod, "room_sample_current", return_value=False):
            invoke()
        with patch.object(self.mod, "_can_prepare", return_value=False):
            invoke()
        with patch.object(self.mod, "_load_binding", return_value={}):
            invoke()
        marker.unlink()
        invoke()
        send.assert_not_called()

    async def test_graph_probe_requires_live_owner_at_dispatch(self):
        send, invoke, cancel, close, _, timer = await self.graph_identity()
        cancel.set()
        invoke()
        close()
        timer.cancel.assert_called_once()
        cancel.clear()
        invoke()
        send.assert_not_called()

    async def test_discard_wins_while_graph_probe_is_checking_registration(self):
        send, invoke, _, _, _, timer = await self.graph_identity()

        def lose_ownership(*args):
            self.mod._early_read.discard(self.runtime.control)
            return True

        with patch.object(self.mod, "_can_prepare", side_effect=lose_ownership):
            invoke()
        timer.cancel.assert_called_once()
        send.assert_not_called()

    async def test_only_paired_delegate_with_current_offer_can_prepare(self):
        send, invoke, _, _, _, _ = await self.graph_identity()
        p = self.mod
        slot = p._early_read.slot
        with patch.object(p._early_read, "advice", None):
            invoke()
        send.assert_not_called()
        prepared = list(slot[2].result())
        with patch.object(p.threading, "Timer") as timer:
            for vote in (None, {"action": "delegate"}, p._SceneVote({"action": "run_scene"}, "a" * 32)):
                prepared[3] = ({}, vote)
                with patch.object(slot[2], "result", return_value=prepared):
                    p._early_read._arm_identity(asyncio.Event(), slot[2])
            timer.assert_not_called()

    def assert_stage_sum(self, costs):
        pieces = [costs[k] for k in ("score_start_lag_ms", "score_ids_tail_ms", "score_history_tail_ms",
                                    "score_resume_ms", "score_binding_ms", "score_conflict_check_ms",
                                    "score_handoff_ms")]
        self.assertTrue(all(type(v) is int and v >= 0 for v in pieces))
        self.assertEqual(sum(pieces), costs["after_scene_ms"])

    def test_binding_parts_have_same_rounding_as_outer_join(self):
        times = (1.0014, 1.0017, 1.2357, 1.2363)
        subject = self.mod._binding_costs(1., 1.0003, times, 1.2366, 1., 1.015625)
        self.assertEqual(subject, {
            "score_key_ms": 1, "score_binding_stat_ms": 1, "score_binding_read_ms": 234,
            "score_binding_decode_ms": 0, "score_model_check_ms": 1, "score_binding_cpu_ms": 16,
        })
        outer = self.mod._score_join_costs(1., .98, .99, 1., 1.0003, 1.2366, 1.24, 1.25)
        subject.pop("score_binding_cpu_ms")
        self.assertEqual(sum(subject.values()), outer["score_binding_ms"])
        self.assert_stage_sum(outer)

    def test_missing_thread_clock_and_incomplete_marks_are_not_reported_as_zero(self):
        with patch.object(self.mod.time, "thread_time", side_effect=OSError, create=True):
            self.assertIsNone(self.mod._thread_cpu())
        for start, end in [(None, 1.), (1., None), (2., 1.)]:
            costs = self.mod._binding_costs(1., .999, [1., 1.001, 1.003, 1.006], 1.01, start, end)
            self.assertNotIn("score_binding_cpu_ms", costs)
            self.assertEqual(sum(costs.values()), 10)
        self.assertEqual(self.mod._binding_costs(1., 1., [1., 1.1], 1.2, 1., 1.), {})

    def test_binding_marks_read_once_and_still_require_current_contents(self):
        self.binding.write_text('{"thread":"first"}', encoding="utf8")
        marks = []
        self.assertEqual(self.mod._load_binding(marks=marks), {"thread": "first"})
        self.assertEqual(len(marks), 2)
        self.assertLessEqual(marks[0], marks[1])
        self.binding.write_text('{"thread":"second"}', encoding="utf8")
        self.assertEqual(self.mod._load_binding(), {"thread": "second"})
        self.binding.write_text("invalid", encoding="utf8")
        with self.assertRaises(json.JSONDecodeError):
            self.mod._load_binding(marks=[])
        self.binding.unlink()
        self.assertIsNone(self.mod._load_binding(marks=[]))

    def test_scene_gap_if_context_finishes_before_vote(self):
        costs = self.mod._score_join_costs(1., .900, .925, .980, 1.002, 1.004, 1.011, 1.013)
        self.assert_stage_sum(costs)
        self.assertEqual(costs["score_context_hidden_ms"], 80)
        self.assertEqual(costs["score_history_tail_ms"], 0)
        self.assertEqual(costs["score_resume_ms"], 2)
        self.assertEqual(costs["score_conflict_check_ms"], 7)

    def test_scene_gap_when_history_overlaps_vote(self):
        costs = self.mod._score_join_costs(1., .990, 1.005, 1.020, 1.020, 1.022, 1.022, 1.023)
        self.assert_stage_sum(costs)
        self.assertEqual(costs["score_context_hidden_ms"], 10)
        self.assertEqual(costs["score_ids_tail_ms"], 5)
        self.assertEqual(costs["score_history_tail_ms"], 15)
        self.assertEqual(costs["score_start_lag_ms"], 0)

    def test_late_start_and_shared_rounding_do_not_inflate_the_gap(self):
        costs = self.mod._score_join_costs(1., 1.015, 1.015, 1.0156, 1.0162, 1.0168, 1.0174, 1.018)
        self.assert_stage_sum(costs)
        self.assertEqual(costs["score_context_hidden_ms"], 0)
        self.assertEqual(costs["score_start_lag_ms"], 15)
        self.assertEqual(costs["after_scene_ms"], 18)

    async def scene_hint(self, purpose="read", *, executed=False):
        self.state["messages"][-1].content = "夜晚"

        def vote(req, text, directory):
            return dict(mode="advice", model="home-decision-9b", revision=directory["revision"],
                        action="run_scene", scene_id=directory["scenes"][0]["id"], inference_ms=17,
                        executed=False)

        self.vote.side_effect = vote
        raw = dict(mode="advice", model="home-decision-9b", purpose=purpose,
                   operation="other", inference_ms=9, executed=executed)
        query = self.enterContext(patch.object(self.mod, "score_advice",
                                               return_value=SimpleNamespace(text=json.dumps(raw))))
        ticket, _ = await self.early_hint()
        if executed:
            with self.assertRaises(ValueError):
                await asyncio.wrap_future(ticket.prefetch)
        else:
            await asyncio.wrap_future(ticket.prefetch)
        self.assertTrue(self.mod._can_prepare(self.policy, "message"))
        self.score.assert_not_called()
        self.send.assert_not_called()
        return query

    async def held_scene(self, *, purpose="read", executed=False, arm=True, cancel=False, change=False,
                         take_first=False, stop_after_score=False):
        """Hold the room result until the catalog has returned for this exact stream."""
        self.allow_scene_name()
        marker = self.register_dashboard()
        self.runtime.stream_writer = Mock()
        self.state["messages"][-1].content = "夜晚"
        snapshot = self.read.side_effect
        armed, release, asked = threading.Event(), threading.Event(), threading.Event()
        voting = threading.Event()
        self.addCleanup(armed.set)
        self.addCleanup(release.set)

        def observe(*args, **kw):
            self.assertTrue(release.wait(5))
            return snapshot(*args, **kw)

        def vote(req, text, directory, *, paired=False):
            self.assertTrue(paired)
            voting.set()
            self.assertTrue(armed.wait(5))
            return dict(mode="advice", model="home-decision-9b", revision=directory["revision"],
                        action="run_scene", scene_id="scene", inference_ms=17, executed=False)

        def score(req, frame, text):
            self.assertEqual((frame, text), ("residential.request.purpose.v1\n{}", "夜晚"))
            asked.set()
            return SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b",
                purpose=purpose, operation="other", inference_ms=9, executed=executed)))

        self.vote.side_effect = vote
        self.read.side_effect = observe
        query = self.enterContext(patch.object(self.mod, "score_advice", side_effect=score))
        close = self.start_history_read()
        self.addCleanup(close)
        pending = self.mod._early_read.pending
        signal = Mock(return_value=True)
        self.assertTrue(close.bind_read_notice(signal))
        cancelled = asyncio.Event()
        self.assertTrue(await asyncio.to_thread(voting.wait, 2))
        if arm:
            self.assertTrue(close.arm_read_notice(cancelled, offer_power=Mock(), recent_ids=lambda: ("earlier",)))
        if cancel:
            cancelled.set()
        if change:
            marker.unlink()
        armed.set()
        try:
            earlier = await asyncio.to_thread(asked.wait, 1 if arm and not cancel and not change else .1)
            self.assertFalse(pending.observed.done())
            signal.assert_not_called()
            self.send.assert_not_called()
            self.score.assert_not_called()
            if take_first:
                self.assertTrue(earlier)
                await self.mw.abefore_agent(self.state, self.runtime)
                await self.mw.abefore_model(self.state, self.runtime)
                wait = self.mod.wait

                def release_on_join(futures, **kwargs):
                    if self.mod._early_read.slot is None:
                        if stop_after_score:
                            cancelled.set()
                        release.set()
                    return wait(futures, **kwargs)

                with (patch.object(self.mod, "wait", side_effect=release_on_join),
                      patch.object(self.mod, "execute_scene") as execute):
                    response = await self.mw.awrap_model_call(self.req, None)
                execute.assert_not_called()
                self.send.assert_not_called()
                query.assert_called_once()
                return response.result[0].response_metadata["office_room_timing"]
        finally:
            release.set()
        await asyncio.wrap_future(pending.future)
        await asyncio.sleep(0)
        return earlier, pending.ticket, query

    async def test_catalog_purpose_runs_before_room_then_joins_exactly_once(self):
        early, ticket, query = await self.held_scene()
        self.assertTrue(early)
        await asyncio.wrap_future(ticket.prefetch)
        with patch.object(self.mod, "execute_scene") as execute:
            costs = await self.hint_reply()
        query.assert_called_once()
        execute.assert_not_called()
        self.assertIn("scene_purpose_overlap_ms", costs)
        self.assertTrue(costs["scene_purpose_prepared"])

    async def test_catalog_purpose_never_runs_for_cancelled_turn(self):
        early, _, query = await self.held_scene(cancel=True)
        self.assertFalse(early)
        query.assert_not_called()

    async def test_catalog_purpose_survives_graph_taking_unfinished_read(self):
        costs = await self.held_scene(take_first=True)
        self.assertEqual(costs["scene_purpose_prepared"], 1)
        self.assertLessEqual(costs["scene_purpose_lead_ms"], costs["scene_request_purpose"])

    async def test_catalog_purpose_cancel_after_score_never_reaches_name_review(self):
        with patch.object(self.mod, "local_scene_name_review") as review:
            costs = await self.held_scene(take_first=True, stop_after_score=True, purpose="hold")
        self.assertNotIn("scene_purpose_prepared", costs)
        review.assert_not_called()

    async def test_catalog_purpose_cannot_cross_a_different_vote(self):
        query = self.mod.Future()
        query.set_result((("hold", "other"), 1.0, 2.0))
        vote = {"scene_id": "scene"}
        pending = self.mod._TextPurpose(vote, asyncio.Event(), query)
        with self.assertRaises(ValueError):
            pending.consume(dict(vote))

    async def test_catalog_purpose_cancel_after_projection_discards_result(self):
        early, ticket, query = await self.held_scene()
        self.assertTrue(early)
        await asyncio.wrap_future(ticket.prefetch)
        ticket.power.cancel.set()
        with patch.object(self.mod, "execute_scene") as execute:
            costs = await self.hint_reply()
        self.assertNotIn("scene_purpose_prepared", costs)
        execute.assert_not_called()
        query.assert_called_once()

    async def test_catalog_purpose_does_not_preempt_a_pending_booking(self):
        with patch.object(self.mod, "local_scene_name_review", return_value=False):
            early, ticket, query = await self.held_scene(purpose="hold")
            self.assertTrue(early)
            await asyncio.wrap_future(ticket.prefetch)
        with (patch.object(self.mod.office_booking, "after_room_score",
                           return_value=self.mod.chat_reply("pending")) as booking,
              patch.object(self.mod, "execute_scene") as execute):
            costs = await self.hint_reply()
        booking.assert_called_once()
        execute.assert_not_called()
        self.assertNotIn("scene_purpose_prepared", costs)
        query.assert_called_once()

    async def test_catalog_purpose_requires_armed_dashboard(self):
        early, _, query = await self.held_scene(arm=False)
        self.assertFalse(early)
        query.assert_not_called()

    async def test_catalog_purpose_requires_live_registration(self):
        early, _, query = await self.held_scene(change=True)
        self.assertFalse(early)
        query.assert_not_called()

    async def test_catalog_purpose_bad_reply_stops_the_turn(self):
        early, ticket, query = await self.held_scene(executed=True)
        self.assertTrue(early)
        with self.assertRaises(ValueError):
            await asyncio.wrap_future(ticket.prefetch)
        with patch.object(self.mod, "execute_scene") as execute:
            await self.hint_reply()
        query.assert_called_once()
        execute.assert_not_called()

    async def test_scene_purpose_overlaps_without_claim_or_device_decision(self):
        query = await self.scene_hint()
        query.assert_called_once()
        self.assertEqual(query.call_args.args[1:], ("residential.request.purpose.v1\n{}", "夜晚"))
        with patch.object(self.mod, "execute_scene") as execute:
            costs = await self.hint_reply()
        execute.assert_not_called()
        query.assert_called_once()
        self.assertLessEqual(0, costs["scene_purpose_overlap_ms"])
        self.assertLessEqual(costs["scene_purpose_overlap_ms"], costs["scene_request_purpose"])

    async def test_scene_purpose_still_respects_hold(self):
        query = await self.scene_hint("hold")
        with (patch.object(self.mod.office_booking, "confirm_scene_now", return_value=False) as confirm,
              patch.object(self.mod, "execute_scene") as execute):
            await self.hint_reply()
        confirm.assert_called_once()
        execute.assert_not_called()
        query.assert_called_once()

    def allow_scene_name(self, **extra):
        from early_plugin.office_scene_plan import direct_approval_key

        grant = direct_approval_key(self.policy, "scene", "0" * 64, "dim lights")
        self.policy.update(room_batch_control=True, direct_scene_approvals={"scene": grant},
                           scene_booking={"mentor_model": "review"}, **extra)
        self.binding.write_text(json.dumps(self.policy), encoding="utf8")

    async def test_title_scores_cross_dashboard_once_without_new_authority(self):
        self.allow_scene_name()
        self.register_dashboard()
        self.enterContext(patch.dict(os.environ, MOSSWORK_OFFICE_TITLE_CHECKS="v1"))
        self.runtime.stream_writer = Mock()
        self.state["messages"][-1].content = "夜晚"
        self.vote.side_effect = self.initial_vote
        seen = []

        def answer(req, frame, text):
            self.assertEqual(text, "夜晚")
            schema, raw = frame.split("\n", 1)
            self.assertEqual(schema, "residential.scene.catalog.v1")
            packet = json.loads(raw)
            self.assertEqual(packet["office_title_checks"], "v1")
            seen.append(packet["office_turn"])
            common = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=7)
            selected = dict(common, revision=packet["revision"], scene_id="scene")
            checks = dict(office_turn=seen[0], purpose=dict(common, purpose="hold", operation="hold"),
                          name_review=dict(selected, purpose="unresolved"))
            return SimpleNamespace(text=json.dumps(dict(selected, action="run_scene", title_checks=checks)))

        self.enterContext(patch.object(self.mod, "score_advice", side_effect=answer))
        execute = self.enterContext(patch.object(self.mod, "execute_scene"))
        close = self.start_history_read()
        self.addCleanup(close)
        pending = self.mod._early_read.pending
        self.assertTrue(close.bind_read_notice(Mock(return_value=True)))
        self.assertTrue(close.arm_read_notice(asyncio.Event(), offer_power=Mock(), recent_ids=lambda: ("earlier",)))
        await asyncio.wrap_future(pending.future)
        if pending.ticket.prefetch is not None:
            await asyncio.wrap_future(pending.ticket.prefetch)
        await self.hint_reply()
        self.assertEqual(len(seen), 1)
        execute.assert_not_called()
        self.score.assert_not_called()

    async def test_early_name_vote_runs_once_and_does_not_grant_permission(self):
        self.allow_scene_name()
        with (patch.object(self.mod, "local_scene_name_review", return_value=False) as review,
              patch.object(self.mod, "execute_scene") as execute):
            query = await self.scene_hint("hold")
            review.assert_called_once()
            self.assertEqual(review.call_args.args[2], "夜晚")
            costs = await self.hint_reply()
            review.assert_called_once()
            query.assert_called_once()
            execute.assert_not_called()
        self.assertEqual(costs["scene_name_prepared_ms"], costs["scene_name_overlap_ms"])
        self.assertNotIn("scene_name_model", costs)

    async def test_early_name_model_error_cannot_be_retried_as_approval(self):
        self.allow_scene_name()
        with (patch.object(self.mod, "local_scene_name_review", side_effect=ValueError("invalid vote")) as review,
              patch.object(self.mod, "execute_scene") as execute):
            await self.scene_hint("hold")
            await self.hint_reply()
            review.assert_called_once()
            execute.assert_not_called()
            self.assertEqual(self.context.model_factory.get_chat_model.call_args_list,
                             [call(self.cfg["model"]), call(self.cfg["model"])])

    async def test_early_name_not_needed_for_read(self):
        self.allow_scene_name()
        with patch.object(self.mod, "local_scene_name_review") as review:
            await self.scene_hint("read")
            await self.hint_reply()
            review.assert_not_called()

    async def test_do_not_prepare_name_if_disabled(self):
        self.allow_scene_name(local_scene_name_review=False)
        with patch.object(self.mod, "local_scene_name_review") as review:
            await self.scene_hint("hold")
            review.assert_not_called()

    async def test_prepared_name_never_bypasses_booking(self):
        self.allow_scene_name()
        with (patch.object(self.mod, "local_scene_name_review", return_value=True) as review,
              patch.object(self.mod.office_booking, "after_room_score",
                           return_value=self.mod.chat_reply("pending")) as resolve,
              patch.object(self.mod, "execute_scene") as execute):
            await self.scene_hint("hold")
            costs = await self.hint_reply()
            self.assertNotIn("scene_name_prepared_ms", costs)
            review.assert_called_once()
            resolve.assert_called_once()
            execute.assert_not_called()

    async def test_prepared_name_does_not_bypass_final_scene_plan(self):
        from early_plugin import room_scene

        self.allow_scene_name()
        with (patch.object(self.mod, "local_scene_name_review", return_value=True) as review,
              patch.object(room_scene, "offer_and_frame", side_effect=ValueError("plan changed")) as plan,
              patch.object(self.mod, "execute_scene") as execute):
            await self.scene_hint("hold")
            plan.assert_not_called()
            await self.hint_reply()
            plan.assert_called_once()
            review.assert_called_once()
            execute.assert_not_called()

    def test_prepared_name_keeps_original_scope_until_consumed(self):
        self.allow_scene_name()
        self.enable_history_read()
        plugin = self.mod
        catalog = plugin.office_booking.catalog(self.policy)
        entry, = catalog["scenes"]
        pending = plugin._ScenePurpose()
        options = dict(require_groups=True, catalog=catalog)
        with (patch.object(plugin, "local_scene_name_review", return_value=True) as review,
              patch.object(plugin, "_history_read_mode", return_value="overlap"),
              patch.object(plugin, "room_sample_current", return_value=True)):
            pending.publish(("hold", "other"), self.req, self.policy, "夜晚",
                            {"scene_id": entry["id"]}, options, lambda: True)
            for key, value in (("actor", "other"), ("thread", "other"), ("direct_scene_approvals", {})):
                altered = {**self.policy, key: value}
                self.binding.write_text(json.dumps(altered), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "context changed"):
                    pending.review({}, self.req, altered, "夜晚", entry, {}, None)
            self.binding.write_text(json.dumps(self.policy), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "context changed"):
                pending.review({}, self.req, self.policy, "夜晚", entry, {}, SimpleNamespace(drain_requested=True))
            with patch.object(plugin, "room_sample_current", return_value=False):
                with self.assertRaisesRegex(ValueError, "context changed"):
                    pending.review({}, self.req, self.policy, "夜晚", entry, {}, None)
            review.assert_called_once()

    def test_purpose_remains_available_during_name_review(self):
        self.allow_scene_name()
        plugin = self.mod
        catalog = plugin.office_booking.catalog(self.policy)
        entry, = catalog["scenes"]
        pending = plugin._ScenePurpose()
        entered, release = threading.Event(), threading.Event()

        def name_vote(*args):
            entered.set()
            self.assertTrue(release.wait(5))
            return True

        with (patch.object(plugin, "local_scene_name_review", side_effect=name_vote) as review,
              patch.object(plugin, "_history_read_mode", return_value="overlap"),
              patch.object(plugin, "room_sample_current", return_value=True)):
            thread = threading.Thread(target=pending.publish, args=(
                ("hold", "other"), self.req, self.policy, "夜晚", {"scene_id": entry["id"]},
                dict(require_groups=True, catalog=catalog), lambda: True))
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(pending.result(timeout=0)[0], ("hold", "other"))
                self.assertFalse(pending.name_vote[1].done())
                self.send.assert_not_called()
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertIs(pending.review({}, self.req, self.policy, "夜晚", entry, {}, None), True)
            review.assert_called_once()

    def test_do_not_start_name_after_turn_handoff_or_for_other_text(self):
        self.allow_scene_name()
        plugin = self.mod
        options = dict(require_groups=True, catalog=plugin.office_booking.catalog(self.policy))
        with patch.object(plugin, "local_scene_name_review") as review:
            for text, owned in (("夜晚", False), ("明天运行夜晚", True)):
                pending = plugin._ScenePurpose()
                pending.publish(("hold", "other"), self.req, self.policy, text, {"scene_id": "scene"},
                                options, lambda: owned)
                self.assertIsNone(pending.name_vote)
                self.assertEqual(pending.result(timeout=0)[0], ("hold", "other"))
            review.assert_not_called()

    async def test_scene_purpose_still_passes_through_booking_resolution(self):
        query = await self.scene_hint()
        booking = self.mod.office_booking
        with (patch.object(booking, "after_room_score", return_value=self.mod.chat_reply("pending")) as resolve,
              patch.object(self.mod, "execute_scene") as execute):
            result = await self.hint_reply()
        self.assertNotIn("scene_purpose_overlap_ms", result)
        resolve.assert_called_once()
        execute.assert_not_called()
        query.assert_called_once()

    async def test_scene_purpose_invalid_receipt_not_retried(self):
        query = await self.scene_hint(executed=True)
        with patch.object(self.mod, "execute_scene") as execute:
            await self.hint_reply()
        query.assert_called_once()
        execute.assert_not_called()

    async def test_scene_purpose_must_match_canonical_history(self):
        query = await self.scene_hint()
        with patch.object(self.mod, "current_room_history", return_value=({}, "other")):
            costs = await self.hint_reply()
        self.assertNotIn("scene_purpose_overlap_ms", costs)
        self.assertEqual(query.call_count, 2)

    async def test_scene_purpose_blocked_when_drained(self):
        self.runtime.control = SimpleNamespace(drain_requested=False)
        query = await self.scene_hint()
        await self.mw.abefore_agent(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        self.runtime.control.drain_requested = True
        with patch.object(self.mod, "execute_scene") as execute:
            await self.mw.awrap_model_call(self.req, None)
        execute.assert_not_called()
        self.send.assert_not_called()
        query.assert_called_once()

    async def test_ready_projection_prepares_only_advice_before_graph(self):
        ticket, _ = await self.early_hint()
        await asyncio.wrap_future(ticket.prefetch)
        self.score.assert_called_once()
        self.send.assert_not_called()
        self.assertIsNone(self.mod._early_read.slot)
        self.assertTrue(self.mod._can_prepare(self.policy, "message"))
        costs = await self.hint_reply()
        self.assert_stage_sum(costs)
        self.assertEqual(costs["score_before_graph"], 1)
        self.assertEqual(costs["early_history_score"], 1)
        self.score.assert_called_once()

    async def test_pre_graph_hint_cannot_replace_canonical_history(self):
        ticket, _ = await self.early_hint()
        await asyncio.wrap_future(ticket.prefetch)
        with patch.object(self.mod, "current_room_history", return_value=({}, "other")):
            costs = await self.hint_reply()
        self.assertEqual(self.score.call_count, 2)
        self.assertEqual(self.score.call_args.kwargs["latest"], "other")
        self.assertNotIn("early_history_score", costs)

    async def test_missing_projection_falls_back_to_real_graph(self):
        ticket, _ = await self.early_hint(lambda: ())
        await asyncio.wrap_future(ticket.prefetch)
        self.score.assert_not_called()
        costs = await self.hint_reply()
        self.assertNotIn("early_history_score", costs)
        self.score.assert_called_once()

    async def test_hint_requires_authenticated_power_stream(self):
        _, close, _ = await self.prepare_notice()
        fetch = Mock()
        self.assertTrue(close.arm_read_notice(asyncio.Event(), recent_ids=fetch))
        await asyncio.sleep(0)
        fetch.assert_not_called()
        self.score.assert_not_called()

    async def hold_hint(self, cancel):
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def load():
            started.set()
            if not release.wait(4):
                raise TimeoutError()
            return ("previous",)

        ticket, close = await self.early_hint(load, cancel=cancel)
        self.assertTrue(await asyncio.to_thread(started.wait, 3))
        return ticket, close, release

    async def test_cancel_during_projection_cannot_start_score(self):
        cancel = asyncio.Event()
        ticket, _, release = await self.hold_hint(cancel)
        cancel.set()
        release.set()
        await asyncio.wrap_future(ticket.prefetch)
        self.score.assert_not_called()

    async def test_unbound_projection_cannot_start_score(self):
        ticket, close, release = await self.hold_hint(asyncio.Event())
        close()
        release.set()
        await asyncio.wrap_future(ticket.prefetch)
        self.score.assert_not_called()

    async def test_projection_race_with_graph_does_not_duplicate_score(self):
        ticket, _, release = await self.hold_hint(asyncio.Event())
        await self.mw.abefore_agent(self.state, self.runtime)
        release.set()
        await asyncio.wrap_future(ticket.prefetch)
        costs = await self.hint_reply()
        self.assert_stage_sum(costs)
        self.assertEqual(costs["score_before_graph"], 0)
        self.score.assert_called_once()

    async def test_slow_projection_loses_to_real_graph(self):
        ticket, _, release = await self.hold_hint(asyncio.Event())
        costs = await self.hint_reply()
        release.set()
        await asyncio.wrap_future(ticket.prefetch)
        self.assertNotIn("early_history_score", costs)
        self.score.assert_called_once()

    async def test_stream_reports_before_history_once_and_graph_inherits(self):
        _, close, signal = await self.prepare_notice()
        cancel = asyncio.Event()
        self.assertTrue(close.arm_read_notice(cancel))
        self.assertFalse(close.arm_read_notice(cancel))
        await asyncio.sleep(0)
        signal.assert_called_once_with()
        self.score.assert_not_called()
        await self.mw.abefore_agent(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        reply = await self.mw.awrap_model_call(self.req, None)
        costs = reply.result[0].response_metadata["office_room_timing"]
        self.assertEqual(costs["dashboard_read_notice"], 1)
        self.assertIn("graph_read_lead_ms", costs)
        signal.assert_called_once_with()
        self.runtime.stream_writer.assert_not_called()
        self.send.assert_not_called()
        self.read.assert_called_once()
        self.score.assert_called_once()
        self.assertFalse(close.arm_read_notice(cancel))

    async def test_history_notice_requires_the_live_registration_and_observation(self):
        marker, close, signal = await self.prepare_notice()
        cancel = asyncio.Event()
        cancel.set()
        self.assertFalse(close.arm_read_notice(cancel))
        self.assertFalse(close.arm_read_notice(None))
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        marker.unlink()
        await asyncio.sleep(0)
        signal.assert_not_called()

    async def test_history_notice_is_revoked_on_close(self):
        _, close, signal = await self.prepare_notice()
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        close()
        await asyncio.sleep(0)
        signal.assert_not_called()

    async def test_history_notice_is_revoked_on_cancel(self):
        _, close, signal = await self.prepare_notice()
        cancel = asyncio.Event()
        self.assertTrue(close.arm_read_notice(cancel))
        cancel.set()
        await asyncio.sleep(0)
        signal.assert_not_called()

    async def test_history_notice_rechecks_ledger(self):
        _, close, signal = await self.prepare_notice()
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        with patch.object(self.mod, "_can_prepare", return_value=False):
            await asyncio.sleep(0)
        signal.assert_not_called()

    async def test_history_notice_cannot_publish_stale_read(self):
        _, close, signal = await self.prepare_notice()
        self.assertTrue(close.arm_read_notice(asyncio.Event()))
        with patch.object(self.mod, "room_sample_current", return_value=False):
            await asyncio.sleep(0)
        signal.assert_not_called()

    async def test_dashboard_notice_only_after_matching_graph_joins(self):
        _, close, signal = await self.prepare_notice()
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.sleep(0)
        await self.mw.abefore_model(self.state, self.runtime)
        signal.assert_called_once_with()
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertEqual(reply.result[0].response_metadata["office_room_timing"]["dashboard_read_notice"], 1)
        self.runtime.stream_writer.assert_not_called()
        self.send.assert_not_called()
        self.read.assert_called_once()
        self.score.assert_called_once()
        close()
        self.assertFalse(close.bind_read_notice(Mock()))

    async def test_notice_declined_uses_original_writer_once(self):
        _, _, signal = await self.prepare_notice()
        signal.return_value = False
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.sleep(0)
        await self.mw.abefore_model(self.state, self.runtime)
        signal.assert_called_once_with()
        self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        self.send.assert_not_called()

    async def test_notice_does_not_follow_a_replaced_registration(self):
        marker, _, signal = await self.prepare_notice()
        marker.write_bytes(marker.read_bytes().replace(b"notice-v1 ", b"paired-v1 "))
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.sleep(0)
        signal.assert_not_called()
        self.runtime.stream_writer.assert_called_once()

    async def test_dashboard_notice_late_cancel_never_publishes(self):
        _, close, signal = await self.prepare_notice()
        await self.mw.abefore_agent(self.state, self.runtime)
        close()
        await asyncio.sleep(0)
        signal.assert_not_called()
        self.runtime.stream_writer.assert_not_called()

    async def test_ready_observation_uses_the_active_graph_before_model_entry(self):
        self.runtime.stream_writer = Mock()
        self.start_live()
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        self.runtime.stream_writer.assert_not_called()
        await self.mw.abefore_agent(self.state, self.runtime)
        await asyncio.sleep(0)
        self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        self.score.assert_not_called()
        self.mw.prepare_read_before_recall(self.state, self.runtime)
        await self.mw.abefore_model(self.state, self.runtime)
        reply = await self.mw.awrap_model_call(self.req, None)
        timings = reply.result[0].response_metadata["office_room_timing"]
        self.assertGreaterEqual(timings["live_read_lag_ms"], 0)
        self.assertGreaterEqual(timings["graph_read_lead_ms"], 0)
        self.runtime.stream_writer.assert_called_once()
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_worker_read_announces_on_the_owning_loop_during_recall(self):
        owner = threading.get_ident()
        seen = asyncio.Event()
        release = threading.Event()
        original = self.read.side_effect

        def slow(*args, **kwargs):
            assert release.wait(3)
            return original(*args, **kwargs)

        def writer(data):
            self.assertEqual(owner, threading.get_ident())
            self.assertEqual(data, {"kind": "device_progress", "stage": "state_read"})
            seen.set()

        self.read.side_effect = slow
        self.runtime.stream_writer = Mock(side_effect=writer)
        self.start_live()
        try:
            self.mw.prepare_read_before_recall(self.state, self.runtime)
            self.runtime.stream_writer.assert_not_called()
        finally:
            release.set()
        await asyncio.wait_for(seen.wait(), 2)
        self.score.assert_not_called()
        await self.mw.abefore_model(self.state, self.runtime)
        await self.mw.awrap_model_call(self.req, None)
        self.runtime.stream_writer.assert_called_once()
        self.read.assert_called_once()
        self.send.assert_not_called()

    async def test_live_read_after_model_hook_only_reaches_the_latest_writer(self):
        release = threading.Event()
        original = self.read.side_effect
        sent = asyncio.Event()
        self.runtime.stream_writer = Mock()
        updated = SimpleNamespace(config=self.runtime.config, control=self.runtime.control,
                                  stream_writer=Mock(side_effect=lambda event: sent.set()))

        def slow(*args, **kwargs):
            assert release.wait(3)
            return original(*args, **kwargs)

        self.read.side_effect = slow
        self.start_live()
        try:
            await self.mw.abefore_agent(self.state, self.runtime)
            await self.mw.abefore_model(self.state, updated)
            self.assertFalse(sent.is_set())
        finally:
            release.set()
        await asyncio.wait_for(sent.wait(), 2)
        result = await self.mw.awrap_model_call(self.req, None)
        metrics = result.result[0].response_metadata["office_room_timing"]
        self.assertEqual(metrics["live_after_hook"], 1)
        self.assertGreaterEqual(metrics["live_read_lag_ms"], 0)
        updated.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        self.runtime.stream_writer.assert_not_called()
        self.assertIsNone(self.mod._early_read.live_slot)
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_delayed_notice_cannot_use_previously_valid_state_after_recall(self):
        original = self.read.side_effect
        self.runtime.stream_writer = Mock()
        for case in ("text", "writer", "release", "takeover"):
            with self.subTest(case=case):
                release = threading.Event()

                def slow(*args, gate=release, **kwargs):
                    assert gate.wait(3)
                    return original(*args, **kwargs)

                self.read.side_effect = slow
                _, close = self.start_live()
                future = self.mod._early_read.pending.future
                try:
                    await self.mw.abefore_agent(self.state, self.runtime)
                    state = self.state
                    runtime = self.runtime
                    if case == "text":
                        state = dict(messages=[self.mod.HumanMessage(id="message", content="changed")])
                    if case == "writer":
                        runtime = SimpleNamespace(control=self.runtime.control, config=self.runtime.config)
                    await self.mw.abefore_model(state, runtime)
                    if case == "release":
                        close()
                    if case == "takeover":
                        self.mod._early_read.notify_ready(self.req, self.policy, "message", "有哪些设备", {}, 0)
                finally:
                    release.set()
                await asyncio.wrap_future(future)
                await asyncio.sleep(0)
                self.runtime.stream_writer.assert_not_called()
                close()
        self.score.assert_not_called()
        self.send.assert_not_called()

    async def test_live_notice_expires_on_release_change_or_cancellation(self):
        for case in ("release", "discard", "actor", "thread", "text", "model", "marker", "drain", "binding"):
            with self.subTest(case=case):
                self.runtime.control = SimpleNamespace(drain_requested=False)
                self.runtime.stream_writer = Mock()
                marker, close = self.start_live()
                await asyncio.wrap_future(self.mod._early_read.pending.future)
                state = dict(messages=list(self.state["messages"]))
                await self.mw.abefore_agent(state, self.runtime)
                try:
                    with patch.dict(self.cfg):
                        if case == "release":
                            close()
                        elif case == "discard":
                            self.mod._early_read.discard(self.runtime.control)
                        elif case == "actor":
                            self.cfg["user"] = "another"
                        elif case == "thread":
                            self.cfg["thread_id"] = "another"
                        elif case == "text":
                            state["messages"] = [self.mod.HumanMessage(id="message", content="different")]
                        elif case == "model":
                            self.cfg["model"] = "provider/other"
                        elif case == "marker":
                            marker.unlink()
                        elif case == "binding":
                            self.binding.write_text(json.dumps({**self.policy, "extra": 1}), encoding="utf8")
                        else:
                            self.runtime.control.drain_requested = True
                        await asyncio.sleep(0)
                        self.runtime.stream_writer.assert_not_called()
                finally:
                    self.binding.write_text(json.dumps(self.policy), encoding="utf8")
                    close()
        self.send.assert_not_called()

    async def test_live_writer_failure_or_queued_callback_keeps_the_normal_route(self):
        self.runtime.stream_writer = Mock(side_effect=[RuntimeError("writer closed"), None])
        self.start_live()
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        self.mw.prepare_read_before_recall(self.state, self.runtime)
        await asyncio.sleep(0)
        self.runtime.stream_writer.assert_called_once()
        await self.mw.abefore_model(self.state, self.runtime)
        result = await self.mw.awrap_model_call(self.req, None)
        self.assertNotIn("live_read_lag_ms", result.result[0].response_metadata["office_room_timing"])
        self.assertEqual(self.runtime.stream_writer.call_count, 2)
        self.send.assert_not_called()

    async def test_real_graph_reports_read_while_other_middleware_still_has_the_turn(self):
        observed = asyncio.Event()

        class WaitForObservation(self.mod.AgentMiddleware):
            async def abefore_model(self, state, runtime):
                await asyncio.wait_for(observed.wait(), 3)

        graph = create_agent(self.model, middleware=[WaitForObservation(), self.mw])
        self.start_live()
        await asyncio.wrap_future(self.mod._early_read.pending.future)
        notices = []
        async for part in graph.astream(self.state, {"configurable": self.cfg}, stream_mode="custom"):
            if part.get("kind") == "device_progress":
                notices.append(part["stage"])
                self.score.assert_not_called()
                observed.set()
        self.assertEqual(notices, ["state_read"])
        self.score.assert_called_once()
        self.vote.assert_called_once()
        self.read.assert_called_once()
        self.send.assert_not_called()

    async def test_history_read_waits_for_the_real_graph_before_advice(self):
        self.enable_history_read()
        close = self.start_history_read()
        self.addCleanup(close)
        early = self.mod._early_read
        first = early.pending.future
        await asyncio.wrap_future(first)
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_not_called()
        self.send.assert_not_called()
        self.assertIsNone(early.slot)
        self.assertIsNone(self.start_history_read())
        self.mw.prepare_read_before_recall(self.state, self.runtime)
        await self.mw.abefore_agent(self.state, self.runtime)
        self.assertIsNone(early.pending)
        self.assertIs(early.slot[2], first)
        result = await self.mw.awrap_model_call(self.req, None)
        self.assertIsNone(early.slot)
        self.assertEqual(result.result[0].response_metadata["office_room_timing"]["before_history"], 1)
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_history_read_disabled_expired_or_mismatched(self):
        self.assertIsNone(self.start_history_read())
        marker = self.enable_history_read()
        base = marker.stat().st_mtime_ns
        for offset in (-1, 600_000_000_000):
            with patch.object(self.mod.time, "time_ns", return_value=base + offset):
                self.assertIsNone(self.start_history_read())
        for offset in (0, 599_999_999_999):
            with patch.object(self.mod.time, "time_ns", return_value=base + offset):
                self.assertEqual(self.mod._history_read_mode(self.policy), "history")
        for diff in (dict(user="other"), dict(thread_id="other")):
            with patch.dict(self.cfg, **diff):
                self.assertIsNone(self.start_history_read())
        self.binding.write_text(json.dumps({**self.policy, "extra": "updated"}), encoding="utf8")
        self.assertIsNone(self.start_history_read())
        marker.write_bytes(b"history-v1 " + b"0" * 64)
        self.assertIsNone(self.start_history_read())
        self.read.assert_not_called()
        self.vote.assert_not_called()

    async def test_history_preparation_is_bound_to_one_exact_turn(self):
        self.enable_history_read()
        close = self.start_history_read()
        self.addCleanup(close)
        early = self.mod._early_read
        pending = early.pending
        await asyncio.wrap_future(pending.future)
        for change in (dict(user="other"), dict(thread_id="other"), dict(model="other"),
                       dict(mosswork_cron_occurrence="x")):
            with patch.dict(self.cfg, **change):
                await self.mw.abefore_agent(self.state, self.runtime)
                self.assertIsNone(early.slot)
        for diff in (dict(id="replayed"), dict(content="another"),
                     dict(additional_kwargs={"mosswork_cron_occurrence": "foo"})):
            modified = self.state["messages"][0].model_copy(update=diff)
            await self.mw.abefore_agent(dict(messages=[modified]), self.runtime)
            self.assertIsNone(early.slot)
        await self.mod.LampTurn(Mock()).abefore_agent(self.state, self.runtime)
        self.assertIsNone(early.slot)
        close()
        self.assertIsNone(early.pending)
        self.assertIsNone(early.slot)
        newer = self.start_history_read()
        self.addCleanup(newer)
        await asyncio.wrap_future(early.pending.future)
        await self.mw.abefore_agent(self.state, self.runtime)
        close()
        self.assertIsNotNone(early.slot)
        newer()
        self.assertIsNone(early.slot)
        self.score.assert_not_called()
        self.send.assert_not_called()

    async def test_history_replay_skips_both_network_calls(self):
        self.enable_history_read()
        self.state["messages"][0].id = "earlier"
        close = self.start_history_read()
        self.addCleanup(close)
        self.assertIsNone(await asyncio.wrap_future(self.mod._early_read.pending.future))
        self.read.assert_not_called()
        self.vote.assert_not_called()
        self.score.assert_not_called()
        self.send.assert_not_called()

    async def test_recall_and_original_hook_share_a_single_preparation(self):
        self.mw.prepare_read_before_recall(self.state, self.runtime)
        slot = self.mod._early_read.slot
        self.assertIsNotNone(slot)
        await asyncio.wrap_future(slot[2])
        self.vote.assert_called_once()
        self.read.assert_called_once()
        self.score.assert_not_called()
        self.send.assert_not_called()
        await self.mw.abefore_model(self.state, self.runtime)
        self.assertIs(self.mod._early_read.slot, slot)
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("desk", reply.result[0].content)
        self.assertIsNone(self.mod._early_read.slot)
        self.vote.assert_called_once()
        self.read.assert_called_once()
        self.score.assert_called_once()
        self.send.assert_not_called()

    async def test_recall_hook_ignores_cron_and_declined_runs(self):
        with patch.dict(self.cfg, mosswork_cron_occurrence="a" * 64):
            self.mw.prepare_read_before_recall(self.state, self.runtime)
            self.assertIsNone(self.mod._early_read.slot)
        with patch.dict(self.cfg, user="another"):
            self.mw.prepare_read_before_recall(self.state, self.runtime)
            await asyncio.wrap_future(self.mod._early_read.slot[2])
            self.mod._early_read.discard(self.runtime.control)
        self.read.assert_not_called()
        self.vote.assert_not_called()
        self.send.assert_not_called()

    async def test_replay_pending_and_wrong_actor_never_read(self):
        for field in ("user", "thread_id", "model"):
            with patch.dict(self.cfg, {field: "other"}):
                await self.prepare()
                self.mod._early_read.discard(self.runtime.control)
        self.history.begin(self.policy, "other", "still pending")
        await self.prepare()
        self.read.assert_not_called()
        self.vote.assert_not_called()

    async def test_completed_read_reaches_verified_consumer_before_receipt_registration(self):
        await self.prepare()
        self.runtime.stream_writer = Mock()
        begin = self.history.begin

        def claim(*args, **kwargs):
            self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
            self.score.assert_not_called()
            self.send.assert_not_called()
            return begin(*args, **kwargs)

        with patch.object(self.history, "begin", side_effect=claim) as register:
            reply = await self.mw.awrap_model_call(self.req, None)
        register.assert_called_once()
        self.runtime.stream_writer.assert_called_once()
        metrics = reply.result[0].response_metadata["office_room_timing"]
        self.assertLessEqual(metrics["entry_read_notice_ms"], metrics["before_room_read"])
        self.assertNotIn("early_read_notice_ms", metrics)
        self.read.assert_called_once()
        self.vote.assert_called_once()
        self.score.assert_called_once()

    async def test_notice_does_not_authorize_a_duplicate_submission(self):
        await self.prepare()
        self.history.begin(self.policy, "message", "有哪些设备")
        self.runtime.stream_writer = Mock()
        reply = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("已受理", reply.result[0].content)
        self.score.assert_not_called()
        self.send.assert_not_called()

    async def test_notification_cannot_cross_the_run_or_claim_the_slot(self):
        self.runtime.control = SimpleNamespace(drain_requested=False)
        slot = await self.prepare()
        self.runtime.stream_writer = Mock()
        notify = self.mod._early_read.notify_ready
        costs = {}
        for k in ("binding", "text", "message", "model", "endpoint", "control", "drain", "stale", "malformed"):
            self.runtime.control.drain_requested = k == "drain"
            with patch.object(self.mod, "room_sample_current", return_value=k != "stale",
                              side_effect=ValueError if k == "malformed" else None), \
                    patch.object(self.req, "model", Resident(responses=[]) if k == "model" else self.model), \
                    patch.object(self.runtime, "control", object() if k == "control" else self.runtime.control), \
                    patch.object(self.mod, "registered_model", return_value=k != "endpoint"):
                notify(self.req, {} if k == "binding" else self.policy, "other" if k == "message" else "message",
                       "other" if k == "text" else "有哪些设备", costs, 0)
        self.assertIs(self.mod._early_read.slot, slot)
        self.assertEqual(costs, {})
        self.runtime.stream_writer.assert_not_called()

    async def test_slow_read_is_announced_only_when_it_arrives(self):
        started, release = threading.Event(), threading.Event()
        read, begin = self.read.side_effect, self.history.begin

        def paused(*args, **kwargs):
            started.set()
            if not release.wait(4):
                raise RuntimeError("registration waited for the read")
            return read(*args, **kwargs)

        def claim(*args, **kwargs):
            self.runtime.stream_writer.assert_not_called()
            release.set()
            return begin(*args, **kwargs)

        self.read.side_effect = paused
        self.runtime.stream_writer = Mock()
        await self.mw.abefore_model(self.state, self.runtime)
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        with patch.object(self.history, "begin", side_effect=claim):
            reply = await self.mw.awrap_model_call(self.req, None)
        self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        metrics = reply.result[0].response_metadata["office_room_timing"]
        self.assertNotIn("entry_read_notice_ms", metrics)
        self.assertIn("early_read_notice_ms", metrics)

    async def test_real_stream_gets_read_while_catalog_vote_is_still_pending(self):
        started, released = threading.Event(), threading.Event()
        original = self.vote.side_effect

        def delayed_vote(*args):
            started.set()
            self.assertTrue(released.wait(2), "the observation was withheld until the vote finished")
            return original(*args)

        self.runtime.stream_writer = Mock(side_effect=lambda event: released.set())
        self.vote.side_effect = delayed_vote
        await self.mw.abefore_model(self.state, self.runtime)
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        self.runtime.stream_writer.assert_not_called()
        response = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("desk", response.result[0].content)
        self.runtime.stream_writer.assert_called_once_with({"kind": "device_progress", "stage": "state_read"})
        self.vote.assert_called_once()
        self.read.assert_called_once()
        self.send.assert_not_called()

    async def test_declined_preparation_finishes_without_a_notice(self):
        with patch.dict(self.cfg, {"user": "other"}):
            await self.prepare()
        self.runtime.stream_writer = Mock()
        result = await asyncio.wait_for(asyncio.to_thread(
            self.mod._early_read.take, self.req, self.policy, "message", "有哪些设备", {}, {}), timeout=2)
        self.assertIsNone(result)
        self.runtime.stream_writer.assert_not_called()
        self.read.assert_not_called()

    async def test_dashboard_late_join_marks_expiry_without_accepting_stale_preparation(self):
        await self.prepare()
        reader = self.mod._early_read
        original = reader.slot[2].result()
        delayed = (*original[:-2], original[-2] - 2, original[-1] - 2)
        with patch.object(reader.slot[2], "result", return_value=delayed):
            timings = {"dashboard_read_notice": 1, "graph_read_lead_ms": 0}
            self.assertIsNone(reader.take(self.req, self.policy, "message", "有哪些设备", timings, {}))
        self.assertEqual(timings["prepared_expired"], 1)
        self.assertGreaterEqual(timings["prepared_wait_ms"], 2000)
        self.assertNotIn("early_overlap_ms", timings)
        self.send.assert_not_called()

    async def test_reject_replaced_inputs_or_stale_state(self):
        self.runtime.stream_writer = Mock()
        take = self.mod._early_read.take
        for k in ("text", "message", "policy", "model", "stale"):
            await self.prepare()
            with patch.object(self.mod, "room_sample_current", return_value=k != "stale"):
                model = Resident(responses=[]) if k == "model" else self.model
                self.req.model = model
                self.assertIsNone(take(self.req, {} if k == "policy" else self.policy,
                                       "other" if k == "message" else "message",
                                       "other" if k == "text" else "有哪些设备", {}, {}))

        self.runtime.stream_writer.assert_not_called()

    async def test_schedule_draining_and_unbound_runtimes_skip_speculation(self):
        with patch.dict(self.cfg, mosswork_cron_occurrence="a" * 64):
            self.assertIsNone(await self.prepare())
        for control in (None, SimpleNamespace(drain_requested=True)):
            self.runtime.control = control
            self.assertIsNone(await self.prepare())
        self.vote.assert_not_called()
        self.read.assert_not_called()

    async def test_saved_review_skips_both_calls(self):
        from early_plugin import lamp_review
        lamp_review.lookup(self.policy, "message", offer={"test": True})
        await self.prepare()
        self.read.assert_not_called()
        self.vote.assert_not_called()

    async def test_missing_history_does_not_create_the_store_during_preparation(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, LOCALAPPDATA=folder):
            await self.prepare()
            self.assertEqual(list(Path(folder).iterdir()), [])
            self.read.assert_not_called()
            self.vote.assert_not_called()

    async def test_duplicate_start_and_late_cleanup_do_not_steal_a_new_run(self):
        old = self.runtime.control
        slot = await self.prepare()
        await self.mw.abefore_model(self.state, self.runtime)
        self.assertIs(self.mod._early_read.slot, slot)
        self.mod._early_read.discard(old)
        self.runtime.control = object()
        self.state["messages"][-1].id = "another"
        new = await self.prepare()
        self.mod._early_read.discard(old)
        self.assertIs(self.mod._early_read.slot, new)
        self.assertEqual(self.vote.call_count, 2)
        self.assertEqual(self.read.call_count, 2)

    async def test_model_failure_never_retries_or_reaches_the_device_planner(self):
        self.vote.side_effect = ValueError("invalid receipt")
        await self.mw.abefore_model(self.state, self.runtime)
        response = await self.mw.awrap_model_call(self.req, None)
        self.assertIn("未取得", response.result[0].content)
        self.vote.assert_called_once()
        self.read.assert_called_once()
        self.score.assert_not_called()
        self.send.assert_not_called()
