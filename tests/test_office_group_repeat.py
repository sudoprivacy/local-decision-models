"""Synthetic room, real plugin and journal. No production approvals or hardware."""

import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("moss_harness"), "requires the MossWork runtime")
class RepeatPowerTests(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("group_repeat_test", src,
                                                     submodule_search_locations=[str(src.parent)])
        self.app = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: self.app}))
        spec.loader.exec_module(self.app)
        from group_repeat_test import lamp_review, room_batch

        self.batch = room_batch
        self.review = lamp_review
        self.enterContext(patch.object(lamp_review, "interactive", return_value=True))
        self.card = self.enterContext(patch.object(lamp_review, "ask_for_confirmation", return_value=False))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.binding = root / "binding.json"
        self.file = root / "office-lamp-repeats.json"
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(root), MOSSWORK_LAMP_BINDING=str(self.binding)))
        self.policy = dict(actor="employee", thread="room", room_advice=True, room_batch_control=True,
                           room_named_lamp_control=True, web_score_key_file="fixture", port=18770, host="127.0.0.1")
        self.binding.write_text(json.dumps(self.policy))
        self.names = ["壁灯1", "壁灯2", "吊灯"]
        self.rows = [dict(label=n, display_name=n, online=True, product_type=3, state={"power": False})
                     for n in self.names]
        self.handles = {n: str(i) * 64 for i, n in enumerate(self.names)}
        self.room = dict(devices=self.rows, observed_at=datetime.now(UTC).isoformat(), absolute_lamp_power=True,
                         group_lamp_power=True, lamp_bindings={n: dict(bound=True, target_handle=h)
                                                             for n, h in self.handles.items()})
        self.raw = "  劳驾把壁灯都点亮。  "
        self.plan = dict(text=self.raw, members=[dict(label=n, name=n) for n in self.names[:2]],
                         lamp_handles={n: self.handles[n] for n in self.names[:2]}, group="全部壁灯",
                         action="turn_on", room_history=True, decision_source="room", room_model_format="scenes/lamp_goals")
        self.advice = dict(target="group", action="turn_on", group="全部壁灯", members=self.names[:2],
                           mode="advice", model="home-decision-9b", executed=False, inference_ms=349,
                           observed_at=self.room["observed_at"])
        self.key = room_batch.repeat_key(self.policy, self.plan, self.room)
        self.file.write_text(json.dumps([self.key]))
        self.request = SimpleNamespace(model=Mock(model_name="home-decision-9b",
                                                  openai_api_base="http://127.0.0.1:18769/v1"))
        self.initial = Mock(return_value=(self.room, dict(action="delegate", inference_ms=117)))
        self.score = Mock(return_value=self.advice)
        self.packet = Mock(side_effect=self.dispatch)
        self.final = Mock(side_effect=self.readback)
        self.second = Mock(side_effect=AssertionError("unexpected second score"))
        self.enterContext(patch.multiple(self.app, first_room_read=self.initial, score_initial_room=self.score,
                                         score_room=self.second, read_status=self.final, dispatch_lamp_group=self.packet,
                                         current_room_history=Mock(return_value=({}, None)),
                                         room_capability_context=Mock(return_value={})))

    def dispatch(self, policy, code, raw, members, score):
        self.assertEqual(raw, self.raw)
        self.assertEqual(score, self.advice)
        self.assertEqual([m["name"] for m in members], self.names[:2])
        return [dict(message=m["message"], status="power_observed", gateway_ack=True, executed=True) for m in members]

    def readback(self, policy, **kwargs):
        copy = deepcopy(self.room)
        for row in copy["devices"][:2]:
            row["state"]["power"] = True
        copy["observed_at"] = datetime.now(UTC).isoformat()
        return copy

    def run_turn(self, message="fresh", raw=None):
        return self.app.route_room(self.request, self.policy, raw or self.raw, message, []).result[0]

    def test_one_live_score_one_packet_independent_read_and_no_replay(self):
        reply = self.run_turn()
        meta = reply.response_metadata
        self.assertIn("含模型推理 349 毫秒", reply.content)
        self.assertIn(str(meta["office_room_timing"]["total_ms"]), reply.content)
        self.assertEqual(meta["office_batch_readback"]["status"], "verified", reply.content)
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 2)
        self.assertTrue(meta["office_batch_timing"]["same_turn_group"])
        self.assertNotIn("room_score_ms", meta["office_batch_timing"])
        self.assertEqual(meta["office_batch_score"]["inference_ms"], 349)
        self.assertEqual(meta["office_batch_score"]["observed_at"], self.room["observed_at"])
        self.run_turn()
        self.initial.assert_called_once()
        self.score.assert_called_once()
        self.assertEqual(self.score.call_args.args[2], self.raw)
        self.card.assert_not_called()
        self.packet.assert_called_once()
        self.final.assert_called_once()
        self.second.assert_not_called()

    def test_different_words_approval_or_membership_do_not_override_review(self):
        self.run_turn(raw=self.raw + "再加吊灯")
        self.run_turn("cron:occurrence")
        self.file.write_text("[]")
        self.run_turn("unregistered")
        self.file.write_text(json.dumps([self.key]))
        self.room["lamp_bindings"]["吊灯"]["target_handle"] = "e" * 64
        self.run_turn("other-lamp-replaced")
        self.room["lamp_bindings"]["壁灯1"]["target_handle"] = "f" * 64
        self.run_turn("replaced")
        self.assertEqual(self.score.call_count, 5)
        self.assertEqual(self.card.call_count, 5)
        self.packet.assert_not_called()

    def test_pending_offer_is_never_upgraded(self):
        offer = {"batch": self.plan, "raw_digest": self.review.raw_digest(self.raw)}
        self.review.lookup(self.policy, "fresh", offer=offer)
        repeat = self.batch.approved_repeat(self.policy, "fresh", self.plan, self.room, self.advice)
        self.assertIsNotNone(repeat)
        self.assertIsNone(self.review.lookup(self.policy, "fresh", offer=offer, repeat=repeat))
        self.run_turn()
        self.card.assert_called_once()
        self.packet.assert_not_called()

    def test_operator_must_pin_existing_manual_verified_operation(self):
        from office_repeat_approval import derive_key

        words = hashlib.sha256(self.raw.encode()).hexdigest()
        offer = {"batch": self.plan, "raw_digest": words}
        self.review.lookup(self.policy, "manual", offer=offer)
        reviews = self.enterContext(closing(sqlite3.connect(self.review._database())))
        batches = self.enterContext(closing(self.batch.database()))
        code = self.batch.start_confirmed(batches, self.policy, "manual", self.plan)
        args = dict(action="turn_on", text_digest=words, names=self.names[:2])

        def derive(**changes):
            return derive_key(self.batch, self.policy, self.room, reviews, batches, "manual", **{**args, **changes})

        with self.assertRaises(ValueError):
            derive()
        final = dict(self.plan, final_readback=dict(status="verified", at_goal=2, verified_writes=2,
                                                    targets=2, retained_lamps_changed=0))
        with batches:
            batches.execute("UPDATE batches SET state='complete',plan=? WHERE code=?", (json.dumps(final), code))
        with self.assertRaises(ValueError):
            derive()
        with reviews:
            reviews.execute("UPDATE reviews SET status='claimed'")
        self.assertEqual(derive(), self.key)
        for diff in [dict(action="turn_off"), dict(text_digest="a" * 64), dict(names=self.names)]:
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                derive(**diff)
        with reviews:
            reviews.execute("UPDATE reviews SET offer=?", (json.dumps(dict(offer, repeat_approval=self.key)),))
        with self.assertRaises(ValueError):
            derive()

    def test_off_and_changed_state_in_final_read(self):
        self.raw = "帮忙熄灭这组壁灯"
        self.plan.update(action="turn_off", text=self.raw)
        self.advice.update(action="turn_off")
        for row in self.rows[:2]:
            row["state"]["power"] = True
        self.file.write_text(json.dumps([self.batch.repeat_key(self.policy, self.plan, self.room)]))
        # Even two claimed write receipts cannot turn an independent mismatch into verification.
        reply = self.run_turn()
        self.packet.assert_called_once()
        self.assertEqual(reply.response_metadata["office_batch_readback"]["status"], "mismatch")
        self.assertEqual(reply.response_metadata["office_batch_readback"]["at_goal"], 0)

    def test_changed_binding_or_shutdown_blocks_delivery(self):
        self.binding.write_text(json.dumps({**self.policy, "thread": "someone-else"}))
        self.run_turn("changed")
        self.card.assert_called_once()
        self.binding.write_text(json.dumps(self.policy))
        self.request.runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=True))
        self.assertIn("整批未发送", self.run_turn().content)
        self.packet.assert_not_called()
        self.second.assert_not_called()

    def test_recheck_withdrawal_between_claim_and_send(self):
        original = self.batch.start_confirmed

        def withdraw(*args):
            code = original(*args)
            self.file.write_text("[]")
            return code

        with patch.object(self.batch, "start_confirmed", side_effect=withdraw):
            self.assertIn("整批未发送", self.run_turn().content)
        self.packet.assert_not_called()
        self.card.assert_not_called()

    def test_uncertain_result_never_resends_or_claims_a_write(self):
        self.packet.side_effect = self.batch.LampGroupPending("unknown")
        meta = self.run_turn().response_metadata
        self.assertEqual(meta["office_batch_readback"]["status"], "pending_reconciliation")
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 0)
        self.run_turn()
        self.packet.assert_called_once()

    def test_ineligible_snapshot_and_changed_model_output(self):
        for diff in [dict(action="turn_off"), dict(executed=True), dict(group="全部灯具"),
                     dict(members=self.names), dict(observed_at="stale"), dict(model="other")]:
            with self.subTest(diff=diff):
                self.assertIsNone(self.batch.approved_repeat(self.policy, "item", self.plan, self.room,
                                                             {**self.advice, **diff}))
        self.rows[0]["state"]["power"] = True
        self.run_turn("one-difference")
        self.rows[0]["state"]["power"] = False
        self.room["observed_at"] = self.advice["observed_at"] = (datetime.now(UTC) - timedelta(seconds=3)).isoformat()
        self.run_turn("stale")
        self.file.write_bytes(b"[" * 4097)
        self.run_turn("invalid")
        self.assertEqual(self.card.call_count, 3)
        self.packet.assert_not_called()
