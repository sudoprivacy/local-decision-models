"""Check exactly what the two prompt shapes preserve before a paired 9B run."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_scene_step_prompts import expected_action, run_probe, synthetic_scenes
from compare_scene_step_variants import (
    compact_scene_step_options,
    short_labels_options,
    state_only_options,
    wording_options,
)
from home_registered_scene import scene_step_options, validate_scene_steps


class ScenePromptComparison(unittest.TestCase):
    def test_wording_variants_preserve_every_state_value(self):
        raw = "会议结束了，把展灯关掉。"
        for meta, members in synthetic_scenes():
            frame = {"scene": meta, "steps": members}
            reference = scene_step_options(raw, frame)
            for variant in ("options", "question", "scope"):
                changed = wording_options(scene_step_options, raw, frame, variant)
                for (state, question, options), (old_state, old_question, old_options) in zip(
                    changed, reference, strict=True
                ):
                    self.assertEqual(state, old_state)
                    self.assertEqual(list(options), list(old_options))
                    if variant == "question":
                        self.assertEqual(options, old_options)
                    if variant == "options":
                        self.assertEqual(question, old_question)

    def test_field_only_variants_keep_the_original_questions_and_choices(self):
        raw = "照登记的场景执行，但窗帘保持不动。"
        for meta, members in synthetic_scenes():
            frame = {"scene": meta, "steps": members}
            reference = scene_step_options(raw, frame)
            for build in (short_labels_options, state_only_options):
                rows = build(scene_step_options, raw, frame)
                for (state, q, options), (old_state, old_q, old_options) in zip(rows, reference, strict=True):
                    self.assertEqual(q, old_q)
                    self.assertEqual(list(options.items()), list(old_options.items()))
                    self.assertIn(raw, state.values())
                    self.assertIn(old_state["本步骤设备"], state.values())
                    self.assertEqual(old_state["通道"], state.get("路", state.get("通道")))

    def test_member_information_and_choice_order_survive(self):
        raw = "  别把「开灯」当成现在的请求。  "
        for meta, steps in synthetic_scenes():
            frame = dict(scene=meta, revision="a" * 64, observed_at="synthetic", steps=steps)
            validate_scene_steps(frame)
            original = scene_step_options(raw, frame)
            compact = compact_scene_step_options(raw, frame)
            for member, old, new in zip(steps, original, compact, strict=True):
                with self.subTest(scene=meta["id"], label=member["label"], channel=member["channel"]):
                    state, question, options = new
                    self.assertEqual(tuple(old[2]), tuple(options))
                    self.assertIn(expected_action(member), options)
                    self.assertEqual(state["原话"], raw)
                    self.assertEqual((state["场景"], state["说明"]), (meta["name"], meta["description"]))
                    self.assertEqual(state["设备"], member["label"])
                    self.assertEqual(state.get("路"), member["channel"])
                    self.assertIs(type(state["目标"]), type(member["goal"]))
                    self.assertEqual((state["当前"], state["目标"]), (member["before"], member["goal"]))

    def test_pairing_and_separate_upstream_routing(self):
        samples = []
        active = []
        calls = []

        def submit(text, schema, frame):
            calls.append((active[-1], text, schema, frame))
            if schema.endswith("catalog.v1"):
                return dict(answer=dict(action="delegate", scene_id=None))
            answer = {"steps": [dict(action=expected_action(s)) for s in frame["steps"]], "inference_ms": 10}
            return dict(answer=answer, ms=11)

        run_probe(submit, active.append, samples.append)
        pairs = {}
        for row in samples:
            if row["kind"] == "steps":
                pairs.setdefault((row["scene"], row["case"], row["n"]), []).append(row["arm"])
        self.assertEqual(sum(r["kind"] == "routing" for r in samples), 18)
        self.assertEqual(len(pairs), 36)
        self.assertTrue(all(sorted(arms) == ["compact", "original"] for arms in pairs.values()))
        self.assertGreater(len({arms[0] for arms in pairs.values()}), 1)
        steps = [c for c in calls if c[2].endswith("steps.v1")][2:]
        for a, b in zip(steps[::2], steps[1::2], strict=True):
            self.assertNotEqual(a[0], b[0])
            self.assertEqual(a[1:], b[1:])

    def test_holdout_preserves_partial_and_quoted_requests(self):
        from compare_scene_step_holdout import run_holdout

        samples = []
        active = []

        def submit(text, schema, frame):
            if schema.endswith("catalog.v1"):
                return dict(answer=dict(action="delegate", scene_id=None))
            validate_scene_steps(frame)
            answer = dict(steps=[dict(action=expected_action(x)) for x in frame["steps"]])
            return dict(answer=answer, ms=10)

        run_holdout(submit, active.append, samples.append)
        self.assertEqual(80, len(samples))
        for first, second in zip(samples[::2], samples[1::2], strict=True):
            self.assertEqual({first["arm"], second["arm"]}, {"original", "compact"})
            self.assertEqual(
                {k: v for k, v in first.items() if k != "arm"},
                {k: v for k, v in second.items() if k != "arm"},
            )
        self.assertEqual(12, sum(row["required"] for row in samples[::2]))
        self.assertEqual(28, sum(not row["required"] for row in samples[::2]))
