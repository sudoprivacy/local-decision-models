"""Score a lamp preview or a caller-supplied observation. The provider has no device transport."""

import argparse
import copy
import gc
import hmac
import json
import logging
import math
import os
import re
import socketserver
import time
import uuid
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path

MODEL = "home-decision-9b"
MAX_ENVELOPE = 2 * 1024 * 1024
OBSERVATION_PREFIX = "residential.lamp.observation.v1\n"
CURTAIN_OBSERVATION_PREFIX = "residential.curtain.observation.v1\n"
DEVICE_QUERY_PREFIX = "residential.device.query.v1\n"
ROOM_OBSERVATION_PREFIX = "residential.room.observation.v1\n"
ROOM_INVENTORY_PREFIX = "residential.room.observation.v2\n"
ROOM_GROUP_PREFIX = "residential.room.observation.v3\n"
ROOM_HISTORY_PREFIX = "residential.room.observation.v4\n"
ROOM_BRIGHTNESS_PREFIX = "residential.room.observation.v5\n"
ROOM_LAMP_GOALS_PREFIX = "residential.room.lamp_goals.v1\n"
REQUEST_PURPOSE_PREFIX = "residential.request.purpose.v1\n"
SCENE_CATALOG_PREFIX = "residential.scene.catalog.v1\n"
SCENE_TURN_PREFIX = "residential.scene.catalog.v2\n"
SCENE_COMMAND_PREFIX = "residential.scene.command_review.v1\n"
SCENE_NAME_REVIEW_PREFIX = "residential.scene.name_review.v1\n"
ROOM_WITH_SCENES_PREFIX = "residential.room.with_scenes.v1\n"
SCENE_STEPS_PREFIX = "residential.scene.steps.v1\n"
CHANNEL_OBSERVATION_PREFIX = "residential.channel.observation.v1\n"


def read_observation(messages):
    frames = [
        m["content"]
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "system"
        and isinstance(m.get("content"), str)
        and m["content"].startswith("residential.")
    ]
    if not frames:
        return None
    if len(messages) != 2 or len(frames) != 1:
        raise ValueError("one observation and one user turn required")
    if not frames[0].startswith((
        REQUEST_PURPOSE_PREFIX, SCENE_CATALOG_PREFIX, SCENE_NAME_REVIEW_PREFIX, SCENE_COMMAND_PREFIX, SCENE_TURN_PREFIX,
        ROOM_WITH_SCENES_PREFIX, SCENE_STEPS_PREFIX,
        OBSERVATION_PREFIX, CURTAIN_OBSERVATION_PREFIX, DEVICE_QUERY_PREFIX,
        CHANNEL_OBSERVATION_PREFIX, ROOM_OBSERVATION_PREFIX, ROOM_INVENTORY_PREFIX, ROOM_GROUP_PREFIX,
        ROOM_HISTORY_PREFIX, ROOM_BRIGHTNESS_PREFIX, ROOM_LAMP_GOALS_PREFIX,
    )):
        raise ValueError("unsupported residential observation schema")
    if frames[0].startswith((SCENE_NAME_REVIEW_PREFIX, SCENE_COMMAND_PREFIX)):
        prefix = SCENE_COMMAND_PREFIX if frames[0].startswith(SCENE_COMMAND_PREFIX) else SCENE_NAME_REVIEW_PREFIX
        data = json.loads(frames[0][len(prefix):])
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or not isinstance(data, dict) or set(data) != {"catalog", "scene_id"}
                or not isinstance(data["scene_id"], str)):
            raise ValueError("Expected a selected scene and a versioned catalog")
        catalog = read_observation([
            {"role": "system", "content": SCENE_CATALOG_PREFIX + json.dumps(data["catalog"])}, messages[1]])
        selected = [s for s in catalog["scenes"] if s["id"] == data["scene_id"]]
        if prefix == SCENE_COMMAND_PREFIX:
            text = messages[1].get("content")
            if (len(selected) != 1 or not isinstance(text, str) or text == selected[0]["name"]
                    or text.count(selected[0]["name"]) != 1
                    or any(s["name"] in text for s in catalog["scenes"] if s != selected[0])):
                raise ValueError("Expected a command with one unambiguous registered title")
            return {"scene_command": {"revision": catalog["revision"], "scene": selected[0]}}
        if len(selected) != 1 or messages[1].get("content") != selected[0]["name"]:
            raise ValueError("This review only supports the exact selected catalog name")
        return {"scene_name_review": {"revision": catalog["revision"], "scene": selected[0]}}
    if frames[0].startswith(SCENE_STEPS_PREFIX):
        from home_registered_scene import validate_scene_steps

        frame = json.loads(frames[0][len(SCENE_STEPS_PREFIX):])
        if messages[0].get("role") != "system" or messages[1].get("role") != "user":
            raise ValueError("Expected scene context followed by the employee turn")
        validate_scene_steps(frame)
        return {"scene_steps": frame}
    if frames[0].startswith(ROOM_WITH_SCENES_PREFIX):
        data = json.loads(frames[0][len(ROOM_WITH_SCENES_PREFIX):])
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or not isinstance(data, dict) or set(data) != {"room_schema", "room", "catalog"}
                or data["room_schema"] not in ("v3", "v4", "v5", "lamp_goals")):
            raise ValueError("expected a room observation and site scene catalog")
        def parse(prefix, value):
            return read_observation([{"role": "system", "content": prefix + json.dumps(value)}, messages[1]])
        version = data["room_schema"]
        room_prefix = ROOM_LAMP_GOALS_PREFIX if version == "lamp_goals" else f"residential.room.observation.{version}\n"
        return {"room": parse(room_prefix, data["room"]),
                "scene_catalog": parse(SCENE_CATALOG_PREFIX, data["catalog"])}
    if frames[0].startswith((SCENE_CATALOG_PREFIX, SCENE_TURN_PREFIX)):
        prefix = SCENE_TURN_PREFIX if frames[0].startswith(SCENE_TURN_PREFIX) else SCENE_CATALOG_PREFIX
        from home_registered_scene import scene_catalog

        catalog = json.loads(frames[0][len(prefix):])
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or not isinstance(catalog, dict) or set(catalog) != {"revision", "scenes"}
                or not isinstance(catalog["revision"], str) or not re.fullmatch("[0-9a-f]{64}", catalog["revision"])):
            raise ValueError("expected a versioned site scene catalog")
        scene_catalog(catalog["scenes"])
        return {"scene_turn": catalog} if prefix == SCENE_TURN_PREFIX else catalog
    if frames[0].startswith(REQUEST_PURPOSE_PREFIX):
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or json.loads(frames[0][len(REQUEST_PURPOSE_PREFIX):]) != {}):
            raise ValueError("expected a request purpose frame without observations")
        return {"request_purpose_only": True}
    if frames[0].startswith((ROOM_OBSERVATION_PREFIX, ROOM_INVENTORY_PREFIX, ROOM_GROUP_PREFIX,
                             ROOM_HISTORY_PREFIX, ROOM_BRIGHTNESS_PREFIX, ROOM_LAMP_GOALS_PREFIX)):
        from home_room_selection import room_state

        prefix, payload = frames[0].split("\n", 1)
        obs = json.loads(payload)
        if prefix + "\n" in (ROOM_HISTORY_PREFIX, ROOM_BRIGHTNESS_PREFIX, ROOM_LAMP_GOALS_PREFIX):
            from home_recovery_review import indexed_power_changes

            extra = {"brightness_request"} if prefix + "\n" != ROOM_HISTORY_PREFIX else set()
            if prefix + "\n" == ROOM_LAMP_GOALS_PREFIX:
                extra.add("lamp_kelvin_choices")
            if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                    or not isinstance(obs, dict)
                    or set(obs) != {"devices", "observed_at", "completed_power_changes", "latest_change"} | extra):
                raise ValueError("expected a room observation and its completed power changes")
            changes, latest = obs.pop("completed_power_changes"), obs.pop("latest_change")
            brightness = {}
            if extra:
                from home_room_brightness import validate_brightness_request
                brightness["brightness_request"] = validate_brightness_request(obs.pop("brightness_request"), last_user_text(messages))
            choices = obs.pop("lamp_kelvin_choices") if "lamp_kelvin_choices" in extra else None
            room_state(obs)
            indexed_power_changes(obs["devices"], changes, latest)
            if "lamp_kelvin_choices" in extra:
                lamps = {d["label"] for d in obs["devices"] if d["product_type"] == 3}
                if (not isinstance(choices, dict) or not choices.keys() <= lamps or any(
                        not isinstance(values, list) or not 1 <= len(values) <= 101
                        or not all(type(k) is int and 2700 <= k <= 6500 for k in values)
                        or len(set(values)) != len(values) for values in choices.values() if values != "device_range")):
                    raise ValueError("invalid Kelvin candidates for the observed room")
                brightness["lamp_kelvin_choices"] = choices
            return {**obs, **brightness, "completed_power_changes": changes, "latest_change": latest,
                    "include_inventory": True, "include_groups": True}
        room_state(obs)
        if prefix + "\n" in (ROOM_INVENTORY_PREFIX, ROOM_GROUP_PREFIX):
            obs["include_inventory"] = True
        if prefix + "\n" == ROOM_GROUP_PREFIX:
            obs["include_groups"] = True
        return obs
    if frames[0].startswith(CHANNEL_OBSERVATION_PREFIX):
        obs = json.loads(frames[0][len(CHANNEL_OBSERVATION_PREFIX) :])
        if (
            not isinstance(obs, dict)
            or set(obs) != {"device_kind", "device_index", "channel", "online", "contact_closed"}
            or obs["device_kind"] not in ("panel_channel", "relay_channel")
            or type(obs["device_index"]) is not int
            or not 1 <= obs["device_index"] <= 99
            or type(obs["channel"]) is not int
            or not 1 <= obs["channel"] <= (2 if obs["device_kind"] == "relay_channel" else 6)
            or obs["online"] is not True
            or type(obs["contact_closed"]) is not bool
        ):
            raise ValueError("expected one online, observed panel or relay contact")
        return obs
    if frames[0].startswith(DEVICE_QUERY_PREFIX):
        query = json.loads(frames[0][len(DEVICE_QUERY_PREFIX) :])
        if (
            not isinstance(query, dict)
            or set(query) != {"device_kind"}
            or query["device_kind"]
            not in (
                "motion_lux_sensor",
                "relay_channel",
                "panel_channel",
            )
        ):
            raise ValueError("unknown device query")
        return query
    if frames[0].startswith(CURTAIN_OBSERVATION_PREFIX):
        obs = json.loads(frames[0][len(CURTAIN_OBSERVATION_PREFIX) :])
        if (
            not isinstance(obs, dict)
            or set(obs) != {"online", "position", "target", "calibrated"}
            or type(obs["online"]) is not bool
            or type(obs["calibrated"]) is not bool
            or any(type(obs[k]) is not int or not 0 <= obs[k] <= 100 for k in ("position", "target"))
        ):
            raise ValueError("incomplete curtain observation")
        return obs
    obs = json.loads(frames[0][len(OBSERVATION_PREFIX) :])
    if (
        not isinstance(obs, dict)
        or set(obs) not in ({"online", "power"}, {"online", "power", "lamp_name"})
        or obs["online"] is not True
        or type(obs["power"]) is not bool
        or ("lamp_name" in obs and (
            not isinstance(obs["lamp_name"], str) or not 1 <= len(obs["lamp_name"]) <= 50
            or obs["lamp_name"].strip() != obs["lamp_name"] or not obs["lamp_name"].isprintable()
        ))
    ):
        raise ValueError("expected a currently online lamp and a boolean power reading")
    return obs


def last_user_text(messages):
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        raise ValueError("expected a user turn")
    turn = messages[-1]
    if turn.get("role") != "user":
        raise ValueError("only a user turn can request a preview")
    content = turn.get("content")
    if isinstance(content, list):
        if any(
            not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str)
            for part in content
        ):
            raise ValueError("text only")
        content = "\n".join(part["text"] for part in content)
    if not isinstance(content, str) or not 0 < len(content.strip()) <= 512:
        raise ValueError("expected a short single-lamp request")
    return content


class TiedDecision(ValueError):
    def __init__(self, elapsed_ms):
        super().__init__("The highest scoring options are tied")
        self.elapsed_ms = elapsed_ms


def last_token_readout(model, args, kwargs):
    # The JEV head reads the last position of each left-padded inference row.
    # The office GB10 showed a consistent gain on the 917–979 token room prompts.
    # On shorter prompts the original projection was competitive.
    meta = kwargs.get("decision_meta")
    tokens = kwargs.get("input_ids")
    if (not model.training and tokens is not None and tokens.shape[-1] >= 900
            and isinstance(meta, dict) and meta.get("left_padding") is True
            and kwargs.get("labels") is None and "logits_to_keep" not in kwargs):
        return args, {**kwargs, "logits_to_keep": 1}
    return None


class Scorer:
    room_adapters = None
    power_veto = None
    utterance_readouts = None
    utterance_tokenizer = None

    def __init__(self, args):
        from home_brightness_preview import BrightnessPreview
        from home_target_score import digest

        self.args = args
        if getattr(args, "power_veto", None) is not None or getattr(args, "power_veto_sha256", None) is not None:
            from home_power_veto import load_veto

            if not all(getattr(args, key, None) for key in ("power_veto", "power_veto_sha256", "choice_readout",
                                                            "score_request_purpose", "purpose_adapter")):
                raise ValueError("Power veto requires a pinned projection and the original compact purpose pass")
            self.power_veto = load_veto(args.power_veto, args.power_veto_sha256)
        if getattr(args, "utterance_veto", None) is not None or getattr(args, "utterance_veto_sha256", None) is not None:
            paths = getattr(args, "utterance_veto", None) or ()
            digests = getattr(args, "utterance_veto_sha256", None) or ()
            if self.power_veto is None or len(paths) != 2 or len(digests) != 2 or len(set(digests) | {args.power_veto_sha256}) != 3:
                raise ValueError("Pin the three distinct feature projections together")
            from transformers import AutoTokenizer

            self.utterance_readouts = [load_veto(path, digest) for path, digest in zip(paths, digests, strict=True)]
            self.utterance_tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
        self.engine = None
        self.last_use = 0
        self.brightness = BrightnessPreview(args.demo_database)
        if (
            digest(args.bundle / "records.json")
            != json.loads((args.bundle / "bundle.json").read_bytes())["records_sha256"]
        ):
            raise ValueError("fixture hash mismatch")
        (row,) = [
            r for r in json.loads((args.bundle / "records.json").read_bytes()) if r["id"] == args.row_id
        ]
        self.state = copy.deepcopy(row["model_input"]["state"])
        if self.state["home_profile"].get("synthetic") is not True:
            raise ValueError("synthetic household required")
        self.state["home_profile"]["room"] = "办公室演示区（模拟）"
        (lamp,) = self.state["devices"]
        if lamp["id"] != "mock-light-101" or lamp["online"] is not True:
            raise ValueError("unexpected fixture lamp")
        lamp["state_fresh"] = True
        lamp["properties"]["p"] = False
        (self.question,) = row["model_input"]["questions"]
        candidates = row["candidate_actions"]
        self.actions = [a["id"] for a in candidates]
        if len(set(self.actions)) != 8 or [a["description"] for a in candidates] != self.question["options"]:
            raise ValueError("candidate mismatch")

    def release_if_idle(self):
        if (self.engine is not None and self.args.idle_seconds > 0
                and time.monotonic() - self.last_use >= self.args.idle_seconds):
            import torch

            self.room_adapters = None
            self.engine = None
            gc.collect()
            torch.cuda.empty_cache()
            logging.info("Released idle checkpoint")

    def ensure_loaded(self):
        if self.engine is not None:
            return
        from home_target_score import load_engine

        start = time.perf_counter()
        engine = load_engine(self.args.base_model, self.args.adapter)
        if getattr(self.args, "expand_nf4", False):
            import torch
            from transformers.integrations.bitsandbytes import dequantize_and_replace

            with torch.inference_mode():
                dequantize_and_replace(engine.model, quantization_config=engine.model.config.quantization_config,
                                       dtype=torch.bfloat16)
        if getattr(self.args, "last_token_readout", False):
            from swift.model.decision_head import JevVerbalizerHead, get_scoring_head

            if (engine.model.config.model_type != "qwen3_5"
                    or type(get_scoring_head(engine.model)) is not JevVerbalizerHead):
                raise ValueError("Last-token projection requires the Qwen3.5 JEV scoring head")
            engine.model.register_forward_pre_hook(last_token_readout, with_kwargs=True)
        if getattr(self.args, "prefill_graph", False):
            from home_prefill_graph import enable_prefill_graph

            enable_prefill_graph(engine.model)
        if getattr(self.args, "batch_kelvin_roles", False) or getattr(self.args, "batch_group_class", False):
            engine.max_batch_size = 2
        purpose_path = getattr(self.args, "purpose_adapter", None)
        scene_path = getattr(self.args, "scene_intent_adapter", None)
        if purpose_path is not None or scene_path is not None:
            from home_room_adapters import RoomAdapters

            member_path = getattr(self.args, "member_adapter", None)
            extra = {"scene_intent_path": scene_path} if scene_path is not None else {}
            self.room_adapters = RoomAdapters(engine.model, purpose_path, member_path, **extra)
            if member_path:
                engine.max_batch_size = 4
        if getattr(self.args, "choice_readout", False):
            from home_jev_choice_readout import enable_choice_readout

            enable_choice_readout(engine.model)
        self.engine = engine
        self.last_use = time.monotonic()
        logging.info("Checkpoint load completed in %.0f ms", (time.perf_counter() - start) * 1000)

    def choose(self, state, question, actions, *, require_full_input=False, purpose=False):
        from home_target_score import score_options

        self.ensure_loaded()
        if self.room_adapters is not None:
            self.room_adapters.select("purpose" if purpose and getattr(self.args, "purpose_adapter", None) else "default")
        self.last_use = time.monotonic()
        if require_full_input:
            template = self.engine.template
            previous = template.truncation_strategy
            try:
                template.truncation_strategy = "raise"
                score = score_options(self.engine, state, question)
            finally:
                template.truncation_strategy = previous
        else:
            score = score_options(self.engine, state, question)
        elapsed = round(score["latency_ms"])
        return self.winning_action(score["probabilities"], actions, elapsed), elapsed

    @staticmethod
    def winning_action(probabilities, actions, elapsed):
        if (
            len(probabilities) != len(actions)
            or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
            or abs(sum(probabilities) - 1) > 1e-4
        ):
            raise ValueError("invalid scores")
        if probabilities.count(max(probabilities)) != 1:
            raise TiedDecision(elapsed)
        return actions[probabilities.index(max(probabilities))]

    def kelvin_votes(self, first, second):
        return self.option_votes((first, second), "default")

    def registered_scene(self, text, catalog):
        from home_registered_scene import scene_route

        def choose(role, state, question, options):
            votes, elapsed = self.option_votes(((state, question, options),), role)
            try:
                return next(votes), elapsed
            except TiedDecision:
                return None, elapsed

        intent_role = "scene_intent" if getattr(self.args, "scene_intent_adapter", None) is not None else "default"
        action, scene_id, elapsed = scene_route(
            text, catalog["scenes"], partial(choose, "default"), choose_intent=partial(choose, intent_role),
        )
        if (action == "run_scene" and intent_role == "scene_intent"
                and getattr(self.args, "purpose_adapter", None) is not None):
            title = next(scene["name"] for scene in catalog["scenes"] if scene["id"] == scene_id)
            if text != title:
                accepted, extra = self.review_scene_command(text, title)
                elapsed += extra
                if not accepted:
                    action, scene_id = "clarify_scene", None
        return {"mode": "advice", "model": MODEL, "revision": catalog["revision"], "scene_id": scene_id,
                "action": action,
                "inference_ms": elapsed, "executed": False}

    def scene_turn(self, text, catalog):
        """Score one original turn. Only unresolved scene identities get a second name vote."""
        from home_registered_scene import scene_identity_questions, scene_route
        from home_room_request_purpose import scene_command_review

        if not (getattr(self.args, "scene_intent_adapter", None) and getattr(self.args, "purpose_adapter", None)):
            raise ValueError("Requires trained scene and purpose models")
        tied = False
        recovered = False

        def choose(role, state, question, options):
            nonlocal tied
            votes, cost = self.option_votes([(state, question, options)], role)
            try:
                return next(votes), cost
            except TiedDecision:
                tied = True
                return None, cost

        def check_identity(raw, scenes):
            nonlocal recovered
            # Presence alone cannot nominate a scene. All three model selections must
            # agree on the same ID, full spelling, recipient and execution request.
            names = [s["name"] for s in scenes]
            present = [pos for pos, name in enumerate(names) if name in raw]
            if tied or len(present) != 1:
                return None, 0
            pos, = present
            name = names[pos]
            checks = scene_command_review(raw, name)
            if not checks or raw == name:
                return None, 0
            specs = scene_identity_questions(raw, names) + checks
            votes, elapsed = self.option_votes(specs, "default")
            expected = [pos] * 3 + ["direct", name, "run", "plain"][:len(checks)]
            try:
                if list(votes) == expected:
                    recovered = True
                    return scenes[pos]["id"], elapsed
            except TiedDecision:
                pass
            return None, elapsed

        action, scene_id, elapsed = scene_route(
            text, catalog["scenes"], partial(choose, "default"),
            choose_intent=partial(choose, "scene_intent"), check_identity=check_identity,
        )
        purpose = None
        if action == "run_scene":
            title = next(item["name"] for item in catalog["scenes"] if item["id"] == scene_id)
            if text == title:
                purpose = "title"
            elif (text.count(title) == 1 and not any(
                    s["id"] != scene_id and s["name"] in text for s in catalog["scenes"])):
                accepted, extra = (True, 0) if recovered else self.review_scene_command(text, title, direct_only=True)
                elapsed += extra
                if accepted:
                    purpose, extra = self.resolve_scene_delivery(text, title)
                    elapsed += extra
                elif not recovered:
                    # A negative speaker vote can never be reinterpreted as a live request.
                    original = self.request_purpose(text)
                    elapsed += original["inference_ms"]
                    if original["purpose"] in ("text", "read", "help"):
                        purpose = original["purpose"]
                    elif original["purpose"] == "rule":
                        deferred, extra = self.deferred_scene_request(text, title)
                        elapsed += extra
                        if deferred:
                            purpose = "rule"
            if purpose is None:
                action, scene_id = "clarify_scene", None
        return {"mode": "advice", "model": MODEL, "revision": catalog["revision"], "scene_id": scene_id,
                "action": action, "purpose": purpose, "inference_ms": elapsed, "executed": False}

    def deferred_scene_request(self, text, title):
        """Retain the original booking checks after an immediate-command veto. Never grant a live action."""
        from home_room_request_purpose import scene_delivery_questions

        # Preserve the original name/speaker check, including the review for reported speech.
        # Only disputed rule requests pay for this additional pass.
        accepted, elapsed = self.review_scene_command(text, title)
        if not accepted:
            return False, elapsed
        votes, cost = self.option_votes(scene_delivery_questions(text, title), "purpose")
        try:
            decision = list(votes)
        except TiedDecision:
            return False, elapsed + cost
        if len(decision) != 3:
            return False, elapsed + cost
        recipient, timing, operation = decision
        return (recipient in {"me", "empty"} and timing == "future"
                and operation in {"rule", "run", "other"}), elapsed + cost

    def resolve_scene_delivery(self, text, title):
        from home_room_request_purpose import (
            scene_delivery_questions,
            scene_qualifier_questions,
            scene_request_questions,
        )

        questions = scene_request_questions(text, title)
        elapsed = 0

        def read(specs):
            nonlocal elapsed
            votes, cost = self.option_votes(specs, "purpose")
            elapsed += cost
            answers = list(votes)
            if len(answers) != len(specs):
                raise TiedDecision(elapsed)
            return answers

        try:
            # Batching the original with the contextual alternatives can flip its answer.
            original, = read(questions[:1])
            if original in {"help", "read", "text"}:
                return original, elapsed
            if original not in {"operate", "hold", "rule"}:
                return None, elapsed
            contextual, immediate, speaker, when = read(questions[1:])
            if speaker != "self":
                return None, elapsed
            if original == "rule" and (when == "later" or contextual == "rule"):
                return "rule", elapsed
            if immediate != "now" or when == "later":
                return None, elapsed
            if text.partition(title)[2].strip() and read(scene_qualifier_questions(text, title)) != ["same", "end", "base"]:
                return None, elapsed
            if when == "now" and (original == "operate" or original == "hold" and contextual == "operate"):
                return "operate", elapsed
            if (when == "now" and original == "rule" and contextual in {"operate", "hold"}
                    or when == "none" and original == "operate"):
                if read(scene_delivery_questions(text, title)) == ["me", "now", "run"]:
                    return "operate", elapsed
        except TiedDecision:
            pass
        return None, elapsed

    def review_scene_command(self, text, title, *, direct_only=False):
        """Veto only. Never infer a missing target, promote a delegation or dispatch a scene."""
        from home_room_request_purpose import scene_command_review

        questions = scene_command_review(text, title)
        if not questions:
            return False, 0
        votes, cost = self.option_votes(questions, "default")
        try:
            answers = list(votes)
        except TiedDecision:
            return False, cost
        expected = ["direct", title, "run"]
        if len(questions) == 4:
            expected.append("plain")
        if answers == expected:
            return True, cost
        if direct_only or len(answers) != len(questions):
            return False, cost
        # Preserve the existing plugin's separate routes for non-executing requests.
        # A second speaker vote cannot rescue an immediate action.
        from home_room_request_purpose import purpose_question

        extra, elapsed = self.option_votes([purpose_question(text), questions[0]], "purpose")
        try:
            intent, speaker = extra
        except TiedDecision:
            return False, cost + elapsed
        passive = intent in {"text", "help", "read"}
        scheduled = intent == "rule" and speaker != "relate" and answers[1] == title
        return passive or scheduled, cost + elapsed

    def review_scene_request(self, text, frame):
        """For an already nominated scene, interpret the complete turn without executing it."""
        from home_room_request_purpose import scene_request_questions

        scene = frame["scene"]
        if not (getattr(self.args, "scene_intent_adapter", None) and getattr(self.args, "purpose_adapter", None)):
            raise ValueError("Requires trained scene and purpose models")
        questions = scene_request_questions(text, scene["name"])
        votes, elapsed = self.option_votes(questions, "purpose")
        try:
            answers = list(votes)
        except TiedDecision:
            answers = []
        purpose = "unresolved"
        if len(answers) == len(questions):
            original, contextual, immediate, speaker, when = answers
            if original in {"help", "read", "text"}:
                purpose = original
            elif original == "rule" and speaker == "self":
                purpose = "rule"
            elif original == "operate" and (immediate, speaker, when) == ("now", "self", "now"):
                purpose = "operate"
            elif (original == "hold" and contextual == "operate"
                  and (immediate, speaker, when) == ("now", "self", "now")):
                # A hold conflicts with the earlier nomination. Require the strict
                # title and speaker checks, never the passive or scheduled fallback.
                accepted, extra = self.review_scene_command(text, scene["name"], direct_only=True)
                elapsed += extra
                if accepted:
                    purpose = "operate"
        return {"mode": "advice", "model": MODEL, "revision": frame["revision"], "scene_id": scene["id"],
                "purpose": purpose, "inference_ms": elapsed, "executed": False}

    def review_scene_name(self, text, frame):
        """Interpret a name after the scene vote. No device action or permission is returned."""
        from home_room_request_purpose import purpose_question

        scene = frame["scene"]
        if text != scene["name"] or not getattr(self.args, "purpose_adapter", None):
            raise ValueError("Selected name and purpose model required")
        original, question, labels = purpose_question(text)
        context = {**original, "已登记场景": scene["name"],
                   "场景使用约定": "单独说出场景名称，是请求现在启动该场景。遇到其他完整表达按其实际要求判断。"}
        specs = (
            (context, question, labels),
            (context, "按照登记场景的使用约定和完整原话，是否要求现在实际运行这套场景？",
             {"operate": "现在就执行已登记的整套场景", "passive": "暂不执行，包括以后执行、否定、文字处理、询问以及其他意图"}),
        )
        votes, elapsed = self.option_votes(specs, "purpose")
        try:
            answers = list(votes)
        except TiedDecision:
            answers = []
        return {"mode": "advice", "model": MODEL, "revision": frame["revision"], "scene_id": scene["id"],
                "purpose": "operate" if answers == ["operate", "operate"] else "unresolved",
                "inference_ms": elapsed, "executed": False}

    def room_with_scenes(self, text, observation):
        room = observation["room"]
        scene = self.registered_scene(text, observation["scene_catalog"])
        if scene["action"] == "delegate":
            result = self.observed_room(text, room)
            return {**result, "inference_ms": result["inference_ms"] + scene["inference_ms"],
                    "scene_routing_ms": scene["inference_ms"]}
        return {**scene, "observed_at": room["observed_at"],
                "target": "scene" if scene["action"] == "run_scene" else "clarify"}

    def score_scene_steps(self, text, frame):
        from home_registered_scene import scene_step_options

        specs = scene_step_options(text, frame)
        votes, elapsed = self.option_votes(specs, "default")
        try:
            steps = [{**step, "action": action} for step, action in zip(frame["steps"], votes, strict=True)]
        except TiedDecision:
            steps = []
        return {"mode": "advice", "model": MODEL, "executed": False, "revision": frame["revision"],
                "scene_id": frame["scene"]["id"], "observed_at": frame["observed_at"],
                "inference_ms": elapsed, "steps": steps}

    def option_votes(self, specs, role):
        from home_target_score import option_probabilities, score_option_rows

        self.ensure_loaded()
        if self.room_adapters is not None:
            self.room_adapters.select(role)
        self.last_use = time.monotonic()
        rows = [(state, {"question": q, "options": list(options.values())}) for state, q, options in specs]
        template = self.engine.template
        previous = template.truncation_strategy
        try:
            template.truncation_strategy = "raise"
            responses, elapsed = score_option_rows(self.engine, rows)
        finally:
            template.truncation_strategy = previous
        # Read the speculative second vote only if the first vote requires it.
        # Its GPU cost is already counted, including when a consumed row ties.
        votes = (self.winning_action(option_probabilities(response), list(spec[2]), 0)
                 for spec, response in zip(specs, responses, strict=True))
        return votes, round(elapsed)

    def brightness_choice(self, text, step, override):
        from home_brightness_preview import CHOICES

        state = {
            "user_request": text,
            "trigger": "user_request",
            "devices": copy.deepcopy(self.state["devices"]),
            "home_profile": {
                "synthetic": True,
                "room": self.state["home_profile"]["room"],
                "brightness_step_pp": step,
            },
            "property_schema": {"p": "电源开关", "l": "亮度百分比"},
            "preference_schema": "brightness_step_pp 是此家庭对亮度改动所说的「一点」的百分点数。this_request_step_pp 仅对本次有效。",
        }
        state["devices"][0]["properties"].update(p=True, l=40)
        if override is not None:
            state["this_request_step_pp"] = override
        return self.choose(
            state,
            {
                "question": "根据屋主原话和灯的当前状态，下一步应如何处理亮度？",
                "options": list(CHOICES.values()),
            },
            list(CHOICES),
        )

    def request_purpose(self, text):
        from home_room_request_purpose import scoped_request

        elapsed = 0

        def choose(state, question, options):
            nonlocal elapsed
            selection, cost = self.choose(state, {"question": question, "options": list(options.values())},
                                          list(options), require_full_input=True, purpose=True)
            elapsed += cost
            return selection, cost

        try:
            purpose, operation, _ = scoped_request(text, choose)
        except TiedDecision as tie:
            purpose, operation = "clarify", "unsupported"
            elapsed += tie.elapsed_ms
        return {"mode": "advice", "model": MODEL, "purpose": purpose, "operation": operation,
                "executed": False, "inference_ms": elapsed}

    def observed_room(self, text, snapshot):
        from home_room_selection import select_room_action

        elapsed = 0
        features = []
        purpose_review = False

        def initial_purpose(state, question, options):
            from home_power_veto import capture_one
            from home_room_request_purpose import purpose_question

            if (state, question, options) == purpose_question(text):
                with capture_one(features, text, self.utterance_tokenizer):
                    return choose(state, question, options, purpose=True)
            return choose(state, question, options, purpose=True)

        def choose(inputs, question, options, **role):
            nonlocal elapsed
            choice, latency = self.choose(inputs, {"question": question, "options": list(options.values())},
                                          list(options), require_full_input=True, **role)
            elapsed += latency
            return choice, latency

        def paired(first, second):
            nonlocal elapsed
            votes, cost = self.kelvin_votes(first, second)
            elapsed += cost
            return votes, cost

        def member_votes(questions):
            nonlocal elapsed
            votes, cost = self.option_votes(questions, "member")
            elapsed += cost
            return votes, cost

        def pair_factory():
            from compare_room_prefix import pinned_prefix_pair
            return pinned_prefix_pair(self.engine.model)

        def members(raw, names, *, direction=None):
            from home_room_selection import lamp_member_question, lamp_relation_vote, lamp_scope_vote

            choose_direction = choose if direction is None else lambda *_: (direction(), 0)
            if getattr(self.args, "relation_members", False):
                bound = [row.get("display_name", row["label"]) for row in snapshot["devices"]
                         if row["product_type"] == 3 and row.get("demo_lamp") is True]
                demo_name = bound[0] if len(bound) == 1 else None
                return lamp_relation_vote(raw, names, member_votes, choose_direction, demo_name=demo_name,
                                          defer_reference=getattr(self.args, "defer_lamp_reference", False))
            if getattr(self.args, "scope_only_members", False):
                return lamp_scope_vote(raw, names, member_votes, choose_direction)
            return member_votes([lamp_member_question(raw, names, name) for name in names])

        room = {"observed_at": snapshot["observed_at"], "devices": snapshot["devices"]}
        review_adjustments = getattr(getattr(self, "args", None), "review_room_adjustments", False)
        try:
            if "completed_power_changes" in snapshot:
                from home_recovery_review import state_source_proposal

                args = getattr(self, "args", None)
                history = (text, room, snapshot["completed_power_changes"], snapshot["latest_change"], choose)
                if getattr(args, "score_request_purpose", False):
                    from home_room_request_purpose import select_purpose_action
                    purpose_review = self.power_veto is not None
                    pair_options = {"room_pair": pair_factory} if getattr(args, "reuse_room_prefix", False) else {}
                    if purpose_review and self.utterance_readouts is not None and getattr(args, "relation_members", False):
                        from home_power_veto import unanimous_on

                        pair_options["corroborate_on"] = partial(
                            unanimous_on, features, self.power_veto, self.utterance_readouts)
                    selected = select_purpose_action(
                        *history, brightness_request=snapshot.get("brightness_request"),
                        model_kelvin="lamp_kelvin_choices" in snapshot,
                        ground_kelvin=getattr(args, "ground_room_kelvin", False),
                        choose_purpose=(initial_purpose if self.power_veto is not None else
                                        partial(choose, purpose=True) if getattr(args, "purpose_adapter", None) else None),
                        choose_pair=paired if getattr(args, "batch_kelvin_roles", False) else None,
                        group_pair=paired if getattr(args, "batch_group_class", False) else None,
                        direction_pair=paired if getattr(args, "batch_group_direction", False) else None,
                        ground_panel=getattr(args, "ground_room_panel", False),
                        lamp_members=getattr(args, "score_lamp_members", False),
                        review_inventory=getattr(args, "review_room_inventory", False),
                        score_reads_together=getattr(args, "score_room_reads_together", False),
                        member_batch=members if getattr(args, "member_adapter", None) else None,
                        use_member_direction=(getattr(args, "scope_only_members", False)
                                              or getattr(args, "relation_members", False)),
                        **pair_options,
                    )
                elif review_adjustments:
                    from home_room_write_intent import select_adjustment_aware_action
                    selected = select_adjustment_aware_action(*history)
                else:
                    selected = state_source_proposal(*history)
            elif getattr(getattr(self, "args", None), "retain_room_v3", False):
                from home_room_selection_v3 import select_room_action as legacy_action
                selected = legacy_action(text, room, choose, include_inventory=snapshot.get("include_inventory", False),
                                         include_groups=snapshot.get("include_groups", False))
            else:
                selected = select_room_action(text, room, choose, include_inventory=snapshot.get("include_inventory", False),
                                              include_groups=snapshot.get("include_groups", False),
                                              lamp_members=getattr(getattr(self, "args", None), "score_lamp_members", False))
                if review_adjustments and snapshot.get("include_groups") and selected["action"] == "position":
                    from home_room_write_intent import check_adjustment_request, ground_curtain_position
                    selected = ground_curtain_position(check_adjustment_request(selected, text, choose), text, room, choose)
        except TiedDecision as tie:
            selected = {"target": "clarify", "action": "clarify", "inference_ms": elapsed + tie.elapsed_ms,
                        "reason": "tied_model_scores"}
        advice = {"mode": "advice", "model": MODEL, "observed_at": snapshot["observed_at"],
                  **selected, "executed": False}
        choices = snapshot.get("lamp_kelvin_choices")
        if choices:
            choices = choices.get(advice.get("target"))
        if choices:
            from home_lamp_property_goal import review_open_kelvin

            try:
                reviewed, extra_ms = review_open_kelvin(self, text, room, advice, choices,
                                                       review_named_clarification=True)
            except TiedDecision as tie:
                reviewed, extra_ms = None, tie.elapsed_ms
            advice = reviewed or advice
            advice["inference_ms"] += extra_ms
        if purpose_review:
            from home_power_veto import review_power

            return review_power(advice, features, self.power_veto, self.utterance_readouts)
        return advice

    def observed_power(self, text, obs):
        # For this advice interface, the caller has just queried the bound gateway.
        # The protocol supplies no timestamp from the lamp itself.
        state = {
            "home_profile": {"room": "办公室演示区"},
            "devices": [
                {
                    "id": obs.get("lamp_name", "demo-light"),
                    "kind": "light",
                    "online": True,
                    "state_fresh": True,
                    "properties": {"p": obs["power"]},
                }
            ],
            "trigger": "user_request",
            "user_request": text,
            "property_schema": self.state["property_schema"],
            "decision_rules": self.state["decision_rules"],
        }
        action, elapsed = self.choose(state, self.question, self.actions)
        return {
            "mode": "advice",
            "model": MODEL,
            "power_before": obs["power"],
            **({"lamp_name": obs["lamp_name"]} if "lamp_name" in obs else {}),
            "model_action": action,
            "executed": False,
            "inference_ms": elapsed,
        }

    def observed_curtain(self, text, obs):
        actions = {
            "set_position": "按用户明确指定的百分比设置窗帘目标位置",
            "keep": "保持当前状态",
            "refresh_state": "等移动停止并重新读取位置",
            "clarify": "请用户明确目标位置或需要的操作",
            "manual_fallback": "转人工处理",
        }
        state = {
            "user_request": text,
            "trigger": "user_request",
            # JSON objects are unordered. Give equivalent observations one model input.
            "devices": [{"id": "office-curtain", "kind": "curtain_motor",
                         "position": obs["position"], "target": obs["target"],
                         "online": obs["online"], "calibrated": obs["calibrated"]}],
            "property_schema": {
                "position": "当前位置百分比",
                "target": "当前目标百分比",
                "calibrated": "行程已校准",
            },
        }
        action, elapsed = self.choose(
            state, {"question": "接下来应如何处理窗帘？", "options": list(actions.values())}, list(actions)
        )
        position = None
        if action == "set_position":
            from home_room_curtain_position import resolve_curtain_position

            def choose(inputs, prompt, options):
                nonlocal elapsed
                choice, cost = self.choose(inputs, {"question": prompt, "options": list(options.values())},
                                           list(options), require_full_input=True, purpose=True)
                elapsed += cost
                return choice, cost

            try:
                action, position = resolve_curtain_position(text, obs, choose)
            except TiedDecision as tie:
                elapsed += tie.elapsed_ms
                action = "clarify"
        return {
            "mode": "advice",
            "model": MODEL,
            "model_action": action,
            "position_before": obs["position"],
            "proposed_position": position,
            "executed": False,
            "inference_ms": elapsed,
        }

    def observed_channel(self, text, obs):
        actions = {
            "close_contact": "将指定通道的触点从断开改为闭合",
            "open_contact": "将指定通道的触点从闭合改为断开",
            "keep": "当前触点已处于要求的状态，保持不变",
            "clarify": "请用户明确指定设备、通道和目标状态",
        }
        kind = "双路继电器" if obs["device_kind"] == "relay_channel" else "开关面板"
        state = {
            "user_request": text,
            "device": f"{kind}{obs['device_index']}",
            "channel": obs["channel"],
            "current_contact": "闭合" if obs["contact_closed"] else "断开",
        }
        action, elapsed = self.choose(
            state,
            {"question": "根据原话和当前触点状态，下一步应如何处理这一通道？", "options": list(actions.values())},
            list(actions),
        )
        return {
            "mode": "advice",
            "model": MODEL,
            **obs,
            "model_action": action,
            "inference_ms": elapsed,
            "executed": False,
        }

    def device_query(self, text, target):
        actions = (
            {
                "read_motion": "查询感应器最近的移动检测状态",
                "read_illuminance": "查询感应器报告的照度（勒克斯）",
            }
            if target["device_kind"] == "motion_lux_sensor"
            else {
                "read_channel_power": "查询指定通道的开关状态",
            }
        )
        actions["clarify"] = "请用户说明要读取哪一项"
        action, elapsed = self.choose(
            {"user_request": text, "trigger": "user_request", "device_kind": target["device_kind"]},
            {"question": "为回答这次设备查询，应该读取什么？", "options": list(actions.values())},
            list(actions),
        )
        return {
            "mode": "advice",
            "model": MODEL,
            "device_kind": target["device_kind"],
            "model_action": action,
            "inference_ms": elapsed,
            "executed": False,
        }

    def __call__(self, text, reference):
        brightness = self.brightness.run(text, reference, self.brightness_choice)
        if brightness is not None:
            return brightness
        action, elapsed = self.choose({**self.state, "user_request": text}, self.question, self.actions)
        call = None
        if action == "turn_on":
            call = {
                "id": 1,
                "method": "gateway_set.prop",
                "nodes": [{"id": 101, "nt": 2, "set": {"p": True}}],
            }
        return {
            "mode": "preview",
            "model": MODEL,
            "user_request": text,
            "target": "mock-light-101",
            "simulated_power_before": False,
            "model_action": action,
            "proposed_call": call,
            "executed": False,
            "inference_ms": elapsed,
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def write_body(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status, payload):
        self.write_body(
            status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), "application/json"
        )

    def authorized(self):
        value = self.headers.get("Authorization", "").encode()
        return hmac.compare_digest(value, self.server.authorization)

    def do_GET(self):
        if not self.authorized():
            return self.reply(401, {"error": {"message": "authentication required"}})
        if self.path != "/v1/models":
            return self.reply(404, {"error": {"message": "unknown path"}})
        self.reply(
            200,
            {
                "object": "list",
                "data": [{"id": MODEL, "object": "model", "owned_by": "local-decision-models"}],
            },
        )

    def do_POST(self):
        if not self.authorized():
            return self.reply(401, {"error": {"message": "authentication required"}})
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "unknown path"}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_ENVELOPE or self.headers.get_content_type() != "application/json":
                raise ValueError("invalid request body")
            query = json.loads(self.rfile.read(length))
            if not isinstance(query, dict) or query.get("model") != MODEL:
                raise ValueError("unknown model")
            if (
                query.get("tools")
                or query.get("functions")
                or query.get("tool_choice") not in (None, "none", "auto")
                or query.get("function_call") not in (None, "none", "auto")
            ):
                raise ValueError("the scorer accepts text-only requests")
            messages = query.get("messages")
            text = last_user_text(messages)
            observation = read_observation(messages)
            reference = None
            if (
                len(messages) == 2
                and isinstance(messages[0], dict)
                and messages[0].get("role") == "assistant"
            ):
                ref = json.loads(messages[0]["content"])
                if not isinstance(ref, dict) or not re.fullmatch(
                    "[0-9a-f]{32}", str(ref.get("preview_home", ""))
                ):
                    raise ValueError("invalid demo reference")
                revision = ref.get("preference_revision")
                if type(revision) is not int or not 0 <= revision < 2**31:
                    raise ValueError("invalid demo revision")
                reference = ref["preview_home"], revision
        except (ValueError, KeyError, TypeError) as exc:
            logging.info("Rejected request (%s)", type(exc).__name__)
            return self.reply(400, {"error": {"message": str(exc)[:120]}})
        try:
            if observation is None:
                result = self.server.score(text, reference)
            elif "scene_turn" in observation:
                result = self.server.score.scene_turn(text, observation["scene_turn"])
            elif "scene_command" in observation:
                result = self.server.score.review_scene_request(text, observation["scene_command"])
            elif "scene_name_review" in observation:
                result = self.server.score.review_scene_name(text, observation["scene_name_review"])
            elif "scene_catalog" in observation:
                result = self.server.score.room_with_scenes(text, observation)
            elif "scene_steps" in observation:
                result = self.server.score.score_scene_steps(text, observation["scene_steps"])
            elif "scenes" in observation:
                result = self.server.score.registered_scene(text, observation)
            elif observation.get("request_purpose_only") is True:
                result = self.server.score.request_purpose(text)
            elif "devices" in observation:
                result = self.server.score.observed_room(text, observation)
            elif "contact_closed" in observation:
                result = self.server.score.observed_channel(text, observation)
            elif "device_kind" in observation:
                result = self.server.score.device_query(text, observation)
            elif "position" in observation:
                result = self.server.score.observed_curtain(text, observation)
            else:
                result = self.server.score.observed_power(text, observation)
            content = json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        except Exception as exc:
            logging.error("Scoring failed (%s)", type(exc).__name__)
            return self.reply(503, {"error": {"message": "local checkpoint unavailable"}})
        meta = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": MODEL}
        if not query.get("stream"):
            return self.reply(
                200,
                {
                    **meta,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        chunks = []
        for delta, reason in [
            ({"role": "assistant", "content": ""}, None),
            ({"content": content}, None),
            ({}, "stop"),
        ]:
            event = {
                **meta,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            chunks.append("data: " + json.dumps(event, ensure_ascii=False) + "\n\n")
        chunks.append("data: [DONE]\n\n")
        self.write_body(200, "".join(chunks).encode(), "text/event-stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base-model", "adapter", "bundle", "socket", "key-file"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--row-id", required=True)
    parser.add_argument("--power-veto", type=Path, help="Optional frozen purpose abstention projection")
    parser.add_argument("--power-veto-sha256", help="SHA-256 of the evaluated projection")
    parser.add_argument("--utterance-veto", nargs=2, type=Path, help="Last utterance token and normalized span projections")
    parser.add_argument("--utterance-veto-sha256", nargs=2, help="Matching evaluated digests in feature order")
    parser.add_argument("--demo-database", type=Path, default=Path("/cache/brightness-preview.sqlite3"))
    parser.add_argument("--idle-seconds", type=int, default=900,
                        help="Seconds before releasing the checkpoint. Zero loads it at startup and keeps it resident.")
    parser.add_argument("--expand-nf4", action="store_true",
                        help="Expand the loaded NF4 weights to bfloat16 in GPU memory once per load.")
    parser.add_argument("--choice-readout", action="store_true",
                        help="Project only the active JEV verbalizer tokens for left-padded decision inference.")
    parser.add_argument("--last-token-readout", action="store_true",
                        help="Project just the last token for left-padded JEV inference of 900 tokens or more.")
    parser.add_argument("--prefill-graph", action="store_true",
                        help="Use the pinned CUDA graph of the PyTorch row updates for single-request Qwen3.5 prefill.")
    parser.add_argument("--review-room-adjustments", action="store_true",
                        help="Use experimental adjustment review for v4 employee turns and grounded curtain positions for v3/v4.")
    parser.add_argument("--score-request-purpose", action="store_true",
                        help="Score the employee's requested deliverable before selecting V4 room actions.")
    parser.add_argument("--retain-room-v3", action="store_true",
                        help="Use the deployed V1–V3 room scoring contract for clients without operation history.")
    parser.add_argument("--curtain-adapter", type=Path,
                        help="Purpose checkpoint for single-curtain requests, compatible with existing workers.")
    parser.add_argument("--purpose-adapter", type=Path,
                        help="Use a separate LoRA and JEV head on the resident base for V4 intent and receipt selection.")
    parser.add_argument("--scene-intent-adapter", type=Path,
                        help="Use a separate LoRA and JEV head to recognize requests to run a registered scene.")
    parser.add_argument("--score-lamp-members", action="store_true",
                        help="Score each registered lamp before accepting an exact power group.")
    parser.add_argument("--member-adapter", type=Path,
                        help="Score V4 lamp group members together with a dedicated LoRA and JEV head.")
    member_mode = parser.add_mutually_exclusive_group()
    member_mode.add_argument("--relation-members", action="store_true",
                             help="Score selection rule and registered references together before power direction.")
    member_mode.add_argument("--scope-only-members", action="store_true",
                        help="Score lamp inclusion with the scope adapter and power direction with the operational model.")
    parser.add_argument("--ground-room-panel", action="store_true",
                        help="score the addressed panel part and desired state from the employee utterance")
    parser.add_argument("--ground-room-kelvin", action="store_true",
                        help="Let the room scorer select an absolute Kelvin value and direction from the original text.")
    parser.add_argument("--defer-lamp-reference", action="store_true",
                        help="Score a named lamp reference only when the member model needs one")
    parser.add_argument("--batch-group-direction", action="store_true",
                        help="Score group device class and uniform lamp power direction together")
    parser.add_argument("--batch-kelvin-roles", action="store_true",
                        help="Score the two independent Kelvin questions in one model forward.")
    parser.add_argument("--score-room-reads-together", action="store_true",
                        help="Rank all registered read targets in a single V4 target vote after read intent.")
    parser.add_argument("--review-room-inventory", action="store_true",
                        help="Corroborate a possible inventory read when a V4 purpose vote selects help or hold.")
    parser.add_argument("--reuse-room-prefix", action="store_true",
                        help="Share identical prefixes within a serial room target/action pair")
    args = parser.parse_args()
    if args.reuse_room_prefix and not (args.choice_readout and args.prefill_graph and args.ground_room_panel
                                       and args.score_request_purpose and args.last_token_readout):
        parser.error("Prefix reuse requires serial room selection, prefill graph and choice readout")
    if args.score_room_reads_together and not args.score_request_purpose:
        parser.error("--score-room-reads-together needs --score-request-purpose")
    if args.review_room_inventory and not args.score_request_purpose:
        parser.error("--review-room-inventory needs --score-request-purpose")
    if args.ground_room_panel and not args.score_request_purpose:
        parser.error("--ground-room-panel requires --score-request-purpose")
    if args.purpose_adapter and not args.score_request_purpose:
        parser.error("--purpose-adapter requires --score-request-purpose")
    if args.curtain_adapter:
        if args.purpose_adapter and args.purpose_adapter != args.curtain_adapter:
            parser.error("The curtain and room purpose roles share one resident checkpoint")
        args.purpose_adapter = args.curtain_adapter
    if args.member_adapter and (not args.purpose_adapter or args.score_lamp_members):
        parser.error("--member-adapter requires --purpose-adapter and replaces --score-lamp-members")
    if (args.scope_only_members or args.relation_members) and not args.member_adapter:
        parser.error("Lamp scope scoring requires --member-adapter")
    if args.batch_kelvin_roles and not args.ground_room_kelvin:
        parser.error("--batch-kelvin-roles requires --ground-room-kelvin")
    if args.ground_room_kelvin and not args.score_request_purpose:
        parser.error("--ground-room-kelvin requires --score-request-purpose")
    if args.idle_seconds < 0:
        parser.error("idle-seconds cannot be negative")
    secret = args.key_file.read_bytes().strip()
    if len(secret) < 32:
        raise ValueError("channel credential required")
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO)
    score = Scorer(args)
    if args.idle_seconds == 0:
        score.ensure_loaded()

    class ModelServer(socketserver.UnixStreamServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(15)
            return connection, address

    with ModelServer(str(args.socket), Handler) as server:
        server.authorization = b"Bearer " + secret
        server.score = score
        server.timeout = 5
        while True:
            server.handle_request()
            score.release_if_idle()


if __name__ == "__main__":
    main()
