"""Score a lamp preview or a caller-supplied observation. The provider has no device transport."""

import argparse
import copy
import gc
import hashlib
import hmac
import json
import logging
import math
import os
import re
import socketserver
import time
import uuid
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler
from itertools import tee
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
SCENE_NAME_REVIEW_PREFIX = "residential.scene.name_review.v1\n"
ROOM_WITH_SCENES_PREFIX = "residential.room.with_scenes.v1\n"
SCENE_STEPS_PREFIX = "residential.scene.steps.v1\n"
CHANNEL_OBSERVATION_PREFIX = "residential.channel.observation.v1\n"


def _extract_turn(frame, transport):
    # The cohost forwards only model, messages and stream. Consume this optional
    # frame header here, before interpreting the observation or building any prompt.
    if transport is not None and isinstance(frame, dict) and "office_turn" in frame:
        token = frame.pop("office_turn")
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError("invalid observation correlation")
        transport["office_turn"] = token


def read_observation(messages, *, transport=None):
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
        REQUEST_PURPOSE_PREFIX, SCENE_CATALOG_PREFIX, SCENE_NAME_REVIEW_PREFIX, ROOM_WITH_SCENES_PREFIX, SCENE_STEPS_PREFIX,
        OBSERVATION_PREFIX, CURTAIN_OBSERVATION_PREFIX, DEVICE_QUERY_PREFIX,
        CHANNEL_OBSERVATION_PREFIX, ROOM_OBSERVATION_PREFIX, ROOM_INVENTORY_PREFIX, ROOM_GROUP_PREFIX,
        ROOM_HISTORY_PREFIX, ROOM_BRIGHTNESS_PREFIX, ROOM_LAMP_GOALS_PREFIX,
    )):
        raise ValueError("unsupported residential observation schema")
    if frames[0].startswith(SCENE_NAME_REVIEW_PREFIX):
        data = json.loads(frames[0][len(SCENE_NAME_REVIEW_PREFIX):])
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or not isinstance(data, dict) or set(data) != {"catalog", "scene_id"}
                or not isinstance(data["scene_id"], str)):
            raise ValueError("Expected a selected scene and a versioned catalog")
        catalog = read_observation([
            {"role": "system", "content": SCENE_CATALOG_PREFIX + json.dumps(data["catalog"])}, messages[1]])
        selected = [s for s in catalog["scenes"] if s["id"] == data["scene_id"]]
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
    if frames[0].startswith(SCENE_CATALOG_PREFIX):
        from home_registered_scene import scene_catalog

        catalog = json.loads(frames[0][len(SCENE_CATALOG_PREFIX):])
        _extract_turn(catalog, transport)
        if transport is not None and isinstance(catalog, dict) and "office_title_checks" in catalog:
            if not transport.get("office_turn") or catalog.pop("office_title_checks") != "v1":
                raise ValueError("expected a correlated title request")
            transport["title_checks"] = True
        if (messages[0].get("role") != "system" or messages[1].get("role") != "user"
                or not isinstance(catalog, dict) or set(catalog) != {"revision", "scenes"}
                or not isinstance(catalog["revision"], str) or not re.fullmatch("[0-9a-f]{64}", catalog["revision"])):
            raise ValueError("expected a versioned site scene catalog")
        scene_catalog(catalog["scenes"])
        if transport and transport.get("title_checks") and (
                len(catalog["scenes"]) != 1 or messages[1]["content"] != catalog["scenes"][0]["name"]):
            raise ValueError("title checks require the exact sole registered title")
        return catalog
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
        if prefix + "\n" == ROOM_LAMP_GOALS_PREFIX:
            _extract_turn(obs, transport)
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
    channel_readouts = None
    lamp_task_readouts = None
    lamp_object_models = None
    lamp_object_veto = None
    named_lamp_models = None
    scene_context = None

    def __init__(self, args):
        from home_brightness_preview import BrightnessPreview
        from home_target_score import digest

        self.args = args
        if getattr(args, "power_veto", None) is not None or getattr(args, "power_veto_sha256", None) is not None:
            from home_power_veto import load_veto

            if not all(getattr(args, key, None) for key in ("power_veto", "power_veto_sha256", "choice_readout",
                                                            "score_request_purpose", "purpose_adapter")):
                raise ValueError("Power veto requires a pinned projection and the original compact purpose pass")
            self.power_veto = load_veto(args.power_veto, args.power_veto_sha256,
                                        allow_attribution=bool(getattr(args, "utterance_veto", None)))
        if getattr(args, "utterance_veto", None) is not None or getattr(args, "utterance_veto_sha256", None) is not None:
            paths = getattr(args, "utterance_veto", None) or ()
            digests = getattr(args, "utterance_veto_sha256", None) or ()
            if self.power_veto is None or len(paths) != 2 or len(digests) != 2 or len(set(digests) | {args.power_veto_sha256}) != 3:
                raise ValueError("Pin the three distinct feature projections together")
            from transformers import AutoTokenizer

            self.utterance_readouts = [load_veto(path, digest) for path, digest in zip(paths, digests, strict=True)]
            self.utterance_tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
        path, pin = getattr(args, "scene_context", None), getattr(args, "scene_context_sha256", None)
        if path is not None or pin is not None:
            from home_scene_context import load_context

            if self.utterance_tokenizer is None or not getattr(args, "scene_intent_adapter", None):
                raise ValueError("Scene context needs the original intent and attributed purpose models")
            self.scene_context = load_context(path, pin)
        task_digests = set()
        for option, destination in (
            ("channel_review", "channel_readouts"), ("lamp_task_veto", "lamp_task_readouts"),
            ("lamp_object_review", "lamp_object_models"),
            ("lamp_object_veto", "lamp_object_veto"),
        ):
            paths = getattr(args, option, None)
            digests = getattr(args, option + "_sha256", None)
            if paths is None and digests is None:
                continue
            from home_action_completeness import load_task_views

            required = ("score_request_purpose", "ground_room_panel", "member_adapter", "relation_members")
            if self.utterance_readouts is None or not all(getattr(args, name, None) for name in required):
                raise ValueError("Task review needs the original attributed purpose and room adapters")
            if option == "lamp_object_review" and self.lamp_task_readouts is None:
                raise ValueError("Lamp object review also requires the original lamp task projections")
            if option == "lamp_object_veto" and self.lamp_object_models is None:
                raise ValueError("Lamp object veto requires the original object review")
            if task_digests.intersection(digests or ()):
                raise ValueError("Contact and lamp task projections must be distinct")
            setattr(self, destination, load_task_views(paths or (), digests or ()))
            task_digests.update(digests)
        paths = getattr(args, "named_lamp_review", None)
        digests = getattr(args, "named_lamp_review_sha256", None)
        if paths is not None or digests is not None:
            if self.lamp_object_models is None:
                raise ValueError("Named lamp review requires the original task and object reviews")
            from home_named_lamp_review import load_bundle

            self.named_lamp_models = load_bundle(paths, digests, task_digests)
            task_digests.update(digests)
        paths = getattr(args, "lamp_attribution", None)
        digests = getattr(args, "lamp_attribution_sha256", None)
        if paths is not None or digests is not None:
            if self.named_lamp_models is None:
                raise ValueError("Lamp attribution requires named lamp review")
            from home_named_lamp_review import load_attribution

            self.named_lamp_models += (load_attribution(paths, digests, task_digests),)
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

            enable_prefill_graph(engine.model, paired=getattr(self.args, "paired_prefill", False),
                                 packed_columns=getattr(self.args, "gb10_packed_columns", False),
                                 direct=getattr(self.args, "gb10_direct_inputs", False),
                                 folded=getattr(self.args, "gb10_folded_chunks", False),
                                 long_prefill=getattr(self.args, "gb10_long_prefill", False))
        if getattr(self.args, "batch_kelvin_roles", False) or getattr(self.args, "batch_group_class", False):
            engine.max_batch_size = 2
        purpose_path = getattr(self.args, "purpose_adapter", None)
        scene_path = getattr(self.args, "scene_intent_adapter", None)
        if purpose_path is not None or scene_path is not None:
            from home_room_adapters import RoomAdapters

            member_path = getattr(self.args, "member_adapter", None)
            extra = {"scene_intent_path": scene_path} if scene_path is not None else {}
            self.room_adapters = RoomAdapters(engine.model, purpose_path, member_path, **extra)
            if getattr(self.args, "joint_gdn_inputs", False):
                from home_joint_ballot import enable_gdn_inputs

                enable_gdn_inputs(self.room_adapters, paired=getattr(self.args, "paired_prefill", False))
                if getattr(self.args, "gb10_pointwise", False):
                    from home_gb10_pointwise import enable_pointwise

                    enable_pointwise(self.room_adapters, causal_conv=getattr(self.args, "gb10_causal_conv", False),
                                     row_norms=getattr(self.args, "gb10_row_norms", False))
            if getattr(self.args, "reuse_early_layers", False):
                from home_joint_ballot import LayerReuse

                self.room_adapters.layer_reuse = LayerReuse(
                    engine.model, staged=getattr(self.args, "reuse_staged_layers", False),
                    compact=getattr(self.args, "reuse_compact_layers", False),
                    one_hour=getattr(self.args, "reuse_layers_for_hour", False),
                    eight_hours=getattr(self.args, "reuse_layers_for_eight_hours", False),
                    sixteen_entries=getattr(self.args, "reuse_sixteen_entries", False),
                    on_repeat=getattr(self.args, "capture_repeated_layers", False))
            if member_path:
                engine.max_batch_size = 4
        if getattr(self.args, "choice_readout", False):
            from home_jev_choice_readout import enable_choice_readout

            enable_choice_readout(engine.model)
        self.engine = engine
        self.last_use = time.monotonic()
        logging.info("Checkpoint load completed in %.0f ms", (time.perf_counter() - start) * 1000)

    def choose(self, state, question, actions, *, require_full_input=False, purpose=False, lamp_pair=None,
               dense_read_json=False):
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
                if lamp_pair is not None and "turn_on" in actions and "turn_off" in actions:
                    lamp = state.get("设备", {}).get(state.get("选中的设备"), {})
                    if lamp.get("在线") is True and type(lamp.get("power")) is bool:
                        lamp_pair.review_power = lamp["power"]
                if dense_read_json:
                    if purpose or lamp_pair is not None:
                        raise ValueError("Incompatible read serialization mode")
                    score = score_options(self.engine, state, question, dense_read_json=dense_read_json)
                elif (getattr(getattr(self, "args", None), "reuse_sensor_detail", False) and not purpose and lamp_pair is None
                      and tuple(actions) == ("read_lux", "read_motion", "clarify")
                      and set(state) == {"员工原话", "设备", "当前状态"}):
                    # The full room and timestamp were scored normally. Match the
                    # complete second vote only, never an answer or sensor value.
                    from home_joint_ballot import score_sensor_row
                    from home_target_score import option_probabilities, score_option_rows

                    responses, elapsed_ms = score_sensor_row(
                        self.engine, self.room_adapters, (state, question), score_option_rows)
                    score = {"probabilities": option_probabilities(responses[0]), "latency_ms": elapsed_ms}
                else:
                    score = score_options(self.engine, state, question)
                if lamp_pair is not None and lamp_pair.reused:
                    # A spent pair cannot supply the retry. Do not change the
                    # prompt, input snapshot, adapter or any downstream vote.
                    elapsed_ms = score["latency_ms"]
                    probs = score["probabilities"]
                    try:
                        best = self.winning_action(probs, actions, round(elapsed_ms))
                    except TiedDecision:
                        best = None
                    change = "turn_off" if lamp_pair.review_power else "turn_on"
                    if best != change or max(probs) < 0.95:
                        score = score_options(self.engine, state, question)
                        score = {**score, "latency_ms": elapsed_ms + score["latency_ms"]}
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

    def registered_scene(self, text, catalog, *, purpose_ballot=None):
        from home_registered_scene import scene_route

        tied = False

        def choose(role, state, question, options):
            nonlocal tied
            extra = {}
            if role == "scene_intent" and purpose_ballot is not None and not contextual:
                extra["ballot"] = purpose_ballot
            elif (getattr(self.args, "reuse_scene_titles", False)
                  and len(scenes) == 1 and text == scenes[0]["name"]):
                extra["scene_title"] = True
            votes, elapsed = self.option_votes(((state, question, options),), role, **extra)
            try:
                return next(votes), elapsed
            except TiedDecision:
                tied = True
                return None, elapsed

        intent_role = "scene_intent" if getattr(self.args, "scene_intent_adapter", None) is not None else "default"
        scenes = catalog["scenes"]
        contextual = (self.scene_context is not None and intent_role == "scene_intent"
                      and getattr(self.args, "purpose_adapter", None) is not None
                      and len(scenes) == 1 and text != scenes[0]["name"] and text.count(scenes[0]["name"]) == 1)
        pick, intent = partial(choose, "default"), partial(choose, intent_role)
        if contextual:
            from home_scene_context import contextual_route, reconsider

            def resolve_name():
                if tied:
                    return False, 0
                return self.review_scene_referent(text, scenes[0]["name"])

            action, scene_id, elapsed, ballots, candidate = contextual_route(
                self, text, scenes, pick, intent, resolve_name=resolve_name)
        else:
            action, scene_id, elapsed = scene_route(text, scenes, pick, choose_intent=intent)
        if (action == "run_scene" and intent_role == "scene_intent"
                and getattr(self.args, "purpose_adapter", None) is not None):
            title = next(scene["name"] for scene in catalog["scenes"] if scene["id"] == scene_id)
            if text != title:
                accepted, extra = self.review_scene_command(
                    text, title, review_type=contextual and not tied and ballots == 3)
                elapsed += extra
                if not accepted:
                    action, scene_id = "clarify_scene", None
        if contextual and not tied:
            action, scene_id, extra = reconsider(self, text, scenes[0], action, scene_id, ballots, candidate)
            elapsed += extra
        return {"mode": "advice", "model": MODEL, "revision": catalog["revision"], "scene_id": scene_id,
                "action": action,
                "inference_ms": elapsed, "executed": False}

    def review_scene_referent(self, text, title):
        """A missing name needs an exact span and consistent object and purpose votes."""
        from home_scene_context import referent_questions

        primary, secondary = referent_questions(text, title)
        votes, elapsed = self.option_votes(primary, "default")
        expected = ["direct", title, "run"]
        if len(primary) == 5:
            expected.append("plain")
        try:
            if list(votes) != [*expected, "saved"]:
                return False, elapsed
            votes, extra = self.option_votes(secondary, "purpose")
            elapsed += extra
            if list(votes) != ["operate", "start", "start", "saved"]:
                return False, elapsed
        except TiedDecision:
            return False, elapsed
        # A contextual vote cannot overrule a standalone hold or a booking.
        answer = self.request_purpose(text)
        return answer["purpose"] == "operate", elapsed + answer["inference_ms"]

    def review_scene_command(self, text, title, *, strict=False, review_type=False):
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
        if strict or len(answers) != len(questions):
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
        if (review_type and intent == "operate" and speaker == "direct" and len(questions) == 4
                and answers[0] == "direct" and answers[2:] == ["run", "plain"]
                and answers[1] in questions[1][2] and answers[1] is not None
                and answers[1] != title and answers[1].startswith(title) and text.endswith(answers[1])):
            # The catalog already nominated this scene. Resolve a disagreement about
            # where its name ends, preserving the entire original utterance and all
            # competing spans. Never drop a qualifier or assume a missing target.
            state = {"用户原话": text, "已登记的场景名称": title}
            checks = (
                (state, "这次说的是哪一个场景？场景、模式等通称本身不构成版本名。区分改版、编号和额外要求。", questions[1][2]),
                (state, "原话末尾用了哪个场景类别通称？如有不同版本、特定对象或其他限制，选其他。",
                 {None: "其他，或没有通称", "场景": "场景", "模式": "模式"}),
            )
            votes, duration = self.option_votes(checks, "default")
            try:
                name, kind = votes
            except TiedDecision:
                return False, cost + elapsed + duration
            # Both model extractions must account for the exact same characters.
            return (name == title and kind is not None and name + kind == answers[1]), cost + elapsed + duration
        return passive or scheduled, cost + elapsed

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
        extra = {"scene_title": True} if getattr(self.args, "reuse_scene_titles", False) else {}
        votes, elapsed = self.option_votes(specs, "purpose", **extra)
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
        # The title selects only a decoder implementation. Each request still
        # builds its ordered rows from the current changed devices, scores the
        # final block and attaches this frame's revision and observation time.
        extra = {}
        if (getattr(getattr(self, "args", None), "reuse_title_steps", False)
                and text == frame["scene"]["name"] and len(specs) in (1, 2)):
            extra["scene_steps"] = True
        votes, elapsed = self.option_votes(specs, "default", **extra)
        try:
            steps = [{**step, "action": action} for step, action in zip(frame["steps"], votes, strict=True)]
        except TiedDecision:
            steps = []
        return {"mode": "advice", "model": MODEL, "executed": False, "revision": frame["revision"],
                "scene_id": frame["scene"]["id"], "observed_at": frame["observed_at"],
                "inference_ms": elapsed, "steps": steps}

    def option_scores(self, specs, role, *, ballot=None, scene_title=False, scene_steps=False):
        from home_target_score import option_probabilities, score_option_rows

        self.ensure_loaded()
        if self.room_adapters is not None:
            paired_scene = (ballot is not None and role == "scene_intent"
                            and getattr(self.room_adapters, "paired_prefill", False))
            self.room_adapters.select("purpose" if paired_scene else role)
        self.last_use = time.monotonic()
        rows = [(state, {"question": q, "options": list(options.values())}) for state, q, options in specs]
        template = self.engine.template
        previous = template.truncation_strategy
        try:
            template.truncation_strategy = "raise"
            if scene_title or scene_steps:
                from home_joint_ballot import score_title_rows

                if ballot is not None or not getattr(self.args, "reuse_scene_titles", False):
                    raise ValueError("unexpected scene title scoring")
                if scene_steps and (scene_title or not getattr(self.args, "reuse_title_steps", False)):
                    raise ValueError("unexpected scene step scoring")
                responses, elapsed = score_title_rows(self.engine, self.room_adapters, rows, score_option_rows,
                                                      role, scene_steps=scene_steps)
            elif ballot is None:
                responses, elapsed = score_option_rows(self.engine, rows)
            elif role == "default":
                from home_joint_ballot import GroupSchedule

                if not isinstance(ballot, GroupSchedule):
                    raise ValueError("unexpected default ballot")
                responses, elapsed = ballot.run(self, rows, score_option_rows)
            elif role in ("member", "scene_intent"):
                responses, elapsed = ballot.run(self, rows, score_option_rows)
            else:
                raise ValueError("unexpected paired vote")
        finally:
            template.truncation_strategy = previous
        return (option_probabilities(response) for response in responses), round(elapsed)

    def option_votes(self, specs, role, **kwargs):
        scores, elapsed = self.option_scores(specs, role, **kwargs)
        # Read the speculative second vote only if the first vote requires it.
        # Its GPU cost is already counted, including when a consumed row ties.
        votes = (self.winning_action(probs, list(spec[2]), 0)
                 for spec, probs in zip(specs, scores, strict=True))
        return votes, elapsed

    def named_open_votes(self, text, direction, *, ballot=None):
        """Only reuse confident rows. Batch shape can change a borderline vote."""
        from home_room_brightness import power_on_questions

        specs = (direction, *power_on_questions(text))
        prepared = ballot.consume(self, specs) if ballot is not None else None
        scores, elapsed = prepared or self.option_scores(specs, "default")
        answers = []
        for spec, probs in zip(specs, scores, strict=True):
            try:
                answer = self.winning_action(probs, list(spec[2]), 0)
            except TiedDecision:
                answer = None
            answers.append(answer if max(probs) >= 0.95 else None)
        action, first, second = answers
        return action, (first, second) if first and second else None, elapsed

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

    def request_purpose(self, text, *, scene_title=False):
        from home_room_request_purpose import purpose_question, scoped_request

        elapsed = 0

        def choose(state, question, options):
            nonlocal elapsed
            if scene_title and (state, question, options) == purpose_question(text):
                # Score the original standalone question with the purpose adapter.
                # A follow-up operation question must still take its normal path.
                scores, cost = self.option_scores(((state, question, options),), "purpose", scene_title=True)
                probabilities, = scores
                selection = self.winning_action(probabilities, list(options), cost)
            else:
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

    def observed_room(self, text, snapshot, *, purpose_ballot=None):
        from home_room_selection import select_room_action

        elapsed = 0
        features = []
        purpose_review = False
        named_review = None
        open_votes = None
        opening_scope = None
        group_scope = None
        schedule = None
        if getattr(getattr(self, "args", None), "joint_group_power", False):
            from home_joint_ballot import GroupSchedule

            schedule = GroupSchedule(self, text, snapshot)
        lamp_objects = getattr(self, "lamp_object_models", None)
        mentions = []
        active_pair = None

        def initial_purpose(state, question, options):
            from home_power_veto import capture_one
            from home_room_request_purpose import purpose_question

            if (state, question, options) == purpose_question(text):
                if purpose_ballot is not None:
                    paired = purpose_ballot.consume(self, text, (state, question, options),
                                                    features, named_review, mentions)
                    if paired is not None:
                        return paired
                with capture_one(features, text, self.utterance_tokenizer):
                    from contextlib import ExitStack

                    with ExitStack() as stack:
                        if named_review is not None:
                            from home_lamp_layer_review import capture_review

                            stack.enter_context(capture_review(self.engine.model, named_review.layers, features,
                                                               text, self.utterance_tokenizer))
                        if lamp_objects is not None:
                            from home_lamp_object_guard import capture_lamp_object

                            stack.enter_context(capture_lamp_object(text, self.utterance_tokenizer, mentions))
                        return choose(state, question, options, purpose=True)
            return choose(state, question, options, purpose=True)

        def choose(inputs, question, options, **role):
            nonlocal elapsed
            if schedule is not None and active_pair is None and not role:
                hint = named_review.vote if named_review is not None and opening_scope is None else None
                prepared = schedule.scope(self, (inputs, question, options), hint)
                if prepared is not None:
                    votes, cost = prepared
                    elapsed += cost
                    return next(votes), cost
            if active_pair is not None and active_pair.phase == "second" and active_pair.changed_boundary:
                role["lamp_pair"] = active_pair
            choice, latency = self.choose(inputs, {"question": question, "options": list(options.values())},
                                          list(options), require_full_input=True, **role)
            elapsed += latency
            return choice, latency

        def ordered(spec):
            # Option order matters even for otherwise identical dictionaries.
            state, question, options = spec
            return state, question, tuple(options.items())

        def paired(first, second):
            nonlocal elapsed, open_votes
            if open_votes is not None and named_review.agreed:
                from home_room_brightness import power_on_questions

                if (ordered(first), ordered(second)) == tuple(map(ordered, power_on_questions(text))):
                    votes, open_votes = open_votes, None
                    return votes, 0
            votes, cost = self.kelvin_votes(first, second)
            elapsed += cost
            return votes, cost

        def group_paired(first, second):
            nonlocal elapsed, group_scope
            if schedule is None or opening_scope is not None:
                return paired(first, second)
            prepared = schedule.family((first, second), self)
            if prepared is not None:
                elapsed += prepared[1]
                return prepared
            if schedule.requested:
                return paired(first, second)
            from home_joint_ballot import GroupBallot

            candidate = GroupBallot.prepare(text, snapshot["devices"], first, second)
            if candidate is None:
                return paired(first, second)
            schedule.requested = True
            if schedule.early_class is not None:
                prepared = schedule.take_class((first, second))
                if prepared is not None:
                    return prepared
            if not schedule.repeat:
                return paired(first, second)
            group_scope = candidate
            votes, cost = group_scope.score(self)
            elapsed += cost
            return votes, cost

        def member_votes(questions, *, opening=False, ballot=None):
            nonlocal elapsed, opening_scope
            # The named selector can fall back to the general selector, which
            # asks the member adapter the same two questions again. Retain only
            # this turn's ordered inputs and lazy votes, never a power decision.
            if not opening and opening_scope is not None:
                key, saved = opening_scope
                if key == tuple(map(ordered, questions)):
                    opening_scope = None
                    return saved, 0
            if schedule is not None and schedule.allow_whole and not opening and ballot is None:
                hint = named_review.vote if named_review is not None else None
                prepared = schedule.prepare_whole(self, questions, hint)
                if prepared is not None:
                    elapsed += prepared[1]
                    return prepared
            extra = {"ballot": ballot} if ballot is not None else {}
            votes, cost = self.option_votes(questions, "member", **extra)
            elapsed += cost
            if opening:
                votes, saved = tee(votes)
                opening_scope = (copy.deepcopy(tuple(map(ordered, questions))), saved)
            return votes, cost

        @contextmanager
        def pair_factory():
            nonlocal active_pair
            from compare_room_prefix import pinned_prefix_pair

            brightness = snapshot.get("brightness_request")
            probe = (getattr(self.args, "guard_lamp_prefix", True)
                     and brightness is not None and brightness["amounts"] == [])
            with pinned_prefix_pair(self.engine.model, lamp_probe=probe) as pair:
                active_pair = pair
                try:
                    yield pair
                finally:
                    active_pair = None

        def members(raw, names, *, direction=None, opening=False, joint=False):
            from home_room_selection import lamp_member_question, lamp_relation_vote, lamp_scope_vote

            options = {}
            if joint:
                from home_joint_ballot import NamedBallot

                options["ballot"] = NamedBallot(raw, opening)

            def choose_direction(*spec):
                nonlocal elapsed, open_votes
                if opening:
                    answer, open_votes, cost = self.named_open_votes(raw, spec, **options)
                    elapsed += cost
                    if answer is None:
                        answer, extra = choose(*spec)
                        cost += extra
                elif joint and options["ballot"].responses is not None:
                    scores, cost = options["ballot"].consume(self, (spec,))
                    answer = self.winning_action(next(scores), list(spec[2]), cost)
                else:
                    answer, cost = choose(*spec) if direction is None else (direction(), 0)
                if not getattr(self.args, "review_unclear_lamp_direction", False):
                    return answer, cost
                from home_room_selection import review_unclear_direction

                return review_unclear_direction(raw, answer, cost, paired)

            if getattr(self.args, "relation_members", False):
                bound = [row.get("display_name", row["label"]) for row in snapshot["devices"]
                         if row["product_type"] == 3 and row.get("demo_lamp") is True]
                demo_name = bound[0] if len(bound) == 1 else None
                scope_votes = partial(member_votes, opening=opening, **options) if opening or joint else member_votes
                if direction is not None and schedule is not None and schedule.requested and not (opening or joint):
                    schedule.used_members = True
                    if group_scope is not None:
                        scope_votes = group_scope.consume
                return lamp_relation_vote(raw, names, scope_votes, choose_direction, demo_name=demo_name,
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
                    if getattr(args, "record_read_json", False):
                        pair_options["dense_read_json"] = "records"
                    elif getattr(args, "flat_read_json", False):
                        pair_options["dense_read_json"] = "flat"
                    elif getattr(args, "typed_read_json", False):
                        pair_options["dense_read_json"] = "typed"
                    elif getattr(args, "dense_read_json", False):
                        pair_options["dense_read_json"] = True
                    named_models = getattr(self, "named_lamp_models", None)
                    if named_models is not None:
                        from home_named_lamp_review import NamedLampReview

                        if not (purpose_review and self.lamp_task_readouts and getattr(args, "relation_members", False)
                                and getattr(args, "member_adapter", None) and getattr(args, "ground_room_panel", False)):
                            raise ValueError("Named power review requires member, purpose and task models")
                        opening = (getattr(args, "batch_named_open", False)
                                   and getattr(args, "batch_kelvin_roles", False)
                                   and snapshot.get("brightness_request") is not None)
                        joint = getattr(args, "joint_named_power", False)
                        named_review = NamedLampReview(
                            text, room, *named_models,
                            named_members=partial(members, joint=True) if joint else None,
                            opening_members=partial(members, opening=True, joint=joint) if opening else None,
                        )
                        pair_options["named_review"] = named_review
                    if purpose_review and self.channel_readouts is not None:
                        from home_missed_contact_probe import review_missed_channel

                        pair_options["channel_review"] = partial(review_missed_channel, scorer=self)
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
                        direction_pair=group_paired if getattr(args, "batch_group_direction", False) else None,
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
        if schedule is not None:
            schedule.finish()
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
            from home_power_veto import review_power, review_single_pause

            reviewed = review_power(advice, features, self.power_veto, self.utterance_readouts)
            reviewed = review_single_pause(reviewed, features, self.power_veto, room["devices"])
            if self.channel_readouts is not None:
                from home_action_completeness import review_channel_advice

                reviewed = review_channel_advice(reviewed, features, self.channel_readouts)
            if self.lamp_task_readouts is not None:
                from home_action_completeness import review_lamp_advice

                task_views = self.lamp_task_readouts
                if named_review is not None:
                    task_views = named_review.task_views(reviewed, task_views)
                reviewed = review_lamp_advice(reviewed, features, task_views)
                if named_review is not None:
                    reviewed = named_review.check_support(reviewed)
            if lamp_objects is not None:
                from home_lamp_object_guard import review_lamp_object

                reviewed = review_lamp_object(reviewed, text, room["devices"], mentions, lamp_objects,
                                             veto=getattr(self, "lamp_object_veto", None))
            return reviewed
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


def _title_checks(score, text, catalog, turn, reuse_title):
    """Run the unchanged follow-up questions for this post only, with no room or device authority."""
    purpose = score.request_purpose(text, **({"scene_title": True} if reuse_title else {}))
    review = None
    if purpose["purpose"] == "hold":
        review = score.review_scene_name(text, {"revision": catalog["revision"], "scene": catalog["scenes"][0]})
    return {"office_turn": turn, "purpose": purpose, "name_review": review}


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
        # The local server processes requests serially. Any intervening post
        # (including a malformed one) discards the previous speculative score.
        pending = getattr(self.server, "pending_purpose", None)
        self.server.pending_purpose = None
        title_hint = getattr(self.server, "title_hint", None)
        self.server.title_hint = None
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
            transport = {}
            observation = read_observation(messages, transport=transport)
            turn = transport.get("office_turn")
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
            elif "scene_name_review" in observation:
                result = self.server.score.review_scene_name(text, observation["scene_name_review"])
            elif "scene_catalog" in observation:
                result = self.server.score.room_with_scenes(text, observation)
            elif "scene_steps" in observation:
                result = self.server.score.score_scene_steps(text, observation["scene_steps"])
            elif "scenes" in observation:
                options = {}
                if (turn and getattr(self.server, "joint_scene_purpose", False)
                        and not any(s["name"] in text for s in observation["scenes"])):
                    # Never add speculative work to named scenes. This affects
                    # scheduling only. All scene decisions still come from the model.
                    from home_joint_ballot import PurposeBallot

                    options["purpose_ballot"] = PurposeBallot(turn)
                result = self.server.score.registered_scene(text, observation, **options)
                ballot = options.get("purpose_ballot")
                if result["action"] == "delegate" and ballot is not None and ballot.prepared is not None:
                    self.server.pending_purpose = ballot
                # The next standalone purpose frame has no catalog or turn ID.
                # This one-use hint can only select a decoder implementation.
                # Never transfer a score, model decision or device context.
                reuse_title = getattr(getattr(self.server.score, "args", None), "reuse_title_purpose", False)
                if ((reuse_title or transport.get("title_checks"))
                        and result["action"] == "run_scene" and len(observation["scenes"]) == 1
                        and result["scene_id"] == observation["scenes"][0]["id"]
                        and text == observation["scenes"][0]["name"]):
                    if transport.get("title_checks"):
                        checks = _title_checks(self.server.score, text, observation, turn, reuse_title)
                        result = {**result, "title_checks": checks}
                    elif reuse_title:
                        self.server.title_hint = time.monotonic() + 1, hashlib.sha256(text.encode()).digest()
            elif observation.get("request_purpose_only") is True:
                if (title_hint is not None and time.monotonic() < title_hint[0]
                        and hashlib.sha256(text.encode()).digest() == title_hint[1]):
                    result = self.server.score.request_purpose(text, scene_title=True)
                else:
                    result = self.server.score.request_purpose(text)
            elif "devices" in observation:
                options = {}
                if pending is not None and turn == pending.turn and "lamp_kelvin_choices" in observation:
                    options["purpose_ballot"] = pending
                result = self.server.score.observed_room(text, observation, **options)
                if ("purpose_ballot" in options
                        and getattr(getattr(self.server.score, "args", None), "stage_group_purpose", False)):
                    pending.finish(result)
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
    parser.add_argument("--channel-review", nargs=3, type=Path,
                        help="Opt into single-channel review with purpose, last-token and mean-token projections")
    parser.add_argument("--channel-review-sha256", nargs=3, help="Pinned contact review digests in feature order")
    parser.add_argument("--lamp-task-veto", nargs=3, type=Path,
                        help="Abstain on incomplete lamp power proposals using three frozen purpose views")
    parser.add_argument("--lamp-task-veto-sha256", nargs=3, help="Pinned lamp task digests in feature order")
    parser.add_argument("--lamp-object-review", nargs=3, type=Path,
                        help="Review power and backlight objects with context, suffix and boundary projections")
    parser.add_argument("--lamp-object-review-sha256", nargs=3, help="Pinned lamp object digests in feature order")
    parser.add_argument("--lamp-object-veto", nargs=3, type=Path,
                        help="Optional second object review on the same captured lamp request")
    parser.add_argument("--lamp-object-veto-sha256", nargs=3, help="Pinned secondary object digests in feature order")
    parser.add_argument("--named-lamp-review", nargs=10, type=Path,
                        help="Named scope, then three task projections for each of layers 16, 24 and final")
    parser.add_argument("--named-lamp-review-sha256", nargs=10, help="Matching digests in the same order")
    parser.add_argument("--lamp-attribution", nargs=18, type=Path,
                        help="Three layers of speech context views, then their three layers of task views")
    parser.add_argument("--lamp-attribution-sha256", nargs=18, help="Pinned digests in the same order")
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
    parser.add_argument("--scene-context", type=Path, help="Optional scene name context projection for a single entry.")
    parser.add_argument("--scene-context-sha256", help="Pin the matching context projection.")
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
    parser.add_argument("--review-unclear-lamp-direction", action="store_true",
                        help="Use two further model votes on an unclear uniform power direction")
    parser.add_argument("--batch-kelvin-roles", action="store_true",
                        help="Score the two independent Kelvin questions in one model forward.")
    parser.add_argument("--batch-named-open", action="store_true",
                        help="Batch power direction with both confirmations for a named, unlit lamp.")
    parser.add_argument("--joint-named-power", action="store_true",
                        help="Experimentally share unadapted MLPs for named single-lamp votes.")
    parser.add_argument("--joint-group-power", action="store_true",
                        help="Pair previously co-used lamp group questions on repeated inputs, rescoring every vote.")
    parser.add_argument("--reuse-staged-layers", action="store_true",
                        help="Also retain inputs to the 24th and final decoder blocks on exact repeats.")
    parser.add_argument("--reuse-early-layers", action="store_true",
                        help="Reuse intermediate activations on a frozen resident checkpoint (default 60 seconds).")
    parser.add_argument("--reuse-compact-layers", action="store_true",
                        help="Save only the final block input for paired reviews that need no attribution.")
    parser.add_argument("--reuse-layers-for-hour", action="store_true",
                        help="Allow exact activation reuse for one hour after insertion, in memory only.")
    parser.add_argument("--stage-group-purpose", action="store_true",
                        help="Keep a first paired purpose checkpoint only after a matched lamp group result.")
    parser.add_argument("--reuse-scene-titles", action="store_true",
                        help="Reuse decoder activations on identical registered title questions.")
    parser.add_argument("--reuse-title-purpose", action="store_true",
                        help="Include the immediate standalone purpose question for a selected exact title.")
    parser.add_argument("--reuse-title-steps", action="store_true",
                        help="Reuse exact decoder inputs for one or two changed steps of a named scene.")
    parser.add_argument("--reuse-sensor-detail", action="store_true",
                        help="Reuse exact sensor detail decoder inputs in one spare compact slot.")
    parser.add_argument("--reuse-sixteen-entries", action="store_true",
                        help="Fit up to 16 compact activation entries within the existing 96 MiB limit.")
    parser.add_argument("--capture-repeated-layers", action="store_true",
                        help="Collect checkpoints for repeated ordered batches or requests already identified by the group scheduler.")
    parser.add_argument("--reuse-layers-for-eight-hours", action="store_true",
                        help="Allow exact compact activation reuse for eight hours from insertion, in memory only.")
    parser.add_argument("--joint-whole-review", action="store_true",
                        help="Pair an expected full member-list review only after lamp group selection.")
    parser.add_argument("--joint-staged-family", action="store_true",
                        help="On first group requests, pair scope with class and delay family work until requested.")
    parser.add_argument("--joint-group-check", action="store_true",
                        help="Score a repeated family membership check with two earlier default-adapter questions.")
    parser.add_argument("--joint-scene-purpose", action="store_true",
                        help="Pair scene intent and request purpose on correlated office model calls.")
    parser.add_argument("--gb10-pointwise", action="store_true",
                        help="Enable verified GB10 RMSNorm and SiLU products for the resident paired model.")
    parser.add_argument("--gb10-packed-columns", action="store_true",
                        help="Use checked column recurrence and packed inputs for the fixed GB10 graphs")
    parser.add_argument("--gb10-direct-inputs", action="store_true",
                        help="Prepare padded inputs directly in the GB10 graph buffers before replay")
    parser.add_argument("--gb10-long-prefill", action="store_true",
                        help="Capture a checked single-row GB10 graph for 961 to 1024 tokens.")
    parser.add_argument("--gb10-folded-chunks", action="store_true",
                        help="Combine decay and accumulation in verified direct GB10 graphs")
    parser.add_argument("--gb10-row-norms", action="store_true",
                        help="Use the pinned GB10 warp reductions on supported inference rows")
    parser.add_argument("--gb10-causal-conv", action="store_true",
                        help="Fuse checked four-tap depthwise convolution and SiLU on GB10.")
    parser.add_argument("--paired-prefill", action="store_true",
                        help="Opt into fixed-shape office GB10 prefill and paired dense projections.")
    parser.add_argument("--joint-gdn-inputs", action="store_true",
                        help="Share only dense GDN input projections across the two independent ballots.")
    parser.add_argument("--score-room-reads-together", action="store_true",
                        help="Rank all registered read targets in a single V4 target vote after read intent.")
    read_format = parser.add_mutually_exclusive_group()
    read_format.add_argument("--record-read-json", action="store_true",
                             help="Compact read target records and recheck a missing target in the original layout.")
    read_format.add_argument("--flat-read-json", action="store_true",
                             help="Compact flat device rows only in the read-only room target vote.")
    read_format.add_argument("--dense-read-json", action="store_true",
                             help="Remove optional JSON whitespace for the read-only room target vote.")
    read_format.add_argument("--typed-read-json", action="store_true",
                             help="Preserve separators before strings and containers on the read-only vote.")
    parser.add_argument("--review-room-inventory", action="store_true",
                        help="Corroborate a possible inventory read when a V4 purpose vote selects help or hold.")
    parser.add_argument("--reuse-room-prefix", action="store_true",
                        help="Share identical prefixes within a serial room target/action pair")
    args = parser.parse_args()
    if args.reuse_room_prefix and not (args.choice_readout and args.prefill_graph and args.ground_room_panel
                                       and args.score_request_purpose and args.last_token_readout):
        parser.error("Prefix reuse requires serial room selection, prefill graph and choice readout")
    if args.record_read_json and not args.score_room_reads_together:
        parser.error("--record-read-json needs --score-room-reads-together")
    if args.flat_read_json and not args.score_room_reads_together:
        parser.error("--flat-read-json needs --score-room-reads-together")
    if args.dense_read_json and not args.score_room_reads_together:
        parser.error("--dense-read-json needs --score-room-reads-together")
    if args.typed_read_json and not args.score_room_reads_together:
        parser.error("--typed-read-json needs --score-room-reads-together")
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
    if args.review_unclear_lamp_direction and not (args.batch_group_direction and args.relation_members
                                                  and args.utterance_veto and args.ground_room_panel
                                                  and args.score_request_purpose):
        parser.error("Direction review requires batched group direction, attribution, grounding and purpose")
    if args.batch_kelvin_roles and not args.ground_room_kelvin:
        parser.error("--batch-kelvin-roles requires --ground-room-kelvin")
    if args.batch_named_open and not (args.batch_kelvin_roles and args.named_lamp_review):
        parser.error("--batch-named-open requires --batch-kelvin-roles and --named-lamp-review")
    if args.joint_named_power and not (args.batch_named_open and args.relation_members and not args.defer_lamp_reference):
        parser.error("--joint-named-power requires named opening and full relation ballots")
    if args.stage_group_purpose and not (
            args.joint_group_power and args.joint_scene_purpose and args.capture_repeated_layers):
        parser.error("Group purpose staging requires joint group power, scene purpose and repeated capture")
    if args.reuse_scene_titles and not args.reuse_compact_layers:
        parser.error("--reuse-scene-titles requires --reuse-compact-layers")
    if args.reuse_title_purpose and not (args.reuse_scene_titles and args.purpose_adapter):
        parser.error("--reuse-title-purpose requires title reuse and a purpose adapter")
    if args.reuse_title_steps and not args.reuse_scene_titles:
        parser.error("--reuse-title-steps requires --reuse-scene-titles")
    if args.reuse_sensor_detail and not args.reuse_compact_layers:
        parser.error("--reuse-sensor-detail requires --reuse-compact-layers")
    if args.reuse_sixteen_entries and not args.reuse_compact_layers:
        parser.error("--reuse-sixteen-entries requires --reuse-compact-layers")
    if args.capture_repeated_layers and not args.reuse_early_layers:
        parser.error("Repeat admission requires early layer reuse")
    if args.reuse_layers_for_eight_hours and (not args.reuse_compact_layers or args.reuse_layers_for_hour):
        parser.error("Eight-hour reuse requires --reuse-compact-layers and excludes --reuse-layers-for-hour")
    if (args.reuse_compact_layers or args.reuse_layers_for_hour) and not args.reuse_staged_layers:
        parser.error("Compact or extended activation reuse requires --reuse-staged-layers")
    if args.reuse_staged_layers and not args.reuse_early_layers:
        parser.error("--reuse-staged-layers requires --reuse-early-layers")
    if args.reuse_early_layers and not args.joint_group_check:
        parser.error("--reuse-early-layers requires the pinned joint group check profile")
    if args.joint_whole_review and not args.joint_staged_family:
        parser.error("--joint-whole-review requires --joint-staged-family")
    if args.joint_staged_family and not args.joint_group_check:
        parser.error("--joint-staged-family requires --joint-group-check")
    if args.joint_group_check and not (args.joint_group_power and args.gb10_packed_columns):
        parser.error("--joint-group-check requires joint group power and packed GB10 scoring")
    if args.joint_group_power and not (args.joint_named_power and args.batch_group_direction and args.paired_prefill):
        parser.error("--joint-group-power requires paired prefill, joint named power and batched group direction")
    if args.joint_scene_purpose and not (args.joint_named_power and args.named_lamp_review and args.power_veto
                                         and args.scene_intent_adapter and args.purpose_adapter):
        parser.error("--joint-scene-purpose requires both adapters and complete named lamp review")
    if args.gb10_pointwise and not args.paired_prefill:
        parser.error("--gb10-pointwise requires --paired-prefill")
    if args.gb10_row_norms and not args.gb10_pointwise:
        parser.error("--gb10-row-norms requires --gb10-pointwise")
    if args.gb10_causal_conv and not args.gb10_pointwise:
        parser.error("--gb10-causal-conv requires --gb10-pointwise")
    if args.gb10_packed_columns and not (args.gb10_causal_conv and args.gb10_row_norms):
        parser.error("--gb10-packed-columns requires --gb10-causal-conv and --gb10-row-norms")
    if args.gb10_direct_inputs and not args.gb10_packed_columns:
        parser.error("--gb10-direct-inputs requires --gb10-packed-columns")
    if args.gb10_long_prefill and not args.gb10_folded_chunks:
        parser.error("--gb10-long-prefill requires --gb10-folded-chunks")
    if args.gb10_folded_chunks and not args.gb10_direct_inputs:
        parser.error("--gb10-folded-chunks requires --gb10-direct-inputs")
    if args.paired_prefill and not (args.joint_gdn_inputs and args.prefill_graph and args.idle_seconds == 0):
        parser.error("--paired-prefill requires resident joint GDN and prefill graph scoring")
    if args.joint_gdn_inputs and not args.joint_scene_purpose:
        parser.error("--joint-gdn-inputs requires paired scene and named lamp scoring")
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
        server.joint_scene_purpose = args.joint_scene_purpose
        server.pending_purpose = None
        server.timeout = 5
        while True:
            server.handle_request()
            score.release_if_idle()
            if getattr(server, "title_hint", None) is not None and (
                    score.engine is None or time.monotonic() >= server.title_hint[0]):
                server.title_hint = None
            if server.pending_purpose is not None and (
                    score.engine is None or time.monotonic() >= server.pending_purpose.deadline):
                server.pending_purpose = None


if __name__ == "__main__":
    main()
