"""Opt-in middleware for one authenticated dashboard conversation."""

import asyncio
import hashlib
import http.client
import json
import logging
import os
import re
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.constants import TAG_NOSTREAM
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware
from openai import APIError, BadRequestError

LOCAL_HOSTS = {"127.0.0.1", "localhost", "host.docker.internal"}
DEMO_OPEN_REQUESTS = {"打开办公室演示灯", "打开办公室的演示灯"}
DEMO_RESTORE = "恢复办公室演示灯"
# Machine commands produced after the model selects an operation must match the field protocol.
CHANNEL_COMMAND = re.compile(
    r"(?:请)?(闭合|断开)办公室(?:的)?((双路继电器|开关面板)([1-9][0-9]?))(?:的)?第([1-6])路(?:的)?(?:触点|接点)?[。！!]?"
)


def device_readback(rows, query, when):
    _, label, channel, action = query
    matches = [row for row in rows if row.get("label") == label]
    if len(matches) != 1 or matches[0].get("online") is not True:
        return "未取得该登记设备的唯一在线读数。"
    state = matches[0]["state"]
    if action == "read_lux":
        value = state.get("illuminance_lux")
        if type(value) not in (int, float) or not 0 <= value <= 65536:
            return "该设备尚无有效的照度读数。"
        reading = f"照度 {value:g} lx"
    elif action == "read_backlight":
        value = state.get("backlight_on")
        if type(value) is not bool:
            return f"{label} 尚无有效的背光读数。"
        reading = "背光已开启" if value else "背光已关闭"
    elif action == "read_motion":
        value = state.get("motion_detected")
        if type(value) is not bool:
            return "该设备尚无有效的移动检测读数。"
        reading = "检测到移动" if value else "未检测到移动"
    else:
        channels = state.get("channel_power")
        value = channels.get(channel) if isinstance(channels, dict) else None
        if type(value) is not bool:
            return f"{label} 没有返回第 {channel} 路的有效开关状态。"
        reading = f"第 {channel} 路的开关读数为" + ("开" if value else "关")
    return f"{label} · {reading}。网关读取时间为北京时间 {when}。"


def read_status(
    policy, *, all_devices=False, curtain_observation=False, lamp_observation=False, query=None, channel=None,
    named_lamp=None, room=False, room_properties=False, single_room=False,
):
    binding = policy.get("status")
    if not binding:
        return "现场只读查询尚未接通，当前灯态未知。"
    host = binding["host"]
    if host not in LOCAL_HOSTS:
        raise ValueError("status bridge must be local to this web host")
    nonce = uuid.uuid4().hex
    body = {"actor": policy["actor"], "thread": policy["thread"], "request_id": nonce}
    conn = http.client.HTTPConnection(host, binding["port"], timeout=25)
    connected = False
    try:
        conn.connect()
        connected = True
        room_path = "/room-property-observation" if room_properties else "/room-observation"
        conn.request(
            "POST",
            room_path if room else ("/named-lamps" if named_lamp is not None else ("/site-observations" if all_devices else "/lamp-status")),
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + binding["service_key"], "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        limit = 65536 if room or all_devices or named_lamp is not None else 4096
        raw = response.read(limit + 1)
        if response.status == 403:
            if room:
                return "现场服务未接受当前员工会话的房间读取授权，无法取得已登记设备及状态。"
            return "现场查询服务未接受本次会话的查询授权，当前灯态未知。"
        if room and response.status == 404:
            if room_properties:
                # Earlier field services support only the base room snapshot under the same employee read grant.
                return read_status(policy, room=True)
            return "现场服务未提供房间读取接口，无法向住宅模型提供设备清单。"
        if response.status == 503:
            return "现场服务未取得绑定灯具的有效读数，当前灯态未知。"
        if response.status != 200:
            return f"现场查询服务返回 HTTP {response.status}，当前灯态未知。"
        if len(raw) > limit:
            raise ValueError("oversized observation")
        receipt = json.loads(raw)
        if receipt["request_id"] != nonce:
            raise ValueError("unmatched observation")
        sampled = datetime.fromisoformat(receipt["observed_at"])
        if sampled.tzinfo is None:
            raise ValueError("ambiguous observation time")
        when = sampled.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
        if room:
            rows = receipt["devices"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= 13 or any(not isinstance(r, dict) for r in rows):
                raise ValueError("invalid room receipt")
            allowed = {
                3: {"power", "brightness_percent", "color_temperature_kelvin"},
                6: {"position_percent", "target_position_percent", "travel_calibrated", "fully_open_at_percent"},
                7: {"channel_power", "backlight_on"}, 13: {"channel_power", "backlight_on"},
                138: {"motion_detected", "illuminance_lux", "occupancy"},
            }
            labels = set()
            for row in rows:
                required = {"label", "product_type", "online", "state"}
                if (not required <= row.keys() <= required | {"display_name", "demo_lamp"}
                        or not isinstance(row["label"], str) or not 1 <= len(row["label"]) <= 50
                        or row["label"] in labels or type(row["product_type"]) is not int
                        or not isinstance(row["state"], dict) or row["state"].keys() - allowed[row["product_type"]]):
                    raise ValueError("unexpected room observation data")
                if (row["online"] is not None and type(row["online"]) is not bool
                        or "demo_lamp" in row and (row["demo_lamp"] is not True or row["product_type"] != 3)
                        or any(not isinstance(row[k], str) or not 1 <= len(row[k]) <= 50
                               or not row[k].isprintable() or row[k].strip() != row[k]
                               for k in ("label", "display_name") if k in row)):
                    raise ValueError("invalid room device metadata")
                for key, value in row["state"].items():
                    if key == "channel_power":
                        if not isinstance(value, dict) or any(
                            k not in {"1", "2", "3", "4", "5", "6"} or (v is not None and type(v) is not bool)
                            for k, v in value.items()
                        ):
                            raise ValueError("invalid channel values")
                    elif key == "backlight_on" and value is not None and type(value) is not bool:
                        raise ValueError("invalid backlight state")
                    elif value is not None and type(value) not in (int, float, bool):
                        raise ValueError("invalid property value")
                labels.add(row["label"])
            if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                return "整房间读数已过期，请重新查询。"
            result = {"devices": rows, "observed_at": receipt["observed_at"]}
            if "lamp_bindings" in receipt:
                bindings = receipt["lamp_bindings"]
                if not isinstance(bindings, dict) or len(bindings) > len(rows):
                    raise ValueError("invalid lamp bindings")
                for name, binding in bindings.items():
                    if (sum(r["product_type"] == 3 and r.get("display_name") == name for r in rows) != 1
                            or not isinstance(binding, dict) or type(binding.get("bound")) is not bool
                            or binding.keys() - {"bound", "target_handle"}
                            or ("target_handle" in binding and (binding["bound"] is not True
                                or not isinstance(binding["target_handle"], str)
                                or not re.fullmatch("[0-9a-f]{64}", binding["target_handle"])))):
                        raise ValueError("inconsistent room lamp binding")
                result["lamp_bindings"] = bindings
            return result
        if named_lamp is not None:
            rows = receipt["lamps"]
            if not isinstance(rows, list) or len(rows) > 64:
                raise ValueError("Invalid named lamp observation")
            matches = [r for r in rows if r["name"] == named_lamp]
            if len(matches) != 1:
                return "未在现场查询清单中找到名称唯一的这盏灯。"
            row = matches[0]
            if (not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30
                or row["online"] is not True or type(row["power"]) is not bool or type(row["bound"]) is not bool):
                return "未取得这盏灯当前有效的在线开关读数。"
            return row
        if all_devices:
            rows = receipt["devices"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
                raise ValueError("invalid inventory")
            if channel is not None:
                if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                    return "通道读数已过期，请重新查询。"
                label, number = channel
                matches = [row for row in rows if row["label"] == label]
                if len(matches) != 1 or matches[0]["online"] is not True:
                    return "未取得该登记设备的唯一在线读数。"
                state = matches[0]["state"]
                powers = state.get("channel_power") if isinstance(state, dict) else None
                value = powers.get(number) if isinstance(powers, dict) else None
                if type(value) is not bool:
                    return f"{label} 没有返回第 {number} 路的有效触点读数。"
                return value
            if query is not None:
                if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                    return "设备读数已过期，请重新查询。"
                if not all(isinstance(row, dict) and isinstance(row.get("state"), dict) for row in rows):
                    raise ValueError("invalid device observation")
                return device_readback(rows, query, when)
            if curtain_observation:
                if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                    return "窗帘读数已过期，请重新查询。"
                curtains = [row for row in rows if "position_percent" in row["state"]]
                if len(curtains) != 1 or curtains[0]["online"] is not True:
                    return "当前读数无法确定一台在线窗帘。"
                state = curtains[0]["state"]
                cp, tp, calibrated = (
                    state.get("position_percent"),
                    state.get("target_position_percent"),
                    state.get("travel_calibrated"),
                )
                if type(calibrated) is not bool or any(
                    type(v) is not int or not 0 <= v <= 100 for v in (cp, tp)
                ):
                    return "网关未返回有效的窗帘行程和位置。"
                return {"online": True, "position": cp, "target": tp, "calibrated": calibrated}
            lines = []
            for row in rows:
                if not isinstance(row["label"], str) or not isinstance(row["state"], dict):
                    raise ValueError("invalid device observation")
                name = row["label"]
                if row["online"] is True:
                    state = json.dumps(row["state"], ensure_ascii=False, allow_nan=False)
                else:
                    state = "离线" if row["online"] is False else "在线状态未知"
                lines.append(f"{name}　{state}")
            return f"网关于北京时间 {when} 读取了 {len(rows)} 台设备。\n\n" + "\n\n".join(lines)
        if type(receipt["online"]) is not bool:
            raise ValueError("invalid lamp observation")
        if single_room:
            if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                return "演示灯读数已过期。"
            power = receipt.get("power")
            if power is not None and type(power) is not bool:
                raise ValueError("invalid bound lamp power")
            return {"observed_at": receipt["observed_at"], "devices": [
                {"label": "演示灯", "product_type": 3, "online": receipt["online"], "demo_lamp": True,
                 "state": {"power": power}}]}
        if lamp_observation:
            age = (datetime.now(timezone.utc) - sampled).total_seconds()
            if receipt["online"] is not True or type(receipt.get("power")) is not bool or not -5 <= age <= 30:
                return "未取得绑定演示灯的当前在线开关读数。"
            return {"online": True, "power": receipt["power"]}
        if not receipt["online"]:
            state = "离线，当前开关状态未知"
        elif type(receipt["power"]) is bool:
            state = "在线，已开启" if receipt["power"] else "在线，已关闭"
        else:
            state = "在线，开关状态未知"
        return f"办公室演示灯{state}。网关读取时间为北京时间 {when}。"
    except socket.gaierror:
        return "网页服务未能解析只读通道的主机名，当前灯态未知。"
    except TimeoutError:
        if connected:
            return "现场查询回执超时，当前灯态未知。"
        return "网页服务连接只读通道超时，当前灯态未知。"
    except ConnectionRefusedError:
        return "网页服务连接只读通道时被拒绝，当前灯态未知。"
    except OSError:
        return "网页与现场查询服务的网络连接中断，当前灯态未知。"
    except (http.client.HTTPException, ValueError, KeyError, TypeError, OverflowError):
        return "现场查询回执未通过校验，当前灯态未知。"
    finally:
        conn.close()


def last_restore_ref(messages, target_handle=None):
    for previous in reversed(messages):
        if not isinstance(previous, AIMessage):
            continue
        ref = previous.additional_kwargs.get("office_lamp_restore_ref")
        if ref and previous.additional_kwargs.get("office_lamp_target") != target_handle:
            continue
        if not ref and isinstance(previous.content, str):
            # Transcript reloads may retain only the rendered assistant text.
            label, sep, payload = previous.content.partition("\n\n")
            match = re.fullmatch(
                r"(?:本次网关读数为关。DGX 动作 turn_on，推理 [0-9]+ 毫秒。)?"
                r"([\w -]{1,50}) · 网关已读回开启(?:，开灯指令已有网关确认|，开灯指令未获网关确认)?", label
            )
            if sep and match:
                try:
                    saved = json.loads(payload.partition("\n\n色温步骤\n")[0])
                except ValueError:
                    continue
                if (
                    isinstance(saved, dict) and saved.get("status") == "applied"
                    and saved.get("target_handle") == target_handle
                    and (match[1] == "模拟设备" and saved.get("environment") == "fixture"
                         or saved.get("environment") == "office" and match[1] in ("办公室演示灯", saved.get("lamp_name")))
                    and saved.get("power_after") is True
                    and (saved.get("executed") is True or (
                        "executed" in saved and saved["executed"] is None
                        and saved.get("gateway_ack") is not True and label.endswith("开灯指令未获网关确认")
                    ))
                ):
                    ref = saved.get("restore_ref")
        if isinstance(ref, str) and 0 < len(ref) <= 200:
            return ref
    return None


def registered_model(request, policy):
    model = getattr(request, "model", None)
    name = getattr(model, "model_name", "") or ""
    if name.rsplit("/", 1)[-1] != "home-decision-9b":
        return False
    base = str(getattr(model, "openai_api_base", "") or "")
    if "model_endpoint_sha256" in policy:
        digest = policy["model_endpoint_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return False
        # Match the content-addressed receipt from probe_office_model.register_endpoint.
        # Use the SDK clients that perform the sync and async network requests.
        for client in (getattr(model, "root_client", None), getattr(model, "root_async_client", None)):
            actual = str(getattr(client, "base_url", "")).removesuffix("/")
            key = getattr(client, "api_key", None)
            if actual != base.removesuffix("/") or not re.fullmatch(r"https://[a-z0-9.-]+(?::[0-9]+)?/v1", actual):
                return False
            if not isinstance(key, str) or not re.fullmatch(r"[!-~]{32,512}", key):
                return False
            record = {
                "origin": actual.removesuffix("/v1"),
                "model_key_sha256": hashlib.sha256(key.encode("ascii")).hexdigest(),
            }
            if hashlib.sha256(json.dumps(record, sort_keys=True).encode("ascii")).hexdigest() != digest:
                return False
        return True
    try:
        origin = urlsplit(base)
        port = origin.port
    except ValueError:
        return False
    return (
        origin.hostname in LOCAL_HOSTS
        and port == 18769
        and origin.scheme == "http" and origin.path.rstrip("/") == "/v1"
        and not (origin.username or origin.password or origin.query or origin.fragment)
    )


def score_advice(request, frame, text):
    """Keep intermediate decisions out of the employee-facing message stream."""
    return request.model.invoke(
        [SystemMessage(content=frame), HumanMessage(content=text)],
        config={"tags": [TAG_NOSTREAM]},
    )


def channel_advice(request, policy, text, command, message, *, closed=None, user_text=None):
    verb, label, device, index, number = command.groups()
    if device == "双路继电器" and int(number) > 2:
        return "双路继电器只支持第 1 或第 2 路。"
    if closed is None:
        closed = read_status(policy, all_devices=True, channel=(label, number))
    if type(closed) is not bool:
        return closed
    if not registered_model(request, policy):
        return "当前会话未连接登记的 DGX 住宅模型。"
    observed = {
        "device_kind": "relay_channel" if device == "双路继电器" else "panel_channel",
        "device_index": int(index), "channel": int(number), "online": True, "contact_closed": closed,
    }
    frame = "residential.channel.observation.v1\n" + json.dumps(observed)
    try:
        response = score_advice(request, frame, text if user_text is None else user_text)
        result = json.loads(response.text)
        if (
            not isinstance(result, dict) or result.get("mode") != "advice"
            or result.get("model") != "home-decision-9b" or result.get("executed") is not False
            or any(type(result.get(k)) is not type(v) or result[k] != v for k, v in observed.items())
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0
        ):
            raise ValueError("Channel receipt mismatch")
    except (APIError, OSError, ValueError, AttributeError, TypeError):
        return "未取得与本次通道读数匹配的 DGX 评分。"
    requested = verb == "闭合"
    expected = "keep" if closed == requested else ("close_contact" if requested else "open_contact")
    before = "闭合" if closed else "断开"
    prefix = f"{label}第 {number} 路当前{before}。"
    if result.get("model_action") != expected:
        return prefix + "DGX 建议与原话或当前状态不一致，未发令。"
    if policy.get("channel_control") is True:
        return request_channel_change(policy, message, text, label, int(number), requested, result)
    decision = "保持" if expected == "keep" else verb
    return prefix + f"DGX 建议{decision}，推理 {result['inference_ms']} 毫秒。通道操作仅供预览，未向网关发令。"


def request_channel_change(policy, message, text, label, number, goal, advice):
    from .lamp_score_receipt import CHANNEL, policy_context, sign, verify_channel

    if policy.get("host") not in LOCAL_HOSTS:
        return "现场控制入口地址不符合登记。"
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
    try:
        context = policy_context(**body, policy_digest=policy["channel_policy_sha256"])
        key = policy["channel_web_score_key_file"]
        body["advice"] = verify_channel(key, sign(key, advice, context, CHANNEL), context)
    except (OSError, ValueError, KeyError, TypeError):
        return "未取得此通道的有效签名评分。"
    conn = http.client.HTTPConnection(policy["host"], policy["port"], timeout=10)
    try:
        try:
            conn.connect()
        except OSError:
            return "现场控制通道未连通，本条通道指令未发送。"
        conn.sock.settimeout(90)
        conn.request(
            "POST",
            "/channel-turn",
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status == 403:
            return f"{label}第 {number} 路没有本次操作的有效现场授权。"
        raw = response.read(4097)
        if response.status != 200 or len(raw) > 4096:
            raise ValueError("Unavailable field receipt")
        receipt = json.loads(raw)
        if (
            not isinstance(receipt, dict)
            or receipt.get("environment") not in ("office", "fixture")
            or receipt.get("message") != message
            or receipt.get("label") != label
            or type(receipt.get("channel")) is not int
            or receipt["channel"] != number
            or receipt.get("requested_closed") is not goal
        ):
            raise ValueError("Contact receipt mismatch")
        status = receipt["status"]
        if status == "contact_observed":
            ack = receipt.get("gateway_ack")
            if (
                receipt.get("other_contacts_unchanged") is not True
                or receipt.get("contact_after") is not goal
                or receipt.get("contact_before") is not (not goal)
                or receipt.get("model_action") != ("close_contact" if goal else "open_contact")
                or (ack is not None and type(ack) is not bool)
                or receipt["executed"] is not (True if ack is True else None)
            ):
                raise ValueError("Incomplete contact readback")
            state = "闭合" if goal else "断开"
            summary = f"网关读回触点已{state}，同一设备的其他触点与操作前一致。" + (
                "网关已确认本条指令。" if ack is True else "本条指令的网关确认尚未取得。"
            )
        elif status == "already_at_state":
            if (
                receipt.get("executed") is not False
                or receipt.get("contact_before") is not goal
                or receipt.get("contact_after") is not goal
                or receipt.get("model_action") != "keep"
            ):
                raise ValueError("Invalid unchanged-state receipt")
            summary = "现场读数已经符合请求，本次未发令。"
        else:
            summary = {
                "action_held": "模型建议与实际通道状态不符。",
                "state_changed": "通道状态在评分后已变化。",
                "observation_failed": "现场未能核实该设备全部触点。",
                "verification_failed": "发送前的现场核对未通过。",
                "approval_expired": "此项现场授权已失效。",
                "previous_turn_unresolved": "该设备上一次通道写入仍待核对。",
                "pending_reconciliation": "通道写入尚待核对。请先查看现场读数和回执。",
            }[status]
        site = "模拟网关" if receipt["environment"] == "fixture" else "办公室"
        return f"{site}{label}第 {number} 路 · " + summary + "\n\n" + json.dumps(receipt, ensure_ascii=False)
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        return "尚未取得可核对的通道回执。请先查状态及现场账本。"
    finally:
        conn.close()


def web_lamp_score(request, policy, message, text, named=None, *, user_text=None):
    from .lamp_score_receipt import LAMP, NAMED_LAMP, lamp_context, sign

    if not registered_model(request, policy):
        return "当前会话未连接登记的 DGX 住宅模型。"
    observation = ({"online": True, "power": named["power"], "lamp_name": named["name"]}
                   if named is not None else read_status(policy, lamp_observation=True))
    if not isinstance(observation, dict):
        return observation
    frame = "residential.lamp.observation.v1\n" + json.dumps(observation)
    try:
        response = score_advice(request, frame, text if user_text is None else user_text)
        advice = json.loads(response.text)
        if (
            not isinstance(advice, dict)
            or set(advice) != ({"mode", "model", "power_before", "model_action", "executed", "inference_ms"}
                               | ({"lamp_name"} if named is not None else set()))
            or (named is not None and advice["lamp_name"] != named["name"])
            or advice["mode"] != "advice" or advice["executed"] is not False
            or advice["model"] != "home-decision-9b" or advice["power_before"] is not observation["power"]
            or type(advice["inference_ms"]) is not int or advice["inference_ms"] < 0
            or not isinstance(advice["model_action"], str)
        ):
            raise ValueError("Invalid model response")
        context = lamp_context(policy["actor"], policy["thread"], message, text,
                               named.get("target_handle") if named else None, user_text=user_text)
        return sign(policy["web_score_key_file"], advice, context, NAMED_LAMP if named is not None else LAMP)
    except (APIError, OSError, ValueError, KeyError, TypeError):
        return "本次未取得可核对的 DGX 开灯决策回执。"


def chat_reply(content):
    return ModelResponse(result=[AIMessage(content=content)])


def move_curtain(policy, message, row, position, decision):
    from .lamp_score_receipt import CURTAIN, curtain_context, sign, verify_curtain

    before = row["state"]["position_percent"]
    if type(before) is not int or not 0 <= before <= 100:
        return chat_reply("尚未取得这台窗帘的有效位置。")
    wire = f"把办公室窗帘调到{position}%"
    if not policy.get("curtain_web_score_key_file"):
        return chat_reply("当前员工会话尚未配置窗帘写入所需的评分签名。")
    key = policy["curtain_web_score_key_file"]
    context = curtain_context(policy["actor"], policy["thread"], message, wire, policy["curtain_policy_sha256"])
    # The field protocol uses set_position for calibrated open/close endpoints as well.
    advice = dict(mode=decision["mode"], model=decision["model"], executed=decision["executed"],
                  model_action="set_position", position_before=before, proposed_position=position,
                  inference_ms=decision["inference_ms"])
    signed = verify_curtain(key, sign(key, advice, context, CURTAIN), context)
    return request_curtain_position(policy, message, wire, position, signed)


def request_property(policy, message, text, rows, row, decision, *, prepare_kelvin=False, prepared_advice=None):
    from .lamp_score_receipt import PROPERTY, policy_context, property_command, sign, verify_property

    command = property_command(text)
    if command is None:
        return None
    name, prop, goal = command
    kind = row["product_type"]
    eligible = (7, 13) if prop == "backlight_on" else (3,)
    matches = [r for r in rows if r["product_type"] in eligible and
               (r["label"] if prop == "backlight_on" else r.get("display_name")) == name]
    if len(matches) != 1 or matches[0] is not row or row["online"] is not True:
        return "设备名称与模型选中的在线设备不匹配。"
    if kind == 3 and row["state"].get("power") is not True and not prepare_kelvin and prepared_advice is None:
        return "请先打开这盏灯，再设置亮度或色温。"
    if policy.get("host") not in LOCAL_HOSTS:
        return "现场属性服务地址与登记不符。"
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
    before = row["state"].get(prop)
    advice = dict(mode="advice", model="home-decision-9b", executed=False, model_action=decision["action"],
                  inference_ms=decision["inference_ms"], target=row["label"], name=name,
                  property=prop, before=before, goal=goal)
    try:
        key = policy["property_web_score_key_file"]
        ctx = policy_context(**body, policy_digest=policy["property_policy_sha256"])
        signed = prepared_advice if prepared_advice is not None else sign(key, advice, ctx, PROPERTY)
        body["advice"] = verify_property(key, signed, ctx, text)
    except (KeyError, OSError, ValueError, TypeError):
        return "属性读数、DGX 建议与登记的目标值未能同时核实。"
    conn = http.client.HTTPConnection(policy["host"], policy["port"], timeout=45)
    try:
        path = "/property-prepare-kelvin" if prepare_kelvin else "/property-turn"
        conn.request("POST", path, json.dumps(body).encode(), {
            "Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status == 403:
            if prepare_kelvin:
                return "现场未接受色温准备请求，请核对该灯和目标值的有效登记及现场服务版本。"
            return "该员工会话尚无此设备属性或目标值的有效登记。"
        raw = reply.read(4097)
        if reply.status != 200 or len(raw) > 4096:
            raise ValueError("No field receipt")
        result = json.loads(raw)
        expected = {"message": message, "label": row["label"], "property": prop,
                    "requested_value": goal, "model_action": decision["action"]}
        if (result.get("environment") not in ("office", "fixture") or
                any(type(result.get(k)) is not type(v) or result[k] != v for k, v in expected.items())):
            raise ValueError("Different property transaction")
        if prepare_kelvin:
            if result["status"] == "already_prepared":
                return "现场已登记过同一条组合请求，请查看原回执和当前灯态。"
            initial = result.get("initial")
            if (result["status"] != "prepared" or result.get("executed") is not False
                    or not isinstance(initial, dict) or type(initial.get("p")) is not bool
                    or initial["p"] is not row["state"].get("power")
                    or type(initial.get("ct")) is not int or initial["ct"] != before
                    or type(initial.get("l")) is not int or initial["l"] != row["state"].get("brightness_percent")):
                return "准备期间灯态有变化，请重新查询该灯。"
            return initial, body["advice"]
        if result["status"] == "property_observed":
            if (result.get("executed") is not True or result.get("gateway_ack") is not True
                    or result.get("other_properties_unchanged") is not True
                    or any(type(result.get(k)) is not type(v) or result[k] != v for k, v in
                           (("property_before", before), ("property_after", goal)))):
                raise ValueError("No confirmed and isolated change")
            summary = "网关已确认，属性读回目标值，同一设备其余核对项保持原值。"
        elif result["status"] == "already_at_state" and result.get("executed") is False:
            if (decision["action"] != "keep" or
                    any(type(result.get(k)) is not type(goal) or result[k] != goal
                        for k in ("property_before", "property_after"))):
                raise ValueError("No unchanged state receipt")
            summary = "设备属性已经处于目标值。"
        else:
            return "现场未确认属性切换，请先核对网关读数和该笔回执。" + str(result["status"])
        site = "办公室" if result["environment"] == "office" else "模拟网关"
        return f"{site}{name} · {summary}\n\n" + json.dumps(result, ensure_ascii=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        if prepare_kelvin:
            return "尚未取得色温准备回执，开灯和色温设置均停在准备阶段。"
        return "本次网页请求尚无可核对的属性回执，请先查看现场状态与账本。"
    finally:
        conn.close()


def open_with_kelvin(request, policy, message, text, rows, row, decision, history, name, *, user_text):
    from .lamp_score_receipt import named_command

    if policy.get("property_control") is not True:
        return chat_reply("当前员工会话尚未启用灯具色温控制。这条组合请求停在预览。")
    opening = "打开办公室" + name
    demo = opening in DEMO_OPEN_REQUESTS
    if row["state"].get("power") is False:
        if demo:
            can_open = (policy.get("room_lamp_control") is True and row.get("demo_lamp") is True
                        and sum(r.get("demo_lamp") is True for r in rows) == 1)
        else:
            can_open = policy.get("room_named_lamp_control") is True and named_command(opening) == (name, True)
        if not can_open or not policy.get("web_score_key_file"):
            return chat_reply("当前员工会话未启用这盏灯的开灯权限，组合请求已停止。")
    prepared = request_property(policy, message, text, rows, row, decision, prepare_kelvin=True)
    if not isinstance(prepared, tuple):
        return chat_reply(prepared)
    initial, signed = prepared
    power_reply = None
    if not initial["p"]:
        power_reply = request_lamp(request, policy, message, history, opening, recheck_open=True, user_text=user_text)
        reply = power_reply.result[0]
        try:
            native = json.loads(reply.content.rsplit("\n\n", 1)[-1])
        except (ValueError, TypeError):
            native = {}
        if (not isinstance(native, dict) or reply.additional_kwargs.get("office_lamp_restore_ref") != message
                or native.get("status") != "applied" or native.get("gateway_ack") is not True
                or native.get("executed") is not True or native.get("power_after") is not True):
            return ModelResponse(result=[reply.model_copy(update={"content": reply.content + "\n\n色温步骤\n尚未提交。"})])
    setting = request_property(policy, message, text, rows, row, decision, prepared_advice=signed)
    baseline = initial["ct"]
    if power_reply is None:
        return chat_reply(f"{name}原已开启，原色温为{baseline}K。\n{setting}")
    reply = power_reply.result[0]
    restore = DEMO_RESTORE if demo else "关闭办公室" + name
    summary = (f"{reply.content}\n\n色温步骤\n{setting}\n恢复时先查询色温，如有变化可发送"
               f"「把{name}的色温调到{baseline}K」。核实色温恢复后，"
               f"再在本对话发送「{restore}」引用本次开灯回执。")
    return ModelResponse(result=[reply.model_copy(update={"content": summary})])


def preceding_batch(db, batch, policy, history):
    if len(history) >= 2 and isinstance(history[-1], AIMessage) and isinstance(history[-2], HumanMessage):
        return batch.reviewed_code(db, policy, history[-2].id, history[-1].content)
    return None


def named_restore_ref(history, db, batch, policy, name, handle):
    # Find the newest single or group opening in conversation order. Group
    # receipts live in the employee's ledger even when chat is reloaded.
    for index in range(len(history) - 1, -1, -1):
        turn = history[index]
        if isinstance(turn, HumanMessage) and turn.id:
            code = batch.confirmed_code(db, policy, turn.id)
            if not code and index + 1 < len(history):
                # Older deployments persisted child receipts but not the confirmation message ID.
                reply = history[index + 1]
                if (isinstance(reply, AIMessage) and isinstance(reply.content, str)
                        and reply.content.startswith("批量操作回执\n")):
                    codes = re.findall(r"(?<![a-fA-F0-9])[a-f0-9]{16}(?![a-fA-F0-9])", turn.content) if isinstance(turn.content, str) else []
                    code = codes[0] if len(codes) == 1 else preceding_batch(db, batch, policy, history[:index])
            if code:
                item = batch.latest_item(db, policy, name, handle, code)
                if item:
                    return item.get("restore_ref") if item["status"] == "applied" else None
        ref = last_restore_ref([turn], handle)
        if ref:
            return ref
    item = batch.latest_item(db, policy, name, handle)
    return item.get("restore_ref") if item and item["status"] == "applied" else None


def room_sample_current(snapshot):
    observed = datetime.fromisoformat(snapshot["observed_at"])
    return -5 <= (datetime.now(timezone.utc) - observed).total_seconds() <= 30


def execute_room_batch(request, policy, code, history, confirmation):
    from contextlib import closing
    from . import room_batch as batch
    from .lamp_score_receipt import named_command

    with closing(batch.database()) as db:
        plan = batch.claim(db, policy, code, confirmation)
        if plan is None:
            return chat_reply("这份批量指令已处理、已过期或属于另一会话。请核对原回执。")
        snapshot = read_status(policy, room=True)
        if not isinstance(snapshot, dict):
            batch.finish(db, code, "held")
            return chat_reply("确认时未取得新的房间读数，整批未发送。")
        targets = plan["members"]
        labels = list(dict.fromkeys(m["label"] for m in targets))
        try:
            refreshed = batch.members({**plan, "members": labels}, snapshot, policy)
            if refreshed != targets:
                raise ValueError("Group membership changed")
            lights = plan["action"] in ("turn_on", "turn_off")
            goal = plan["action"] in ("turn_on", "close_contact")
            current = {r["label"]: r for r in snapshot["devices"]}
            steps = []
            for item in targets:
                row = current[item["label"]]
                if lights:
                    name = item["name"]
                    cmd = ("打开办公室" if goal else "关闭办公室") + name
                    binding = snapshot.get("lamp_bindings", {}).get(name)
                    if binding is not None:
                        observed = {**binding, "name": name, "power": row["state"]["power"], "online": True}
                    else:
                        observed = read_status(policy, named_lamp=name)
                    if (not isinstance(observed, dict) or observed.get("bound") is not True or
                            observed.get("power") is not row["state"]["power"] or named_command(cmd) != (name, goal)
                            or cmd in DEMO_OPEN_REQUESTS):
                        raise ValueError("Unenrolled or ambiguous lamp")
                    handle = observed.get("target_handle")
                    restore = named_restore_ref(history, db, batch, policy, name, handle) if not goal else None
                    if not goal and observed["power"] and not restore:
                        raise ValueError("No opening receipt for one of the lamps")
                    steps.append((name, cmd, restore, observed if binding is not None else None))
                else:
                    name = item["label"] + "第" + item["channel"] + "路"
                    cmd = ("闭合办公室" if goal else "断开办公室") + name + "触点"
                    if not CHANNEL_COMMAND.fullmatch(cmd):
                        raise ValueError("Invalid channel")
                    steps.append((name, cmd, None, row["state"]["channel_power"][item["channel"]]))
        except (KeyError, TypeError, ValueError):
            batch.finish(db, code, "held")
            return chat_reply("有成员的绑定、当前读数或恢复回执不匹配，整批未发送。")
        summaries = []
        successful = True
        for index, (name, cmd, restore, room_observation) in enumerate(steps):
            child = batch.child_id(code, index)
            batch.start_item(db, code, index, child)
            observed = room_observation if room_observation is not None and room_sample_current(snapshot) else None
            if lights:
                # The field executor independently verifies each lamp before writing.
                # Reuse the confirmation's room read only while it is still current.
                response = request_lamp(request, policy, child, history, cmd, room_named=observed,
                                        restore_reference=restore, user_text=plan["text"])
                output = response.result[0].content
            else:
                output = channel_advice(request, policy, cmd, CHANNEL_COMMAND.fullmatch(cmd), child,
                                        closed=observed, user_text=plan["text"])
            try:
                receipt = json.loads(output.rsplit("\n\n", 1)[-1])
                if not isinstance(receipt, dict) or receipt.get("message") != child:
                    raise ValueError("Different child receipt")
            except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                receipt = {"message": child, "status": "unverified"}
            batch.record(db, code, index, receipt)
            expected = ("applied" if goal else "restored") if lights else "contact_observed"
            if receipt.get("status") == expected and receipt.get("gateway_ack") is True and receipt.get("executed") is True:
                summaries.append(name + " · 网关已确认并读回")
            elif receipt.get("status") in ("already_at_state", "already_on") and receipt.get("executed") is False:
                summaries.append(name + " · 已是目标状态")
            else:
                summaries.append(name + " · 未确认改变或执行受限，停止后续项目")
                successful = False
                break
        batch.finish(db, code, "complete" if successful else "requires_review")
        return chat_reply("批量操作回执\n" + "\n".join(summaries) +
                          (f"\n其余 {len(steps)-len(summaries)} 项未发送。" if len(summaries) < len(steps) else ""))


def referenced_devices(text, rows):
    names = {}
    for row in rows:
        aliases = {row["label"], row.get("display_name")}
        if row.get("demo_lamp") is True:
            aliases.add("演示灯")
        for alias in aliases - {None, ""}:
            names.setdefault(alias, set()).add(row["label"])
    if not names:
        return set()
    patterns = [re.escape(n) + (r"(?![0-9])" if n[-1].isdigit() else "")
                for n in sorted(names, key=len, reverse=True)]
    return {label for m in re.finditer("|".join(patterns), text) for label in names[m[0]]}


def route_room(request, policy, text, message, history):
    started = time.perf_counter()
    groups_enabled = policy.get("room_batch_control") is True
    if not registered_model(request, policy):
        return chat_reply("此会话尚未连接登记的住宅模型。")
    if policy.get("room_advice") is False:
        snapshot = read_status(policy, single_room=True)
    else:
        snapshot = read_status(policy, room=True, room_properties=True)
    if not isinstance(snapshot, dict):
        return chat_reply(snapshot)
    read_ms = round((time.perf_counter() - started) * 1000)
    model_room = {"devices": snapshot["devices"], "observed_at": snapshot["observed_at"]}
    code = None
    supplied_codes = re.findall(r"(?<![a-fA-F0-9])[a-f0-9]{16}(?![a-fA-F0-9])", text)
    if groups_enabled:
        from contextlib import closing
        from . import room_batch as batch
        with closing(batch.database()) as db:
            code = supplied_codes[0] if len(supplied_codes) == 1 else preceding_batch(db, batch, policy, history)
            review = batch.review_context(db, policy, code) if code else None
            if review:
                model_room["pending_review"] = review
    try:
        frame = "residential.room.observation.v4\n" + json.dumps(model_room, ensure_ascii=False)
        before_model = time.perf_counter()
        answer = score_advice(request, frame, text)
        model_ms = round((time.perf_counter() - before_model) * 1000)
        result = json.loads(answer.text)
        if (not isinstance(result, dict) or result.get("mode") != "advice" or result.get("executed") is not False
                or result.get("model") != "home-decision-9b" or result.get("observed_at") != snapshot["observed_at"]
                or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0):
            raise ValueError("unmatched room decision")
        target, action = result["target"], result["action"]
        logging.getLogger(__name__).info("Office room read_ms=%d model_roundtrip_ms=%d inference_ms=%d",
                                         read_ms, model_ms, result["inference_ms"])
        if target in ("confirm_plan", "cancel_plan") and action == target:
            if not groups_enabled or "pending_review" not in model_room:
                return chat_reply("当前员工会话没有有效的待确认批量操作。")
            if target == "cancel_plan":
                with closing(batch.database()) as db:
                    cancelled = batch.cancel(db, policy, code)
                return chat_reply("已取消这份批量操作。" if cancelled else "这份批量操作已结束，请查看原回执。")
            if supplied_codes and supplied_codes != [code]:
                return chat_reply(f"请核对上一次展示的设备清单，同意执行时在回复中带上确认码 {code}。")
            return execute_room_batch(request, policy, code, history, message)
        if supplied_codes:
            return chat_reply("未取得与本次确认码和执行意图都匹配的批量授权，未发送设备指令。")
        if target == "group":
            if not groups_enabled:
                return chat_reply("住宅模型将本次请求识别为整组操作。当前员工会话未启用批量控制，没有提交设备指令。")
            from contextlib import closing
            from . import room_batch as batch

            try:
                targets = batch.members(result, snapshot, policy)
            except (KeyError, TypeError, ValueError):
                return chat_reply("这组设备的授权、成员或在线状态尚未全部核实，未发送批量指令。")
            with closing(batch.database()) as db:
                satisfied_at = snapshot["observed_at"] if (
                    room_sample_current(snapshot) and batch.all_at_goal(action, targets, snapshot)
                ) else None
                return chat_reply(batch.propose(db, policy, message, text, result, targets, satisfied_at=satisfied_at))
        if (target, action) == ("room", "list_devices"):
            rows = snapshot["devices"]
            names = []
            for row in rows:
                label = row["label"]
                alias = row.get("display_name", label)
                names.append(label if alias == label else f"{alias}（{label}）")
            return chat_reply(f"本次查到 {len(rows)} 台已登记设备。\n" + "、".join(names)
                              + f"。\n网关读取时间 {snapshot['observed_at']}。")
        special = {"clarify": "请说明想调整的设备或位置。", "future_rule": "这是一条未来规则，创建规则的功能尚未启用。",
                   "unsupported": "此房间尚无对应的已登记设备或能力。"}
        if target in special and action == target:
            return chat_reply(special[target])
        row, = (r for r in snapshot["devices"] if r["label"] == target)
        if action in special:
            return chat_reply(special[action])
        values = row["state"]
        product = row["product_type"]
        name = row.get("display_name") or target
        if row["online"] is not True:
            return chat_reply(f"{name} 的在线状态未确认，当前读数未知。")
        writes = {"turn_on", "turn_off", "brighten", "dim", "warmer", "cooler", "backlight_on", "backlight_off",
                  "open", "close", "position", "open_contact", "close_contact"}
        if action in writes or result.get("open_first") is True:
            if result.get("act_now") is not True:
                return chat_reply("住宅模型尚未确认现在执行这项操作，未发送设备指令。")
            mentioned = referenced_devices(text, snapshot["devices"])
            if mentioned and mentioned != {target}:
                return chat_reply("模型选中的设备与原话中点名的设备不一致，未发送设备指令。")
        if result.get("open_first") is True:
            goal = result.get("value")
            if (product != 3 or type(goal) is not int or not 2700 <= goal <= 6500
                    or action not in ("warmer", "cooler", "keep")):
                raise ValueError("Invalid compound lamp decision")
            wire = f"打开{name} 色温调到{goal}K"
            return open_with_kelvin(request, policy, message, wire, snapshot["devices"], row, result, history, name, user_text=text)
        if action in ("brighten", "dim", "warmer", "cooler", "backlight_on", "backlight_off"):
            if policy.get("property_control") is not True:
                return chat_reply(f"模型选择了{name}，当前会话尚未登记这项属性控制。")
            if action in ("backlight_on", "backlight_off") and product in (7, 13):
                wire = ("打开" if action == "backlight_on" else "关闭") + target + "的背光"
            elif product == 3 and type(result.get("value")) is int:
                setting, unit = ("亮度", "%") if action in ("brighten", "dim") else ("色温", "K")
                wire = f"把{name}的{setting}调到{result['value']}{unit}"
            else:
                return chat_reply(f"请说明{name}这次要设置的目标值。")
            reply = request_property(policy, message, wire, snapshot["devices"], row, result)
            return chat_reply(reply if isinstance(reply, str) else "现场协议未接受这项目标值。")
        names = {"read": "查询状态", "turn_on": "开灯", "turn_off": "关灯", "brighten": "调亮", "dim": "调暗",
                 "warmer": "调暖色温", "cooler": "调冷色温", "open": "打开窗帘", "close": "关闭窗帘",
                 "position": "设置位置", "close_contact": "闭合触点", "open_contact": "断开触点",
                 "backlight_on": "开启背光", "backlight_off": "关闭背光",
                 "read_lux": "查询照度", "read_motion": "查询移动情况", "keep": "保持当前状态"}
        if action in ("read", "read_lux", "read_motion", "read_backlight"):
            if action == "read" and "channel" not in result:
                return chat_reply(f"{target} · {json.dumps(values, ensure_ascii=False)}（网关读取时间 {snapshot['observed_at']}）")
            number = result.get("channel")
            if action == "read" and (type(number) is not int or not 1 <= number <= 6):
                raise ValueError("Invalid observed channel")
            query = (None, target, str(number), action)
            if action == "read_backlight" and "backlight_on" not in values:
                return chat_reply(read_status(policy, all_devices=True, query=("backlight", target, None, action)))
            when = datetime.fromisoformat(snapshot["observed_at"]).astimezone(timezone(timedelta(hours=8)))
            return chat_reply(device_readback(snapshot["devices"], query, when.isoformat()))
        if action == "keep":
            detail = ""
            if product == 3 and type(values.get("power")) is bool:
                detail = "（电源已开启）" if values["power"] else "（电源已关闭）"
            return chat_reply(f"住宅模型选择保持{name}的当前状态{detail}。网关读取时间 {snapshot['observed_at']}。")
        if product == 3 and action in ("turn_on", "turn_off"):
            goal = action == "turn_on"
            if type(values.get("power")) is not bool:
                return chat_reply("未取得灯具的有效开关读数。")
            if values["power"] is goal:
                return chat_reply(f"网关确认{name}已{'开启' if goal else '关闭'}，本次无需发令。")
            demo = row.get("demo_lamp") is True and policy.get("room_lamp_control") is True
            if demo:
                if sum(r.get("demo_lamp") is True for r in snapshot["devices"]) != 1:
                    raise ValueError("Ambiguous bound demo lamp")
                wire = "打开办公室演示灯" if goal else DEMO_RESTORE
                if not goal and not last_restore_ref(history):
                    return chat_reply("当前会话没有可恢复的演示灯开灯回执。")
                named = None
            elif policy.get("room_named_lamp_control") is True:
                from .lamp_score_receipt import named_command
                wire = ("打开办公室" if goal else "关闭办公室") + name
                if (named_command(wire) != (name, goal) or wire in DEMO_OPEN_REQUESTS or
                        sum(r.get("display_name") == name for r in snapshot["devices"]) != 1):
                    raise ValueError("Ambiguous field lamp name")
                binding = snapshot.get("lamp_bindings", {}).get(name)
                named = ({**binding, "name": name, "power": values["power"], "online": True}
                         if binding and room_sample_current(snapshot) else None)
            else:
                return chat_reply(f"住宅模型建议对{name}执行{names[action]}。当前会话未启用该灯的写入。")
            if not policy.get("web_score_key_file"):
                return chat_reply("当前员工会话尚未配置写入所需的评分签名。")
            return request_lamp(request, policy, message, history, wire, recheck_open=demo and goal,
                                room_named=named, user_text=text)
        if product == 6 and action in ("open", "close", "position"):
            if policy.get("curtain_control") is not True:
                return chat_reply("当前员工会话尚未登记窗帘控制。")
            goal = result.get("value")
            fully_open = values.get("fully_open_at_percent")
            if action in ("open", "close") and type(fully_open) is int and fully_open in (0, 100):
                goal = fully_open if action == "open" else 100 - fully_open
            allowed = policy.get("curtain_positions", [])
            if type(goal) is not int or goal not in allowed or not 0 <= goal <= 100:
                return chat_reply("请选择已登记的窗帘目标位置：" + "、".join(f"{v}%" for v in allowed) + "。")
            if sum(r["product_type"] == 6 for r in snapshot["devices"]) != 1:
                raise ValueError("Ambiguous field curtain")
            if values.get("travel_calibrated") is not True or values.get("target_position_percent") != values.get("position_percent"):
                return chat_reply("请等待窗帘完成行程校准并停止移动。")
            if values.get("position_percent") == goal:
                return chat_reply(f"窗帘已经处于 {goal}%。")
            return move_curtain(policy, message, row, goal, result)
        if product in (7, 13) and action in ("open_contact", "close_contact"):
            ch = result.get("channel")
            powers = values.get("channel_power")
            if type(ch) is not int or not isinstance(powers, dict) or type(powers.get(str(ch))) is not bool:
                return chat_reply("未取得模型选定通道的有效触点读数。")
            if policy.get("channel_control") is not True:
                return chat_reply("当前会话尚未登记该触点的写入。")
            goal = action == "close_contact"
            wire = ("闭合办公室" if goal else "断开办公室") + f"{target}第{ch}路触点"
            command = CHANNEL_COMMAND.fullmatch(wire)
            if not command or product != (7 if command[3] == "双路继电器" else 13):
                raise ValueError("Unknown contact address")
            return chat_reply(channel_advice(request, policy, wire, command, message, closed=powers[str(ch)],
                                            user_text=text))
        return chat_reply(f"模型选择了{name}；现场没有适用的执行操作。")
    except BadRequestError as exc:
        detail = exc.body if isinstance(exc.body, dict) else {}
        if detail.get("message") == "unsupported residential observation schema":
            return chat_reply("当前 DGX 评分服务需要升级才能理解这次房间请求。")
        return chat_reply("DGX 未接受这次房间观测。")
    except (APIError, OSError, KeyError, TypeError, ValueError):
        return chat_reply("本次整房间模型回执或现场操作结果未能核实，请查看读数和原回执。")


def route(request):
    policy_path = Path(
        os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))
    )
    if not policy_path.is_file():
        return None
    policy = json.loads(policy_path.read_bytes())
    cfg = runtime_config(request).get("configurable") or {}
    if str(cfg.get("thread_id")) != policy["thread"] or str(cfg.get("user")) != policy["actor"]:
        return None
    # Other middleware can add workspace context to the model-facing copy.
    # Use the latest original graph turn for the bound authenticated thread.
    messages = request.state.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, HumanMessage) or not last.id:
        return ModelResponse(result=[AIMessage(content="本次没有可核验的单灯请求。")])
    text = last.content
    if (
        isinstance(text, list)
        and len(text) == 1
        and isinstance(text[0], dict)
        and text[0].get("type") == "text"
    ):
        text = text[0].get("text")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 512:
        return chat_reply("请用简短文字说明办公室设备请求。")
    if "room_advice" not in policy:
        # An older binding may enumerate only the devices permitted by its field credentials.
        # A whole-room execution grant must be explicitly enrolled.
        policy = {k: policy[k] for k in ("actor", "thread", "status", "model_endpoint_sha256") if k in policy}
    started = time.perf_counter()
    try:
        return route_room(request, policy, text, last.id, messages[:-1])
    finally:
        logging.getLogger(__name__).info("Office turn plugin_ms=%d", round((time.perf_counter() - started) * 1000))


def request_lamp(request, policy, message, history, text, *, recheck_open=False, room_named=None, restore_reference=None,
                 user_text=None):
    named = None
    named_goal = None
    if not isinstance(text, str) or (text.strip() not in DEMO_OPEN_REQUESTS and text.strip() != DEMO_RESTORE):
        from .lamp_score_receipt import named_command
        command = named_command(text)
        if not command or not policy.get("web_score_key_file"):
            return chat_reply("本次请求与已登记的单灯写入操作不匹配，未发送设备指令。")
        name, named_goal = command
        named = room_named if room_named is not None else read_status(policy, named_lamp=name)
        if not isinstance(named, dict):
            return ModelResponse(result=[AIMessage(content=named)])
    # Windows Docker Desktop reaches the host loopback through its internal DNS name.
    host = policy["host"]
    if host not in LOCAL_HOSTS:
        raise ValueError("site bridge must be local to this web host")
    conn = http.client.HTTPConnection(host, policy["port"], timeout=10)
    body = {
        "actor": policy["actor"],
        "thread": policy["thread"],
        "message": message,
        "text": text.strip(),
    }
    if body["text"] == "恢复办公室演示灯" or named_goal is False:
        ref = restore_reference
        if not ref and policy.get("room_batch_control") is True and named is not None:
            from contextlib import closing
            from . import room_batch as batch

            with closing(batch.database()) as db:
                ref = named_restore_ref(history, db, batch, policy, name, named.get("target_handle"))
        elif not ref:
            ref = last_restore_ref(history, named.get("target_handle") if named else None)
        if ref:
            body["restore_for"] = ref
    metadata = {}
    path = "/lamp-turn"
    model_summary = ""
    if policy.get("web_score_key_file") and body["text"] != "恢复办公室演示灯":
        advice = web_lamp_score(request, policy, message, body["text"], named=named, user_text=user_text)
        if not isinstance(advice, dict):
            return ModelResponse(result=[AIMessage(content=advice)])
        if recheck_open and (advice["power_before"] is not False or advice["model_action"] != "turn_on"):
            return chat_reply("复读目标灯后，当前状态或模型建议不再符合本次开灯条件。")
        body["advice"] = advice
        if user_text is not None:
            body["user_text"] = user_text
        path = "/named-lamp-turn" if named is not None else "/scored-lamp-turn"
        before = "开" if advice["power_before"] else "关"
        model_summary = f"本次网关读数为{before}。DGX 动作 {advice['model_action']}，推理 {advice['inference_ms']} 毫秒。"
        if named is not None:
            if "target_handle" in named:
                body["target_handle"] = named["target_handle"]
            if named["bound"] is not True:
                return ModelResponse(result=[AIMessage(content=f"{name} · " + model_summary + "现场单灯执行器未绑定这盏灯，未发令。")])
            if named_goal is False and named["power"] and not body.get("restore_for"):
                return ModelResponse(result=[AIMessage(content=f"{name} · " + model_summary + "当前授权只允许恢复本会话此前打开的灯，未找到对应的开灯回执。")])
    reply = "已尝试提交指令，执行结果待核对。请先查看现场账本，再决定是否重试。"
    try:
        try:
            conn.connect()
            conn.sock.settimeout(200)  # The established bridge can wait for a slow field read or model turn.
        except OSError:
            return ModelResponse(
                result=[AIMessage(content=model_summary + "网页未能连接现场控制通道，本条指令未发送到办公室。")]
            )
        conn.request(
            "POST",
            path,
            json.dumps(body, ensure_ascii=False).encode(),
            {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        raw = response.read(4097)
        if response.status == 403:
            reply = "本次会话或操作没有可用的现场授权。"
        elif response.status == 200 and len(raw) <= 4096:
            receipt = json.loads(raw)
            if not isinstance(receipt, dict):
                raise ValueError("invalid site receipt")
            if receipt.get("status") == "pending_reconciliation" and "environment" not in receipt:
                return ModelResponse(result=[AIMessage(content=reply)])
            if named is not None and (receipt.get("lamp_name") != name or receipt.get("message") != message
                                      or receipt.get("target_handle") != named.get("target_handle")):
                raise ValueError("Wrong named lamp receipt")
            label = {"fixture": "模拟设备", "office": "办公室演示灯"}[receipt["environment"]]
            if named is not None and receipt["environment"] == "office":
                label = named["name"]
            summary = {
                "applied": "网关已读回开启",
                "restored": "网关已读回原来的关闭状态",
                "already_on": "网关报告已开启，本次无需发令",
                "already_at_state": "网关报告灯已处于请求状态，本次无需发令",
                "action_held": "模型建议与本次操作不一致，已停止",
                "scoring_failed": "模型未返回有效建议",
                "observation_failed": "未取得目标灯的有效读数",
                "approval_expired": "本次授权已到期",
                "pending_reconciliation": "执行结果待现场核对",
                "restore_required": "上一轮开灯仍待恢复，请输入「恢复办公室演示灯」",
                "restore_unmatched": "此次恢复未匹配当前开灯记录，请核对现场账本",
            }
            status = receipt["status"]
            if status == "pending_reconciliation" and receipt.get("restore_confirmation_expired") is True:
                if (not body.get("restore_for") or "executed" not in receipt
                        or receipt["executed"] is not None or "gateway_ack" in receipt):
                    raise ValueError("inconsistent restore receipt")
                summary[status] = "本轮开灯的恢复确认已过期，现场程序在发出恢复指令前停止。请核对灯态并结清原记录。"
            if status == "observation_failed" and receipt.get("prior_lamp_trial_pending") is True:
                if receipt.get("executed") is not False:
                    raise ValueError("inconsistent preparation receipt")
                summary[status] = "现场灯控程序有一笔旧操作待核对，已在准备阶段停止。本次没有发出灯控指令。"
            if status in {"applied", "restored"}:
                opening = named_goal if named is not None else body["text"] != "恢复办公室演示灯"
                ack = receipt.get("gateway_ack")
                executed = receipt["executed"]
                if (
                    (status == "applied") != opening or receipt.get("power_after") is not opening
                    or (ack is not None and type(ack) is not bool)
                    or (executed is not True and executed is not None)
                    or (ack is True and executed is not True)
                ):
                    raise ValueError("invalid write receipt")
                # Support field services predating separate ACK/readback reporting.
                receipt["executed"] = True if ack is True else None
                operation = "开灯" if opening else "恢复"
                summary[status] += f"，{operation}指令" + ("已有网关确认" if ack is True else "未获网关确认")
            if receipt.get("status") == "applied" and receipt.get("restore_ref") == message:
                metadata["office_lamp_restore_ref"] = message
                if receipt.get("target_handle"):
                    metadata["office_lamp_target"] = receipt["target_handle"]
            reply = (
                label + " · " + summary[receipt["status"]] + "\n\n" + json.dumps(receipt, ensure_ascii=False)
            )
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        pass
    finally:
        conn.close()
    return ModelResponse(result=[AIMessage(content=model_summary + reply, additional_kwargs=metadata)])


def request_curtain_position(policy, message, text, goal, advice=None):
    if policy["host"] not in LOCAL_HOSTS:
        raise ValueError("Curtain service must use the registered local control bridge")
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
    if advice is not None:
        body["advice"] = advice
    conn = http.client.HTTPConnection(policy["host"], policy["port"], timeout=10)
    reply = "窗帘执行结果待核对，请先查询设备状态。"
    try:
        try:
            conn.connect()
        except OSError:
            return ModelResponse(result=[AIMessage(content="窗帘控制通道未连通，本条指令未发送。")])
        conn.sock.settimeout(200)
        conn.request(
            "POST",
            "/curtain-turn",
            json.dumps(body).encode(),
            {
                "Authorization": "Bearer " + policy["service_key"],
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status == 403:
            reply = "本次会话或目标位置未取得窗帘控制授权。"
        elif response.status == 200:
            raw = response.read(4097)
            if len(raw) > 4096:
                raise ValueError("Oversized site receipt")
            receipt = json.loads(raw)
            if (
                receipt["message"] != message
                or receipt["environment"] not in ("fixture", "office")
                or type(receipt["requested_position"]) is not int
                or receipt["requested_position"] != goal
            ):
                raise ValueError("Mismatched curtain receipt")
            status = receipt["status"]
            if status == "position_observed":
                if (
                    not all(
                        type(receipt.get(k)) is int and receipt[k] == goal
                        for k in ("position_after", "target_after")
                    )
                    or receipt.get("model_action") != "set_position"
                    or type(receipt.get("position_before")) is not int
                    or receipt["position_before"] == goal
                ):
                    raise ValueError("Missing current-position readback")
                summary = f"网关读回当前位置 {goal}%"
                if receipt.get("gateway_ack") is not True:
                    summary += "，写入确认未取得"
            else:
                summary = {
                    "already_at_position": "窗帘已在指定位置",
                    "in_motion": "窗帘正在移动",
                    "state_changed": "评分后窗帘状态已改变",
                    "observation_failed": "现场未取得有效位置",
                    "action_held": "模型建议与本次操作不符",
                    "scoring_failed": "未取得有效模型建议",
                    "previous_turn_unresolved": "上一次移动尚待核对",
                    "approval_expired": "现场授权已失效",
                    "pending_reconciliation": "尚未确认窗帘到位",
                }[status]
            label = "办公室窗帘" if receipt["environment"] == "office" else "模拟窗帘"
            reply = label + " · " + summary + "\n\n" + json.dumps(receipt, ensure_ascii=False)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        conn.close()
    return ModelResponse(result=[AIMessage(content=reply)])


class LampTurn(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        result = route(request)
        return result if result is not None else handler(request)

    async def awrap_model_call(self, request, handler):
        result = await asyncio.to_thread(route, request)
        return result if result is not None else await handler(request)


def setup(ctx):
    ctx.middleware(LampTurn(), priority=100)
