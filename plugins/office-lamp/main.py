"""Opt-in middleware for one authenticated dashboard conversation."""

import asyncio
import hashlib
import http.client
import json
import logging
import os
import re
import socket
import sqlite3
import threading
import time
import uuid
import weakref
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from contextvars import copy_context
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.constants import TAG_NOSTREAM
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware
from openai import APIError, BadRequestError

from . import office_booking, power_delivery

LOCAL_HOSTS = {"127.0.0.1", "localhost", "host.docker.internal"}
DEMO_OPEN_REQUESTS = {"打开办公室演示灯", "打开办公室的演示灯"}
DEMO_RESTORE = "恢复办公室演示灯"


def device_progress(request, stage):
    """Report a transient observation to the dashboard, outside chat and model history."""
    try:
        writer = getattr(getattr(request, "runtime", None), "stream_writer", None)
        if callable(writer):
            writer({"kind": "device_progress", "stage": stage})
            return True
    except Exception:
        # An unavailable stream must not hide the final receipt or cause a retry.
        pass
    return False


def device_readback(rows, query, when):
    _, label, channel, action = query
    matches = [row for row in rows if row.get("label") == label]
    if len(matches) != 1 or matches[0].get("online") is not True:
        return "未取得该登记设备的唯一在线读数。"
    state = matches[0]["state"]
    if action == "read_illuminance":
        value = state.get("illuminance_lux")
        if type(value) not in (int, float) or not 0 <= value <= 65536:
            return "该设备尚无有效的照度读数。"
        reading = f"照度 {value:g} lx"
    elif action == "read_backlight":
        value = state.get("backlight_on")
        reading = ("背光已开启" if value else "背光已关闭") if type(value) is bool else "尚无有效的背光读数"
    elif action == "read_contact_state":
        contacts = state.get("channel_power")
        value = contacts.get(channel) if isinstance(contacts, dict) else None
        reading = (f"第 {channel} 路触点" + ("闭合" if value else "断开")
                   if type(value) is bool else f"尚无第 {channel} 路的有效触点读数")
    elif action == "read_panel_state":
        value = state.get("backlight_on")
        readings = ["背光已开启" if value else "背光已关闭"] if type(value) is bool else ["尚无有效的背光读数"]
        channels = state.get("channel_power")
        if isinstance(channels, dict):
            for number in ("1", "2", "3", "4", "5", "6"):
                closed = channels.get(number)
                if type(closed) is bool:
                    readings.append(f"第 {number} 路触点" + ("闭合" if closed else "断开"))
        reading = "，".join(readings)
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


def named_lamp_snapshot(rows, observed_at):
    """Expose names and power states to the scorer, keep field handles in the local binding map."""
    devices, bindings, handles = [], {}, set()
    if not 1 <= len(rows) <= 13:
        raise ValueError("Unsupported named lamp inventory")
    for row in rows:
        name, online, power, bound = (row[k] for k in ("name", "online", "power", "bound"))
        handle = row.get("target_handle")
        if (not isinstance(name, str) or not 1 <= len(name) <= 50 or name.strip() != name
                or not name.isprintable() or name in bindings or type(bound) is not bool
                or (online is not None and type(online) is not bool)
                or (power is not None and type(power) is not bool)
                or (handle is not None and (not bound or not isinstance(handle, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", handle) or handle in handles))):
            raise ValueError("Invalid named lamp binding")
        binding = {"bound": bound}
        if handle is not None:
            handles.add(handle)
            binding["target_handle"] = handle
        bindings[name] = binding
        devices.append(dict(label=name, display_name=name, product_type=3, online=online,
                            state={"power": power if online is True else None}))
    if sum(b["bound"] and "target_handle" not in b for b in bindings.values()) > 1:
        raise ValueError("Ambiguous primary lamp binding")
    snapshot = dict(devices=devices, observed_at=observed_at, lamp_bindings=bindings)
    if not room_sample_current(snapshot):
        return "灯具清单已过期，请重新读取。"
    return snapshot


def _duration_fields(header, keys):
    if not header or len(header) > 256:
        return {}
    metrics = {}
    for item in header.split(","):
        match = re.fullmatch(r"([a-z_]+);dur=([0-9]{1,8}(?:\.[0-9]{1,3})?)", item.strip())
        if not match or match[1] not in keys or match[1] in metrics:
            return {}
        metrics[match[1]] = float(match[2])
    return metrics


def room_server_timings(header, detail=None):
    """Keep the original totals even if the optional parallel read breakdown is invalid."""
    metrics = _duration_fields(header, {"probe", "discovery", "resolve", "observe"})
    if not detail or "observe" not in metrics:
        return metrics
    legs = {"node", "topology"}
    first = {"first_node", "first_topology"}
    interrupted = {"first_node_interrupted", "first_topology_interrupted"}
    parts = _duration_fields(detail, legs | first | interrupted | {"renew"})
    if parts.keys() == legs:
        return {**metrics, **parts}
    if (len(parts) == 5 and parts.keys() >= legs | {"renew"} and parts.keys() & interrupted
            and all((name in parts) != (name + "_interrupted" in parts) for name in first)):
        return {**metrics, **parts}
    return metrics


def _room_identity_enabled(policy):
    status = policy.get("status")
    return (isinstance(status, dict) and status.get("host") == "127.0.0.1" and status.get("port") == 18774
            and bool(status.get("service_key")) and _identity_enabled(policy))


class _RoomIdentity:
    """One use of one local connection. The first POST never requests a room sample."""

    def __init__(self, policy, message):
        self.message = message
        self.issued = time.monotonic()
        self.nonce = uuid.uuid4().hex
        self.scope = self._scope(policy)
        binding = policy["status"]
        self.conn = http.client.HTTPConnection(binding["host"], binding["port"], timeout=.25)
        # An unused offer can disappear before the authenticated graph takes it.
        self.close = weakref.finalize(self, self.conn.close)
        data = {"actor": policy["actor"], "thread": policy["thread"], "request_id": self.nonce}
        try:
            self.conn.request("POST", "/prepare-room-identity", json.dumps(data).encode(),
                              {"Authorization": "Bearer " + binding["service_key"], "Content-Type": "application/json"})
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _scope(policy):
        return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).digest()

    def take(self, policy, message, timing):
        if (not self.close.alive or self.message != message or self.scope != self._scope(policy)
                or _load_binding() != policy or not _room_identity_enabled(policy)):
            raise ValueError("Unmatched room identity")
        now = time.monotonic()
        if timing is not None:
            timing["identity_lead_ms"] = round(1000 * (now - self.issued), 3)
        with self.conn.getresponse() as reply:
            if reply.status == 404:  # Previous gateways implement the ordinary room request only.
                self.close()
                return None
            if (reply.status != 204 or reply.getheader("X-Room-Request") != self.nonce
                    or reply.will_close or reply.read(1) or self.conn.sock is None):
                raise ValueError("Room identity was not verified")
        if timing is not None:
            timing["identity_join_ms"] = round(1000 * (time.monotonic() - now), 3)
        self.conn.sock.settimeout(25)
        self.conn.auto_open = False
        self.close.detach()  # read_status now owns the socket, including error cleanup.
        return self.conn, self.nonce


def read_status(
    policy, *, all_devices=False, curtain_observation=False, lamp_observation=False, query=None, channel=None,
    named_lamp=None, named_inventory=False, room=False, room_properties=False, primary_snapshot=False, scoped_read=False,
    timing_out=None, followup_probe=False, prepared_room=None,
):
    binding = policy.get("status")
    if not binding:
        return "现场只读查询尚未接通，当前灯态未知。"
    host = binding["host"]
    if host not in LOCAL_HOSTS:
        raise ValueError("status bridge must be local to this web host")
    # Only a speculative follow-up gets this short loopback socket budget.
    # A stalled probe must not hold the chat lock for the full foreground timeout.
    probing = followup_probe and room
    prior = None
    if prepared_room is not None:
        if not room or not room_properties or probing:
            raise ValueError("Only the initial scene recheck can use a room probe")
        identity, message = prepared_room
        prior = identity.take(policy, message, timing_out)
    conn, nonce = prior or (http.client.HTTPConnection(host, binding["port"], timeout=.8 if probing else 25),
                            uuid.uuid4().hex)
    body = {"actor": policy["actor"], "thread": policy["thread"], "request_id": nonce}
    connected = prior is not None
    try:
        if not connected:
            conn.connect()
            connected = True
        room_path = "/room-property-observation" if room_properties else "/room-observation"
        conn.request(
            "POST",
            room_path if room else ("/named-lamps" if named_lamp is not None or named_inventory else ("/site-observations" if all_devices else "/lamp-status")),
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + binding["service_key"], "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        limit = 65536 if room or all_devices or named_lamp is not None or named_inventory else 4096
        raw = response.read(limit + 1)
        if response.status == 403:
            if room:
                return "现场服务未接受当前员工会话的房间读取授权，无法取得已登记设备及状态。"
            return "现场查询服务未接受本次会话的查询授权，当前灯态未知。"
        if room and response.status == 404:
            if room_properties:
                # Older field services expose the base snapshot under the same employee read grant.
                return read_status(policy, room=True, scoped_read=scoped_read, timing_out=timing_out,
                                   followup_probe=probing)
            if scoped_read:
                return read_status(policy, all_devices=True, scoped_read=True, timing_out=timing_out)
            if policy.get("legacy_primary_reader") is True:
                return read_status(policy, primary_snapshot=True)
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
        if room or scoped_read:
            rows = receipt["devices"]
            if scoped_read and all_devices:
                # The original site endpoint returns registered labels but no product types.
                # Classify the registered label, never the employee's words.
                types = {"开关面板": 13, "双路继电器": 7, "移动照度传感器": 138}
                selected = []
                if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
                    raise ValueError("invalid inventory")
                for row in rows:
                    label = row["label"]
                    device = re.fullmatch(r"(开关面板|双路继电器|移动照度传感器)[1-9][0-9]?", label)
                    if device:
                        selected.append({"product_type": types[device[1]], "label": label,
                                         "online": row["online"], "state": row["state"]})
                rows = selected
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
                if receipt.get("absolute_lamp_power") is True:
                    result["absolute_lamp_power"] = True
                    if receipt.get("group_lamp_power") is True:
                        result["group_lamp_power"] = True
                        if receipt.get("group_lamp_member_goals") is True:
                            result["group_lamp_member_goals"] = True
            if timing_out is not None:
                timing_out.update(room_server_timings(
                    response.getheader("Server-Timing"), response.getheader("X-Office-Read-Timing")
                ))
            return result
        if named_lamp is not None or named_inventory:
            rows = receipt["lamps"]
            if not isinstance(rows, list) or len(rows) > 64:
                raise ValueError("Invalid named lamp observation")
            if named_inventory:
                return named_lamp_snapshot(rows, receipt["observed_at"])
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
        if primary_snapshot:
            if not -5 <= (datetime.now(timezone.utc) - sampled).total_seconds() <= 30:
                return "演示灯读数已过期，请重新查询。"
            power = receipt.get("power")
            if power is not None and type(power) is not bool:
                raise ValueError("invalid primary lamp power")
            row = {"label": "办公室演示灯", "demo_lamp": True, "product_type": 3, "online": receipt["online"],
                   "state": {"power": power if receipt["online"] else None}}
            return {"observed_at": receipt["observed_at"], "devices": [row], "primary_only": True}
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
        if probing and timing_out is not None:
            timing_out["followup_probe_timeout"] = 1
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


def lamp_history_event(previous, target_handle):
    if not isinstance(previous, AIMessage):
        return None
    metadata = previous.additional_kwargs
    if metadata.get("office_lamp_target") == target_handle:
        for field, status in (("office_lamp_restored_ref", "restored"), ("office_lamp_restore_ref", "applied")):
            ref = metadata.get(field)
            if isinstance(ref, str) and 0 < len(ref) <= 200:
                return status, ref

    # Reloaded conversations can retain the rendered field receipt without its metadata.
    if not isinstance(previous.content, str):
        return None
    label, sep, payload = previous.content.partition("\n\n")
    if not sep:
        return None
    if " · 网关确认关灯，已读回关闭" in label:
        try:
            saved = json.loads(payload)
        except ValueError:
            return None
        if (isinstance(saved, dict) and saved.get("target_handle") == target_handle
                and saved.get("status") == "power_observed" and saved.get("power_after") is False
                and saved.get("gateway_ack") is True and saved.get("executed") is True):
            return "power_observed", None
        return None
    # A reloaded turn can contain either generation of the pre-operation reading.
    prefix = re.match(
        r"(?:本次网关读数为([开关])。DGX 动作 ([a-z_]+)|操作前网关读数为([开关])。DGX 建议 ([a-z_]+))"
        r"，推理 [0-9]+ 毫秒。", label
    )
    if prefix:
        label = label[prefix.end():]
    match = re.fullmatch(
        r"([\w -]{1,50}) · (网关已读回开启|网关已读回原来的关闭状态)(?:，(开灯|恢复)指令(已有网关确认|未获网关确认))?", label
    )
    if not match:
        return None
    try:
        saved = json.loads(payload.partition("\n\n色温步骤\n")[0])
    except ValueError:
        return None
    if not isinstance(saved, dict) or saved.get("target_handle") != target_handle:
        return None
    source_matches = (
        (saved.get("environment") == "fixture" and match[1] == "模拟设备")
        or (saved.get("environment") == "office" and match[1] in ("办公室演示灯", saved.get("lamp_name")))
    )
    opening = match[2] == "网关已读回开启"
    status = "applied" if opening else "restored"
    if opening and prefix and (prefix[1] or prefix[3], prefix[2] or prefix[4]) != ("关", "turn_on"):
        return None
    if (not source_matches or saved.get("status") != status or saved.get("power_after") is not opening
            or match[3] not in (None, "开灯" if opening else "恢复")):
        return None
    if saved.get("executed") is not True and not (
        "executed" in saved and saved["executed"] is None and saved.get("gateway_ack") is not True
        and match[4] == "未获网关确认"
    ):
        return None
    ref = saved.get("restore_ref" if opening else "restore_for")
    if isinstance(ref, str) and 0 < len(ref) <= 200:
        return status, ref
    # Older successful restores name the target and its final state but omit the opening ID.
    if not opening and ref is None:
        return status, None
    return None


def outstanding_lamp_open(events):
    closed = set()
    for event in events:
        if event is None:
            continue
        status, ref = event
        if status == "applied":
            return ref if ref not in closed else None
        if ref is None:
            return None
        closed.add(ref)
    return None


def last_restore_ref(messages, target_handle=None):
    events = (lamp_history_event(previous, target_handle) for previous in reversed(messages))
    return outstanding_lamp_open(events)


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


def channel_observation(device, index, number, closed):
    return {"device_kind": "relay_channel" if device == "双路继电器" else "panel_channel",
            "device_index": index, "channel": number, "online": True, "contact_closed": closed}


def query_channel_model(request, text, observed):
    frame = "residential.channel.observation.v1\n" + json.dumps(observed)
    result = json.loads(score_advice(request, frame, text).text)
    return result if isinstance(result, dict) else {}


def score_channel_target(request, policy, text, message, label, device, index, number, goal, *,
                         closed=None, reviewed_member=False, prepared=None, after_submit=None):
    if device == "双路继电器" and number > 2:
        return "双路继电器只支持第 1 或第 2 路。"
    if closed is None:
        closed = read_status(policy, all_devices=True, channel=(label, str(number)))
    if type(closed) is not bool:
        return closed
    if not registered_model(request, policy):
        return "当前会话未连接登记的 DGX 住宅模型。"
    observed = channel_observation(device, index, number, closed)
    try:
        result = query_channel_model(request, text, observed) if prepared is None else prepared
        if (
            not isinstance(result, dict) or result.get("mode") != "advice"
            or result.get("model") != "home-decision-9b" or result.get("executed") is not False
            or any(type(result.get(k)) is not type(v) or result[k] != v for k, v in observed.items())
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0
        ):
            raise ValueError("Channel receipt mismatch")
    except (APIError, OSError, ValueError, AttributeError, TypeError):
        return "未取得与本次通道读数匹配的 DGX 评分。"
    expected = "keep" if closed == goal else ("close_contact" if goal else "open_contact")
    before = "闭合" if closed else "断开"
    prefix = f"{label}第 {number} 路当前{before}。"
    if result.get("model_action") != expected:
        return prefix + "DGX 建议与原话或当前状态不一致，未发令。"
    if policy.get("channel_control") is True:
        if reviewed_member:
            result = {**result, "goal_closed": goal}
        return request_channel_change(policy, message, text, label, number, goal, result,
                                      after_submit=after_submit)
    decision = {"keep": "保持", "close_contact": "闭合", "open_contact": "断开"}[expected]
    return prefix + f"DGX 建议{decision}，推理 {result['inference_ms']} 毫秒。通道操作仅供预览，未向网关发令。"


def execute_room_contact(policy, message, text, snapshot, row, result, *, receipt_out=None):
    if not room_sample_current(snapshot):
        return chat_reply("通道读数已过期，请重新读取。")
    product = row["product_type"]
    label = row["label"]
    kind = {7: "双路继电器", 13: "开关面板"}.get(product)
    address = re.fullmatch(re.escape(kind) + r"([1-9][0-9]?)", label) if kind else None
    contact = result["room_contact"]
    if (not address or result.get("target") != label or row["online"] is not True or not isinstance(contact, dict)
            or set(contact) != {"channel", "before", "goal"}):
        return chat_reply("DGX 选择的触点未匹配本次设备读数。")
    number, before, goal = contact["channel"], contact["before"], contact["goal"]
    powers = row["state"].get("channel_power")
    if (type(number) is not int or not 1 <= number <= (2 if product == 7 else 6)
            or type(before) is not bool or type(goal) is not bool or before == goal
            or not isinstance(powers, dict) or powers.get(str(number)) is not before
            or result["action"] != ("close_contact" if goal else "open_contact")):
        return chat_reply("DGX 的触点、当前读数或目标开合不一致。")
    if policy.get("channel_control") is not True:
        direction = "闭合" if goal else "断开"
        return chat_reply(f"{label}第 {number} 路：DGX 建议{direction}。当前会话未启用触点控制，仅供预览，未向网关发令。")
    advice = {k: result[k] for k in ("mode", "model", "inference_ms", "executed")}
    advice.update(model_action=result["action"], device_kind="relay_channel" if product == 7 else "panel_channel",
                  device_index=int(address[1]), channel=number, online=True, contact_closed=before, goal_closed=goal)
    extra = {} if receipt_out is None else {"receipt_out": receipt_out}
    return chat_reply(request_channel_change(policy, message, text, label, number, goal, advice, **extra))


def request_channel_change(policy, message, text, label, number, goal, advice, *, receipt_out=None, after_submit=None):
    from .lamp_score_receipt import CHANNEL, ROOM_CHANNEL, policy_context, sign, verify_channel

    if policy.get("host") not in LOCAL_HOSTS:
        return "现场控制入口地址不符合登记。"
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
    try:
        context = policy_context(**body, policy_digest=policy["channel_policy_sha256"])
        key = policy["channel_web_score_key_file"]
        domain = ROOM_CHANNEL if "goal_closed" in advice else CHANNEL
        body["advice"] = verify_channel(key, sign(key, advice, context, domain), context)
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
        if after_submit is not None:
            after_submit()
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
        if receipt_out is not None:
            receipt_out.update(receipt)
        return f"{site}{label}第 {number} 路 · " + summary + "\n\n" + json.dumps(receipt, ensure_ascii=False)
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
        return "尚未取得可核对的通道回执。请先查状态及现场账本。"
    finally:
        conn.close()


def registered_channels(devices, target):
    choices = []
    for device in devices:
        if (device["product_type"] not in (7, 13) or device["online"] is not True
                or target not in (None, "clarify", device["label"])):
            continue
        channels = device["state"].get("channel_power")
        if channels:
            choices.append(f"{device['label']}登记第{'、'.join(sorted(channels))}路")
    if choices:
        return "未能确定具体通道。" + "；".join(choices) + "。请核对名称和路号。"
    return None


def scoped_device_read(request, policy, text):
    if not registered_model(request, policy):
        return chat_reply("当前会话未连接登记的 DGX 住宅模型。")
    snapshot = read_status(policy, room=True, room_properties=True, scoped_read=True)
    if not isinstance(snapshot, dict):
        return chat_reply(snapshot)
    devices = [row for row in snapshot["devices"] if row["product_type"] in (7, 13, 138)]
    if not devices:
        return chat_reply("这次读取没有返回已登记的面板、继电器或传感器。")
    snapshot = {"devices": devices, "observed_at": snapshot["observed_at"]}
    try:
        result = score_room(request, snapshot, text, require_groups=False)
        if not room_sample_current(snapshot):
            return chat_reply("本次设备读数已过期，请重新查询。")
        target, action = result.get("target"), result["action"]
        if action == "clarify":
            choices = registered_channels(devices, target)
            if choices:
                return chat_reply(choices)
        row, = (device for device in devices if device["label"] == target)
        if ((row["product_type"] == 138 and action in ("read_motion", "read_lux"))
                or (row["product_type"] in (7, 13) and action == "read")):
            return room_read_reply(policy, snapshot, row, result)
    except (APIError, OSError, AttributeError, KeyError, TypeError, ValueError):
        pass
    return chat_reply("未取得与登记设备及所查属性相符的模型读数选择，请说明要查询的设备。")


def timed_call(timings, stage, operation, /, *args, **kwargs):
    if timings is None:
        return operation(*args, **kwargs)
    start = time.perf_counter()
    try:
        return operation(*args, **kwargs)
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000)


def web_lamp_score(request, policy, message, text, named=None, *, room_power=None, employee_text=None, timings=None):
    from .lamp_score_receipt import LAMP, NAMED_LAMP, lamp_context, sign

    if not registered_model(request, policy):
        return "当前会话未连接登记的 DGX 住宅模型。"
    if named is not None:
        observation = {"online": True, "power": named["power"], "lamp_name": named["name"]}
    elif room_power is not None:
        observation = {"online": True, "power": room_power}
    else:
        observation = timed_call(timings, "lamp_read", read_status, policy, lamp_observation=True)
    if not isinstance(observation, dict):
        return observation
    utterance = text if employee_text is None else employee_text
    frame = "residential.lamp.observation.v1\n" + json.dumps(observation)
    try:
        if room_power is not None:
            # Score the room's bound-lamp observation while independently refreshing it.
            # Keep the model call in the request context and sign only after both agree.
            with ThreadPoolExecutor(max_workers=1) as pool:
                reading = pool.submit(timed_call, timings, "lamp_read", read_status, policy, lamp_observation=True)
                response = timed_call(timings, "lamp_model", score_advice, request, frame, utterance)
                current = reading.result()
            if not isinstance(current, dict):
                return current
            if current != observation:
                return "复读演示灯时状态已变化，请按当前灯态重新发起请求。"
        else:
            response = timed_call(timings, "lamp_model", score_advice, request, frame, utterance)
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
        context = lamp_context(policy["actor"], policy["thread"], message, text, named.get("target_handle") if named else None)
        return sign(policy["web_score_key_file"], advice, context, NAMED_LAMP if named is not None else LAMP)
    except (APIError, OSError, ValueError, KeyError, TypeError):
        return "本次未取得可核对的 DGX 开灯决策回执。"


def move_curtain(request, policy, message, text, *, room_goal=None):
    from .lamp_score_receipt import CURTAIN, curtain_context, sign, verify_curtain

    # A field-scored installation must see the employee's words even when the
    # upstream room model has already selected a position.
    key = policy.get("curtain_web_score_key_file")
    raw_request = policy.get("curtain_raw_request") is True
    if raw_request and "curtain_web_score_key_file" not in policy:
        return request_curtain_position(policy, message, text, room_goal, raw_request=True)
    if room_goal is not None and "curtain_web_score_key_file" not in policy:
        return request_curtain_position(policy, message, text, room_goal, None)
    if not registered_model(request, policy):
        if "curtain_web_score_key_file" not in policy:
            # Field-scored legacy installations validate the original turn and
            # return their selected position along with the hardware readback.
            return request_curtain_position(policy, message, text, room_goal)
        return chat_reply("当前会话未连接登记的 DGX 住宅模型。")
    obs = read_status(policy, all_devices=True, curtain_observation=True)
    if not isinstance(obs, dict):
        return chat_reply(obs)
    if obs["online"] is not True or obs["calibrated"] is not True or obs["target"] != obs["position"]:
        return chat_reply("请等待窗帘在线、完成行程校准并停止移动。")
    try:
        frame = "residential.curtain.observation.v1\n" + json.dumps(obs)
        reply = score_advice(request, frame, text)
        advice = json.loads(reply.text)
        if (not isinstance(advice, dict) or advice.get("mode") != "advice" or advice.get("model") != "home-decision-9b"
                or advice.get("executed") is not False or type(advice.get("inference_ms")) is not int
                or advice["inference_ms"] < 0 or type(advice.get("position_before")) is not int
                or advice["position_before"] != obs["position"]):
            raise ValueError("Mismatched curtain observation")
        if advice.get("model_action") != "set_position":
            return chat_reply("决策模型未选择本次移动窗帘。")
        goal = advice.get("proposed_position")
        if type(goal) is not int or not 0 <= goal <= 100 or (room_goal is not None and room_goal != goal):
            return chat_reply("未取得一致且有效的目标开度。")
        if goal == obs["position"]:
            return chat_reply(f"窗帘当前已在 {goal}%。")
        if "curtain_positions" in policy and not any(type(v) is int and v == goal for v in policy["curtain_positions"]):
            return chat_reply(f"目标位置 {goal}% 不在这幅窗帘的登记范围内。")
        command = f"把办公室窗帘调到{goal}%" if key and not raw_request else text
        signed = None
        if "curtain_web_score_key_file" in policy:
            context = curtain_context(policy["actor"], policy["thread"], message, command, policy["curtain_policy_sha256"])
            signed = verify_curtain(key, sign(key, advice, context, CURTAIN), context)
    except (APIError, OSError, ValueError, KeyError, TypeError):
        return chat_reply("本次未取得与现场位置匹配的 DGX 窗帘评分。")
    if raw_request:
        return request_curtain_position(policy, message, command, goal, signed, raw_request=True)
    return request_curtain_position(policy, message, command, goal, signed)


def chat_reply(content, *, history_read=False):
    return ModelResponse(result=[AIMessage(content=content, additional_kwargs={"room_power_event": "read"} if history_read else {})])


def execute_room_curtain(policy, message, text, snapshot, row, result, *, request=None, receipt_out=None):
    from .lamp_score_receipt import ROOM_CURTAIN, curtain_context, sign, verify_room_curtain

    if policy.get("curtain_control") is not True:
        return chat_reply("当前员工会话尚未登记窗帘控制。")
    curtains = [r for r in snapshot["devices"] if r["product_type"] == 6]
    pair = result["curtain_position"]
    if (len(curtains) != 1 or curtains[0] is not row or row.get("online") is not True
            or row["state"].get("travel_calibrated") is not True or not room_sample_current(snapshot)
            or not isinstance(pair, dict) or set(pair) != {"before", "goal"}):
        return chat_reply("未能核实目标窗帘及当前行程。")
    before, goal = pair["before"], pair["goal"]
    observed = row["state"].get("position_percent"), row["state"].get("target_position_percent")
    if (type(before) is not int or type(goal) is not int or not 0 <= before <= 100
            or not 0 <= goal <= 100 or before == goal
            or any(type(v) is not int or v != before for v in observed)):
        return chat_reply("模型提议与窗帘当前读数不符。")
    positions = policy.get("curtain_positions")
    legacy = policy.get("legacy_field_transport") is True
    if (not legacy or positions is not None) and (
            not isinstance(positions, list) or not any(type(v) is int and v == goal for v in positions)):
        return chat_reply(f"目标位置 {goal}% 不在这幅窗帘的登记范围内。")
    if legacy:
        # This field version accepts its original wire command. Use the actual
        # employee text when the bound scorer verifies the selected position.
        return move_curtain(request, policy, message, text, room_goal=goal)
    extra = {} if receipt_out is None else {"receipt_out": receipt_out}
    if "curtain_web_score_key_file" not in policy:
        if not re.fullmatch(r"[0-9a-f]{64}", policy.get("curtain_policy_sha256") or ""):
            return chat_reply("未取得已登记的窗帘控制配置。")
        # The field service validates the original words with its own DGX
        # credential and compares both selected positions before reserving a write.
        return request_curtain_position(policy, message, text, goal, raw_request=True, **extra)
    try:
        context = curtain_context(policy["actor"], policy["thread"], message, text, policy["curtain_policy_sha256"])
        key = policy["curtain_web_score_key_file"]
        advice = {k: result[k] for k in ("mode", "model", "inference_ms", "executed")}
        advice.update(model_action="set_position", target_label=result["target"],
                      position_before=before, proposed_position=goal)
        signed = verify_room_curtain(key, sign(key, advice, context, ROOM_CURTAIN), context, row["label"])
    except (KeyError, OSError, ValueError, TypeError):
        return chat_reply("未能验证本次窗帘位置回执。")
    return request_curtain_position(policy, message, text, goal, signed, room_score=True, **extra)


# Only fixed diagnostic codes enter a group reply. Never render unknown field
# text, model output, or a receipt belonging to a different child.
BATCH_STOP_REASONS = {
    "action_held": "单项模型动作与清单不一致",
    "scoring_failed": "单项评分未通过核验",
    "observation_failed": "现场未核实该设备的状态",
    "approval_expired": "该项现场登记已到期",
    "field_forbidden": "现场服务拒绝了该项请求（HTTP 403）",
    "control_unreachable": "未连上现场控制服务，该项未发送",
    "restore_required": "该设备上一笔操作仍待恢复",
    "restore_unmatched": "现场未匹配到可恢复的操作",
    "pending_reconciliation": "该项执行结果待现场核对",
    "unverified": "未取得与该项匹配的现场回执",
}


def request_property(policy, message, text, rows, row, decision, *, prepare_kelvin=False, prepared_advice=None,
                     receipt_out=None):
    from .lamp_score_receipt import (
        PROPERTY,
        ROOM_BACKLIGHT,
        ROOM_BRIGHTNESS,
        ROOM_KELVIN,
        ROOM_OPEN_KELVIN,
        policy_context,
        property_command,
        sign,
        verify_property,
    )

    selected = decision.get("room_kelvin")
    if "room_brightness" in decision:
        change = decision["room_brightness"]
        if (not isinstance(change, dict) or set(change) != {"before", "goal", "mode", "amount", "literal"}
                or prepare_kelvin or prepared_advice is not None
                or any(key in decision for key in ("room_kelvin", "room_backlight", "room_contact", "curtain_position"))
                or row["product_type"] != 3 or decision.get("target") != row["label"]
                or type(change["before"]) is not int or change["before"] != row["state"].get("brightness_percent")
                or (change["mode"] in ("up_default", "down_default")
                    and change["amount"] != policy.get("brightness_step_pp", 10))):
            return "模型的亮度建议与现场读数或家庭步长不一致。"
        command = (row.get("display_name"), "brightness_percent", change["goal"])
    elif "room_backlight" in decision:
        flip = decision["room_backlight"]
        if (not isinstance(flip, dict) or set(flip) != {"before", "goal"} or "room_kelvin" in decision
                or prepare_kelvin or prepared_advice is not None or row["product_type"] not in (7, 13)
                or decision.get("target") != row["label"] or type(flip["before"]) is not bool
                or flip["before"] is not row["state"].get("backlight_on") or type(flip["goal"]) is not bool
                or flip["before"] == flip["goal"]):
            return "模型选中的面板指示灯或开关状态与当前读数不一致。"
        command = (row["label"], "backlight_on", flip["goal"])
    elif "room_kelvin" in decision:
        if (not isinstance(selected, dict) or set(selected) != {"before", "goal", "literal"}
                or ((prepare_kelvin or prepared_advice is not None) and decision.get("same_lamp_open") is not True)
                or row["product_type"] != 3
                or decision.get("target") != row["label"]
                or type(selected["before"]) is not int or selected["before"] != row["state"].get("color_temperature_kelvin")):
            return "模型的色温建议与本次灯具读数不一致。"
        command = (row.get("display_name"), "color_temperature_kelvin", selected["goal"])
    elif policy.get("room_property_receipts") is True or decision.get("compound_kelvin_supported"):
        # Once enrolled for model-selected goals, a schema fallback cannot grant the
        # plugin authority to supply a missing value from the employee's wording.
        if prepare_kelvin:
            return "模型尚未给出与本次设备读数匹配的属性目标，本次未改变设备。"
        return None
    else:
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
        domain = PROPERTY
        if "room_brightness" in decision:
            domain = ROOM_BRIGHTNESS
            advice.update(brightness_mode=change["mode"], amount=change["amount"], literal=change["literal"])
        elif "room_backlight" in decision:
            domain = ROOM_BACKLIGHT
            advice["room_backlight"] = True
        elif selected is not None:
            domain = ROOM_KELVIN
            advice["kelvin_literal"] = selected["literal"]
            if decision.get("same_lamp_open") is True:
                domain = ROOM_OPEN_KELVIN
                advice["same_lamp_open"] = True
        signed = prepared_advice if prepared_advice is not None else sign(key, advice, ctx, domain)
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
        from .native_review import unique
        result = json.loads(raw, object_pairs_hook=unique)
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
            if receipt_out is not None:
                receipt_out.update(result)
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


def open_with_kelvin(request, policy, message, text, snapshot, row, decision, history, name):
    from .lamp_score_receipt import named_command

    rows = snapshot["devices"]
    if policy.get("property_control") is not True:
        return chat_reply("当前员工会话尚未启用灯具色温控制。这条组合请求停在预览。")
    if (row.get("display_name") != name or row.get("product_type") != 3 or row.get("online") is not True
            or sum(r.get("display_name") == name for r in rows) != 1):
        return chat_reply("模型选择与现场唯一的在线灯具不匹配，组合请求已停止。")
    primary = row.get("demo_lamp") is True
    if primary and sum(r.get("demo_lamp") is True for r in rows) != 1:
        return chat_reply("现场演示灯绑定不唯一，组合请求已停止。")
    demo = primary and policy.get("room_lamp_control") is True
    opening = "打开办公室演示灯" if demo else "打开办公室" + name
    proof = decision.get("room_power_confirmation")
    absolute = snapshot.get("absolute_lamp_power") is True and proof is not None and (not primary or demo)
    if row["state"].get("power") is False:
        if absolute:
            can_open = policy.get("room_lamp_control" if primary else "room_named_lamp_control") is True
        else:
            # Older executors accept a fixed command on the primary-lamp endpoint.
            can_open = demo or (policy.get("room_named_lamp_control") is True and opening not in DEMO_OPEN_REQUESTS
                                and named_command(opening) == (name, True))
        if not can_open or not policy.get("web_score_key_file"):
            return chat_reply("当前员工会话未启用这盏灯的开灯权限，组合请求已停止。")
    prepared = request_property(policy, message, text, rows, row, decision, prepare_kelvin=True)
    if not isinstance(prepared, tuple):
        return chat_reply(prepared)
    initial, signed = prepared
    power_reply = None
    if not initial["p"]:
        field_receipt = {}
        if proof is not None:
            if (decision.get("same_lamp_open") is not True or not isinstance(proof, dict)
                    or set(proof) != {"target", "before", "action"} or proof["target"] != row["label"]
                    or proof["before"] is not False or proof["action"] != "turn_on"):
                return chat_reply("本次电源评分与目标灯不符，开灯和色温均未提交。")
            if absolute:
                power_reply = room_power_turn(request, policy, message, text, history, snapshot, row,
                                              decision, True, {}, receipt_out=field_receipt)
            else:
                power_reply = open_scored_compound(request, policy, message, text, history, opening,
                                                   snapshot, row, decision, demo)
        else:
            power_reply = request_lamp(request, policy, message, history, opening, recheck_open=True, employee_text=text)
        reply = power_reply.result[0]
        if absolute:
            native = field_receipt
            matched = native.get("status") == "power_observed" and native.get("message") == message
        else:
            try:
                native = json.loads(reply.content.rsplit("\n\n", 1)[-1])
            except (ValueError, TypeError):
                native = {}
            matched = (isinstance(native, dict) and native.get("status") == "applied"
                       and reply.additional_kwargs.get("office_lamp_restore_ref") == message)
        if (not matched or native.get("gateway_ack") is not True or native.get("executed") is not True
                or native.get("power_after") is not True):
            return ModelResponse(result=[reply.model_copy(update={"content": reply.content + "\n\n色温步骤\n尚未提交。"})])
    setting = request_property(policy, message, text, rows, row, decision, prepared_advice=signed)
    baseline = initial["ct"]
    if power_reply is None:
        return chat_reply(f"{name}原已开启，原色温为{baseline}K。\n{setting}")
    reply = power_reply.result[0]
    if absolute:
        summary = (f"{reply.content}\n\n色温步骤\n{setting}\n恢复时先将{name}的色温调回{baseline}K，"
                   f"核实后再关闭{name}。")
        return ModelResponse(result=[reply.model_copy(update={"content": summary})])
    restore = DEMO_RESTORE if demo else "关闭办公室" + name
    summary = (f"{reply.content}\n\n色温步骤\n{setting}\n恢复时先查询色温，如有变化可发送"
               f"「把{name}的色温调到{baseline}K」。核实色温恢复后，"
               f"再在本对话发送「{restore}」引用本次开灯回执。")
    return ModelResponse(result=[reply.model_copy(update={"content": summary})])


def absolute_binding(policy, snapshot, row):
    from .room_batch import lamp_reference
    name = row.get("display_name")
    if (snapshot.get("absolute_lamp_power") is not True or not policy.get("web_score_key_file")
            or not name or row.get("online") is not True or row.get("product_type") != 3
            or type(row["state"].get("power")) is not bool):
        return None
    binding = snapshot.get("lamp_bindings", {}).get(name)
    if not binding or policy.get("room_named_lamp_control" if binding.get("target_handle") else "room_lamp_control") is not True:
        return None
    identity = lamp_reference(row, binding, policy)
    return identity, {**binding, "name": name, "power": row["state"]["power"], "online": True}


def sign_named_room_power(policy, message, field_text, named, result, *, action=None):
    from .lamp_score_receipt import NAMED_LAMP, lamp_context, sign

    advice = {k: result[k] for k in ("mode", "model", "executed", "inference_ms")}
    advice.update(model_action=result["action"] if action is None else action, lamp_name=named["name"], power_before=named["power"])
    context = lamp_context(policy["actor"], policy["thread"], message, field_text, named.get("target_handle"))
    return sign(policy["web_score_key_file"], advice, context, NAMED_LAMP)


def open_scored_compound(request, policy, message, text, history, opening, snapshot, row, decision, demo):
    """Bind a corroborated power decision to the freshly checked field lamp."""
    named = None
    if demo:
        signed = primary_room_score(policy, message, opening, snapshot, {**decision, "action": "turn_on"}, {})
        if not isinstance(signed, dict):
            return chat_reply(signed or "演示灯读数已过期，本次未发令。")
    else:
        name = row["display_name"]
        named = read_status(policy, named_lamp=name)
        original = snapshot.get("lamp_bindings", {}).get(name)
        if (not isinstance(named, dict) or named.get("name") != name or named.get("bound") is not True
                or named.get("online") is not True or named.get("power") is not False
                or (original is not None and (original.get("bound") is not True
                    or named.get("target_handle") != original.get("target_handle")))
                or not room_sample_current(snapshot)):
            return chat_reply("复读未能核实组合请求中的同一盏灯和关闭状态，本次未发令。")
        try:
            signed = sign_named_room_power(policy, message, opening, named, decision, action="turn_on")
        except (OSError, ValueError):
            return chat_reply("未能签发组合请求中目标灯的开灯回执，未发令。")
    return request_lamp(request, policy, message, history, opening, recheck_open=True, employee_text=text,
                        room_named=named, room_power=False, prepared_score=signed)


def room_power_turn(request, policy, message, text, history, snapshot, row, result, goal, timings, *, restoring=False,
                    receipt_out=None, single_scene_power=False, direct=False, on_power_sample=None, reviewed_identity=None):
    bound = absolute_binding(policy, snapshot, row)
    if not bound or not room_sample_current(snapshot):
        return chat_reply("未取得目标灯的有效绑定及新鲜读数。", history_read=True)
    identity, named = bound
    if reviewed_identity is not None and identity != reviewed_identity:
        return chat_reply("目标灯的绑定已变化，未发送设备指令。", history_read=True)
    if named["power"] is goal:
        return chat_reply("目标灯已处于请求的状态。", history_read=True)
    signed = sign_named_room_power(policy, message, text, named, result, action="turn_on" if goal else "turn_off")
    extra = {} if receipt_out is None else {"receipt_out": receipt_out}
    if single_scene_power:
        extra["single_scene_power"] = True
    standalone = (direct and not restoring and receipt_out is None and not single_scene_power
                  and not message.startswith("cron:"))
    if standalone and power_delivery.active():
        extra["dashboard_power"] = True
        timings.update(power_delivery.inference_costs(result))
    # The interactive scene runner sets single_scene_power only for one
    # power change in the entire validated plan. Use its latest room read,
    # never the older selection frame. The field still checks live state
    # under its lock and the scene still requires a final whole-room read.
    scene_lamp = (single_scene_power and not direct and not restoring and receipt_out is not None
                  and not message.startswith("cron:"))
    if (standalone or scene_lamp) and _baseline_enabled(policy):
        from .lamp_score_receipt import bind_observation

        try:
            extra["lamp_baseline"] = bind_observation(policy["web_score_key_file"], snapshot, signed)
            if scene_lamp and on_power_sample is not None:
                extra["on_power_sample"] = on_power_sample
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            return chat_reply("本次灯态读数不完整或已过期，未发送设备指令。", history_read=True)
    return request_lamp(request, policy, message, history, text, room_named=named, absolute_goal=goal,
                        history_binding=identity, restoring=restoring, prepared_score=signed, timings=timings, **extra)


def lamp_preview_command(policy, row, devices, action, history):
    """Offer a new, explicit employee turn for the one lamp the model selected."""
    if (action not in ("turn_on", "turn_off") or row["product_type"] != 3 or row["online"] is not True
            or not policy.get("web_score_key_file")):
        return None
    opening = action == "turn_on"
    if row["state"].get("power") is not (not opening):
        return None
    if (row.get("demo_lamp") is True and policy.get("room_lamp_control") is True
            and sum(r.get("demo_lamp") is True for r in devices) == 1):
        if opening:
            return "打开办公室演示灯"
        if last_restore_ref(history):
            return DEMO_RESTORE
    if policy.get("room_named_lamp_control") is not True:
        return None
    alias = row.get("display_name")
    if not isinstance(alias, str) or sum(r.get("display_name") == alias for r in devices) != 1:
        return None
    from .lamp_score_receipt import named_command

    command = ("打开办公室" if opening else "关闭办公室") + alias
    if named_command(command) != (alias, opening) or command in DEMO_OPEN_REQUESTS:
        return None
    observed = read_status(policy, named_lamp=alias)
    if (not isinstance(observed, dict) or observed.get("bound") is not True
            or observed.get("power") is not (not opening)):
        return None
    if not opening and not last_restore_ref(history, observed.get("target_handle")):
        return None
    return command


def employee_text(content):
    """Match the DGX provider's text-block representation in current and saved turns."""
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                return None
            parts.append(part["text"])
        content = "\n".join(parts)
    if isinstance(content, str) and 1 <= len(content.strip()) <= 512:
        return content
    return None


def field_message_id(turn):
    occurrence = turn.additional_kwargs.get("mosswork_cron_occurrence")
    if occurrence is None:
        return turn.id
    if isinstance(occurrence, str) and re.fullmatch(r"[0-9a-f]{64}", occurrence):
        return "cron:" + occurrence
    return None


def preceding_batch(db, batch, policy, history):
    if len(history) >= 2 and isinstance(history[-1], AIMessage) and isinstance(history[-2], HumanMessage):
        return batch.reviewed_code(db, policy, field_message_id(history[-2]), history[-1].content)
    return None


def named_restore_ref(history, db, batch, policy, name, handle):
    def events():
        # Decode old confirmation messages only to recover past device receipts.
        # A new employee message cannot authorize a write through this reader.
        for index in range(len(history) - 1, -1, -1):
            turn = history[index]
            if isinstance(turn, HumanMessage):
                text = employee_text(turn.content)
                if text is None:
                    continue
                confirmed = re.fullmatch(r"确认批量 ([a-f0-9]{16})", text.strip())
                code = confirmed[1] if confirmed else None
                if text.strip() == "确认执行":
                    code = preceding_batch(db, batch, policy, history[:index])
                if not code and turn.id:
                    row = db.execute("SELECT code,plan FROM batches WHERE actor=? AND thread=? AND source=?",
                                     (policy["actor"], policy["thread"], field_message_id(turn))).fetchone()
                    if row and json.loads(row["plan"]).get("text") == text:
                        code = row["code"]
                if code:
                    item = batch.latest_item(db, policy, name, handle, code)
                    if item:
                        yield item["status"], item.get("restore_ref" if item["status"] == "applied" else "restore_for")
            else:
                yield lamp_history_event(turn, handle)
        item = batch.latest_item(db, policy, name, handle)
        if item:
            yield item["status"], item.get("restore_ref" if item["status"] == "applied" else "restore_for")

    return outstanding_lamp_open(events())


def room_sample_current(snapshot):
    observed = datetime.fromisoformat(snapshot["observed_at"])
    return -5 <= (datetime.now(timezone.utc) - observed).total_seconds() <= 30


def group_lamp_observations(policy, sample, rows, targets):
    """Resolve the selected lamps against one live catalog when the room reader omits bindings."""
    bindings = sample.get("lamp_bindings", {})
    missing = {m["name"] for m in targets if "name" in m and m["name"] not in bindings}
    if missing:
        catalog = read_status(policy, named_inventory=True)
        if (not isinstance(catalog, dict) or not room_sample_current(catalog) or not room_sample_current(sample)
                or datetime.fromisoformat(catalog["observed_at"]) < datetime.fromisoformat(sample["observed_at"])):
            raise ValueError("Lamp catalog is missing or stale")
        catalog_rows = {r["display_name"]: r for r in catalog["devices"]}
        bindings = {**catalog["lamp_bindings"], **bindings}
    observations = {}
    for target in targets:
        if "name" not in target:
            continue
        name = target["name"]
        row = rows[target["label"]]
        power = row["state"]["power"]
        if name in missing:
            other = catalog_rows[name]
            if other["online"] is not True or other["state"]["power"] is not power:
                raise ValueError("Room and named lamp observations differ")
        observations[name] = {**bindings[name], "name": name, "power": power, "online": row["online"]}
    return observations


def batch_readback(policy, plan, initial, read_options, verified_writes, *, earliest=None):
    from . import room_batch as batch

    targets = plan["members"]
    labels = list(dict.fromkeys(m["label"] for m in targets))
    report = dict(targets=len(targets), verified_writes=verified_writes, at_goal=None, status="unavailable")
    try:
        sample = read_status(policy, room=True, **read_options)
        if not isinstance(sample, dict) or not room_sample_current(sample):
            return report
        stamp = datetime.fromisoformat(sample["observed_at"])
        before = datetime.fromisoformat(initial["observed_at"])
        if stamp < before or ((verified_writes or earliest is not None) and stamp == before):
            return report
        if earliest is not None and stamp < earliest:
            return report
        if batch.members({**plan, "members": labels}, sample, policy) != targets:
            return report
        rows = {r["label"]: r for r in sample["devices"]}
        observations = group_lamp_observations(policy, sample, rows, targets)
        for target in targets:
            row = rows[target["label"]]
            if "name" in target:
                name = target["name"]
                if batch.lamp_reference(row, observations[name], policy) != plan["lamp_handles"][name]:
                    return report
        changed = 0
        if plan["action"] in ("turn_on", "turn_off"):
            selected = set(labels)
            new = batch.retained_lamp_power(sample, selected)
            if "devices" in initial:
                old = batch.retained_lamp_power(initial, selected)
                if old.keys() != new.keys():
                    return report
                changed = sum(new[key] != previous for key, previous in old.items())
                report.update(retained_lamps=len(old), retained_lamps_changed=changed)
            elif new:
                # Timestamp-only legacy snapshots cannot verify a lamp outside the plan.
                return report
        at_goal = batch.at_goal_count(plan, rows)
        report.update(observed_at=sample["observed_at"], at_goal=at_goal,
                      status="verified" if at_goal == len(targets) and not changed else "mismatch")
    except (KeyError, TypeError, ValueError, OSError, http.client.HTTPException):
        pass
    return report


def describe_batch_readback(report):
    if report["status"] == "unavailable":
        return f"已确认 {report['verified_writes']} 次写入，未取得可核对的整组最终读数。"
    text = f"整组最终读回：{report['at_goal']}/{report['targets']} 项处于目标状态。"
    if (report.get("write_receipts_complete") is False
            and report.get("field_group_status") != "previous_power_unresolved"):
        text += f"其中有 {report['verified_writes']} 项取得本次网关写入确认，整批执行结果待核对。"
    if report.get("retained_lamps_changed"):
        return text + f"清单外有 {report['retained_lamps_changed']} 盏灯的开关与操作前不同，请核对。"
    if report.get("retained_lamps"):
        return text + f"清单外 {report['retained_lamps']} 盏灯的开关与操作前一致。"
    return text


def dispatch_lamp_group(policy, code, text, members, score, *, on_ack=None, observation=None, on_partial=None):
    from .lamp_score_receipt import ROOM_LAMP_GOALS, ROOM_LAMP_GROUP, request_digest, sign, verify_lamp_group
    from .room_batch import LampGroupBlocked, LampGroupPending

    if policy["host"] not in LOCAL_HOSTS:
        raise ValueError("Expected local field service")
    context = request_digest(policy["actor"], policy["thread"], code, text)
    advice = {k: score[k] for k in ("mode", "model", "executed", "inference_ms")}
    advice.update(model_action=score["action"], members=members)
    domain = ROOM_LAMP_GOALS if score["action"] == "set_member_power" else ROOM_LAMP_GROUP
    signed = sign(policy["web_score_key_file"], advice, context, domain)
    verify_lamp_group(policy["web_score_key_file"], signed, context)
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": code, "text": text, "advice": signed}
    if observation is not None:
        from .lamp_score_receipt import bind_group_observation

        if on_ack is None or not _baseline_enabled(policy, group=True):
            raise ValueError("Group observations require a registered resident transport")
        body["group_baseline"] = bind_group_observation(policy["web_score_key_file"], observation, signed, score)
    conn = http.client.HTTPConnection(policy["host"], policy["port"], timeout=45)
    try:
        headers = {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"}
        if on_ack is not None:
            headers["X-Office-Observe-Power"] = "1"
            if on_partial is not None:
                headers["X-Office-Observe-Group"] = "1"
        conn.request("POST", "/absolute-lamp-group", json.dumps(body, ensure_ascii=False).encode(), headers)
        response = conn.getresponse()
        acknowledged = on_ack is not None and response.status == 200 and response.getheader("X-Office-Power-Ack") == "1"
        if acknowledged:
            # Progress is advisory. Always validate the individual receipts below.
            try:
                on_ack()
            except Exception:
                pass
        if (acknowledged and on_partial is not None
                and response.getheader("Content-Type") == "application/x-ndjson"):
            raw = response.readline(16385)
            if raw == b'{"stage":"group_partial"}\n':
                try:
                    on_partial()
                except Exception:
                    pass
                raw = response.readline(16385)
            if not raw.endswith(b"\n") or response.read(1):
                raise ValueError("Missing or ambiguous field group receipt")
            raw = raw[:-1]
        else:
            raw = response.read(16385)
        if response.status != 200 or len(raw) > 16384:
            raise ValueError("Missing field group receipt")
        result = json.loads(raw)
    finally:
        conn.close()
    if result == {"message": code, "status": "pending_reconciliation", "executed": None}:
        raise LampGroupPending("Field is reconciling this lamp group")
    if (isinstance(result, dict) and set(result) == {"message", "status", "blocked_member", "executed"}
            and result["message"] == code and result["status"] == "previous_power_unresolved"
            and result["executed"] is False):
        matched = [m for m in members if m["message"] == result["blocked_member"]]
        if len(matched) == 1:
            raise LampGroupBlocked(matched[0]["message"], matched[0]["name"])
        raise ValueError("Unknown blocked member")
    if (not isinstance(result, dict) or result.get("message") != code
            or result.get("status") not in ("verified", "requires_review")
            or not isinstance(result.get("members"), list) or len(result["members"]) != len(members)):
        raise ValueError("Unmatched group receipt")
    for expected, item in zip(members, result["members"]):
        goal = expected.get("goal", score["action"] == "turn_on")
        member_action = "keep" if expected["before"] is goal else ("turn_on" if goal else "turn_off")
        if (not isinstance(item, dict) or item.get("message") != expected["message"]
                or item.get("lamp_name") != expected["name"] or item.get("target_handle") != expected["handle"]
                or item.get("environment") not in ("office", "fixture") or item.get("requested_power") is not goal
                or item.get("model_action") != member_action):
            raise ValueError("Wrong group member receipt")
        status = item.get("status")
        if status == "power_observed":
            if (expected["before"] is goal or result.get("packet_acknowledged") is not True
                    or item.get("gateway_ack") is not True or item.get("executed") is not True
                    or item.get("power_after") is not goal):
                raise ValueError("Unverified group member write")
        elif status == "already_at_state":
            if expected["before"] is not goal or item.get("executed") is not False or item.get("power_after") is not goal:
                raise ValueError("Invalid unchanged group member")
        elif status != "pending_reconciliation" or item.get("executed") is not None:
            raise ValueError("Unknown group member status")
    complete = all(r["status"] != "pending_reconciliation" for r in result["members"])
    if complete != (result["status"] == "verified"):
        raise ValueError("Inconsistent group status")
    return result["members"]


def execute_room_batch(request, policy, reference, history, *, reviewed_plan, repeat=None):
    started = time.perf_counter()
    timing = {"entered_at_ms": time.time_ns() // 1_000_000, "verified_writes": 0}
    reply = _execute_room_batch(request, policy, reference, history, reviewed_plan, timing, started, repeat=repeat)
    timing["total_ms"] = round((time.perf_counter() - started) * 1000)
    reply.result[0].response_metadata["office_batch_timing"] = timing
    return reply


def _execute_room_batch(request, policy, reference, history, plan, timing, started, *, repeat=None):
    from contextlib import ExitStack, closing

    from . import room_batch as batch
    from .lamp_score_receipt import named_command

    with closing(batch.database()) as db, ExitStack() as resources:
        code = batch.start_confirmed(db, policy, reference, plan)
        if code is None:
            row = db.execute("SELECT plan FROM batches WHERE actor=? AND thread=? AND source=?",
                             (policy["actor"], policy["thread"], reference)).fetchone()
            saved = json.loads(row["plan"]) if row else {}
            report = saved.pop("final_readback", None)
            if report is not None and saved == plan:
                reply = chat_reply("这份批量指令已处理。上次回执：" + describe_batch_readback(report))
                reply.result[0].response_metadata["office_batch_readback"] = report
                return reply
            return chat_reply("这份批量指令已处理、已过期或属于另一会话。请核对原回执。")
        use_room_score = plan.get("decision_source") == "room" and plan["action"] in ("turn_on", "turn_off")
        read_options = {"room_properties": True} if use_room_score else {}
        # Use the original request from the employee's reviewed plan for every member score.
        # The field service separately validates the member command and its signed child ID.
        employee_text = plan.get("text")
        if not isinstance(employee_text, str) or not 1 <= len(employee_text.strip()) <= 512:
            batch.finish(db, code, "held")
            return chat_reply("未能核对这份清单的员工原话，整批未发送。")
        targets = plan["members"]
        labels = list(dict.fromkeys(m["label"] for m in targets))
        for attempt in range(2):
            read_stage = "room_read_ms" if attempt == 0 else "retry_room_read_ms"
            score_stage = "room_score_ms" if attempt == 0 else "retry_room_score_ms"
            if repeat is None:
                snapshot = timed_call(timing, read_stage, read_status, policy, room=True, **read_options)
            else:
                # No employee interaction or graph resume occurred. The field still
                # checks the signed preconditions and the final read stays independent.
                snapshot = repeat.snapshot
                timing["same_turn_group"] = True
            received_ns = time.perf_counter_ns()
            if not isinstance(snapshot, dict):
                batch.finish(db, code, "held")
                return chat_reply("确认时未取得新的房间读数，整批未发送。")
            try:
                decision = {**plan, "members": labels}
                refreshed = batch.members(decision, snapshot, policy)
                from . import office_scene_plan
                issue = (office_scene_plan.device_scope_issue(office_scene_plan.catalog(policy), employee_text, decision)
                         or batch.scope_issue(decision, snapshot, employee_text))
                if issue:
                    batch.finish(db, code, "held")
                    return chat_reply(issue)
                if refreshed != targets:
                    raise ValueError("Group membership changed")
                lights = plan["action"] in ("turn_on", "turn_off")
                goal = plan["action"] in ("turn_on", "close_contact")
                absolute = lights and snapshot.get("absolute_lamp_power") is True
                current = {r["label"]: r for r in snapshot["devices"]}
                observations = group_lamp_observations(policy, snapshot, current, targets)
                steps = []
                for item in targets:
                    row = current[item["label"]]
                    if lights:
                        name = item["name"]
                        cmd = employee_text
                        if not absolute:
                            cmd = ("打开办公室" if goal else "关闭办公室") + name
                            if named_command(cmd) != (name, goal) or cmd in DEMO_OPEN_REQUESTS:
                                raise ValueError("Lamp cannot be addressed by the legacy executor")
                        binding = snapshot.get("lamp_bindings", {}).get(name)
                        observed = observations[name]
                        if (not isinstance(observed, dict) or observed.get("bound") is not True
                                or observed.get("name") != name or observed.get("power") is not row["state"]["power"]):
                            raise ValueError("Unenrolled or ambiguous lamp")
                        handle = observed.get("target_handle")
                        if plan["lamp_handles"].get(name) != batch.lamp_reference(row, observed, policy):
                            raise ValueError("Different lamp than the reviewed binding")
                        if absolute and absolute_binding(policy, snapshot, row) is None:
                            raise ValueError("Absolute power scope changed")
                        restore = named_restore_ref(history, db, batch, policy, name, handle) if not (goal or absolute) else None
                        if not goal and not absolute and observed["power"] and not restore:
                            raise ValueError("No opening receipt for one of the lamps")
                        steps.append((name, cmd, restore, observed if binding is not None or use_room_score else None))
                    else:
                        name = item["label"] + "第" + item["channel"] + "路"
                        device = {7: "双路继电器", 13: "开关面板"}[row["product_type"]]
                        address = re.fullmatch(re.escape(device) + r"([1-9][0-9]?)", item["label"])
                        channel = int(item["channel"])
                        if not address or not 1 <= channel <= (2 if row["product_type"] == 7 else 6):
                            raise ValueError("Invalid registered channel address")
                        contact = (item["label"], device, int(address[1]), channel)
                        steps.append((name, contact, None, row["state"]["channel_power"][item["channel"]]))
            except (OSError, KeyError, TypeError, ValueError):
                batch.finish(db, code, "held")
                return chat_reply("有成员的绑定、当前读数或恢复回执不匹配，整批未发送。")
            group_score = None
            if use_room_score:
                try:
                    if not registered_model(request, policy) or not room_sample_current(snapshot):
                        raise ValueError("Group score needs the registered model and a fresh snapshot")
                    if repeat is None:
                        score_options = {}
                        if plan.get("room_history") is True:
                            events, latest = current_room_history(policy, snapshot, reference, history)
                            score_options = {"events": events, "latest": latest}
                        if "room_model_format" in plan:
                            score_options.update(room_capability_context(policy, employee_text))
                            score_options["reviewed_format"] = plan["room_model_format"]
                        group_score = timed_call(timing, score_stage, score_room, request, snapshot, employee_text,
                                                 require_groups=True, **score_options)
                    else:
                        group_score = repeat.score
                    if (group_score.get("target") != "group" or group_score.get("action") != plan["action"]
                            or group_score.get("group") != plan["group"]):
                        raise ValueError("Current room decision differs from employee review")
                    selected = batch.members(group_score, snapshot, policy)
                    if {m["label"]: m["name"] for m in selected} != {m["label"]: m["name"] for m in targets}:
                        raise ValueError("Current room targets differ from employee review")
                except (APIError, OSError, KeyError, TypeError, ValueError):
                    batch.finish(db, code, "held")
                    return chat_reply("复核整组时未取得与已确认清单一致的房间评分，整批未发送。")
            if not use_room_score or room_sample_current(snapshot):
                break
            # Only a slow, successful rescore can reach here. No field item has started.
            # Re-read all bindings and re-evaluate the original request once.
            if attempt == 1:
                batch.finish(db, code, "held")
                return chat_reply("两次整房评分结束后读数均已过期，整批未发送。")

        summaries = []
        successful = True
        pending_scores = {}
        if not lights and len(steps) > 1:
            contact_worker = ThreadPoolExecutor(max_workers=1)
            resources.callback(contact_worker.shutdown, wait=False, cancel_futures=True)

        def start_contact_score(index):
            # Only inference runs on the worker. The main loop saves the preceding
            # ACK and sibling readback before signing or dispatching another write.
            try:
                if room_sample_current(snapshot) and registered_model(request, policy):
                    _, (_, device, device_index, number), _, closed = steps[index]
                    observed = channel_observation(device, device_index, number, closed)
                    child = batch.child_id(code, index)
                    pending_scores[child] = contact_worker.submit(
                        copy_context().run, query_channel_model, request, employee_text, observed
                    )
            except Exception as exc:
                logging.getLogger(__name__).warning("Cannot start next contact score (%s)", type(exc).__name__)

        def score_next_lamp(index):
            _, cmd, _, observed = steps[index]
            if not observed or not observed.get("target_handle") or not room_sample_current(snapshot):
                return
            child = batch.child_id(code, index)
            try:
                pending_scores[child] = web_lamp_score(
                    request, policy, child, cmd, named=observed, employee_text=employee_text
                )
            except Exception as exc:
                # The previous lamp's POST is already in flight. Always collect that receipt.
                logging.getLogger(__name__).warning("Next lamp score unavailable (%s)", type(exc).__name__)
                pending_scores[child] = "本次未取得下一盏灯的 DGX 评分。"

        next_started = False
        group_packet = (absolute and group_score is not None and snapshot.get("group_lamp_power") is True
                        and len(steps) >= 2 and sum(step[3]["power"] is not goal for step in steps) >= 2)
        if repeat is not None and not group_packet:
            batch.finish(db, code, "held")
            return chat_reply("无法核对同一笔灯组操作，整批未发送。")
        earliest = None
        if group_packet:
            members = [{"name": name, "before": observed["power"], "handle": observed.get("target_handle"),
                        "message": batch.child_id(code, index)}
                       for index, (name, _, _, observed) in enumerate(steps)]
            with db:
                db.executemany("INSERT INTO batch_items VALUES (?,?,?)", [
                    (code, index, json.dumps({"message": m["message"], "status": "started"}))
                    for index, m in enumerate(members)])
            if repeat is not None:
                control = getattr(getattr(request, "runtime", None), "control", None)
                if (getattr(control, "drain_requested", False) or not registered_model(request, policy)
                        or batch.approved_repeat(policy, reference, plan, snapshot, group_score) != repeat):
                    with db:
                        db.execute("UPDATE batches SET state='held' WHERE code=? AND state='running'", (code,))
                        db.executemany("UPDATE batch_items SET data=? WHERE code=? AND seq=?", [
                            (json.dumps({"message": m["message"], "status": "not_dispatched", "executed": False}),
                             code, i) for i, m in enumerate(members)])
                    return chat_reply("灯组登记或本次读数已变化，整批未发送。")
            try:
                if not room_sample_current(snapshot):
                    raise ValueError("Group observation expired")
                elapsed_ms = (time.perf_counter_ns() - received_ns) // 1_000_000
                earliest = datetime.fromisoformat(snapshot["observed_at"]) + timedelta(milliseconds=elapsed_ms)
                if repeat is not None:
                    earliest = max(earliest, datetime.now(timezone.utc))
                dispatch = dispatch_lamp_group
                if repeat is not None and callable(getattr(getattr(request, "runtime", None), "stream_writer", None)):
                    dispatch_started = time.perf_counter()

                    def report_packet():
                        now = time.perf_counter()
                        timing["group_ack_ms"] = round((now - started) * 1000)
                        timing["group_dispatch_to_ack_ms"] = round((now - dispatch_started) * 1000)
                        device_progress(request, "power_ack")
                        power_delivery.group_ack(policy, reference, members, goal, timing)

                    def report_partial():
                        timing["group_partial_ms"] = round((time.perf_counter() - started) * 1000)
                        ticket = power_delivery.current_group(policy, reference)
                        if ticket is None or not ticket.detached:
                            device_progress(request, "group_partial")

                    dispatch = partial(dispatch, on_ack=report_packet, on_partial=report_partial)
                    if _baseline_enabled(policy, group=True):
                        dispatch = partial(dispatch, observation=snapshot)
                items = timed_call(timing, "group_dispatch_ms", dispatch, policy, code, employee_text,
                                   members, group_score)
            except batch.LampGroupBlocked as blocked:
                timing["field_group_status"] = "previous_power_unresolved"
                items = [blocked.item(m["message"]) for m in members]
            except batch.LampGroupPending as pending:
                timing["field_group_status"] = "pending_reconciliation"
                items = [pending.item(m["message"]) for m in members]
            except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException):
                items = [{"message": m["message"], "status": "pending_reconciliation", "executed": None}
                         for m in members]
            with db:
                db.executemany("UPDATE batch_items SET data=? WHERE code=? AND seq=?", [
                    (json.dumps(item, ensure_ascii=False), code, index) for index, item in enumerate(items)])
            for member, item in zip(members, items):
                if item["status"] == "power_observed":
                    summaries.append(member["name"] + " · 网关已确认并读回")
                    timing["verified_writes"] += 1
                elif item["status"] == "already_at_state":
                    summaries.append(member["name"] + " · 已是目标状态")
                elif item["status"] == "not_dispatched":
                    reason = "上次操作的网关确认与读回不一致，本次未发送" if item["blocked_here"] else "本次未发送"
                    summaries.append(member["name"] + " · " + reason)
                    successful = False
                else:
                    summaries.append(member["name"] + " · 执行结果待核对")
                    successful = False
            if timing["verified_writes"]:
                elapsed = round((time.perf_counter() - started) * 1000)
                timing.update(first_verified_write_ms=elapsed, last_verified_write_ms=elapsed)
        # A missing group receipt must never lead to individual dispatches.
        for index, (name, target, restore, room_observation) in enumerate(() if group_packet else steps):
            child = batch.child_id(code, index)
            missing_status = "unverified"
            observed = room_observation if room_observation is not None and room_sample_current(snapshot) else None
            if group_score is not None and observed is not None and observed["power"] is goal:
                save = batch.record if next_started else batch.insert_item
                save(db, code, index, {"message": child, "status": "already_at_state", "executed": False,
                                       "lamp_name": name, "power_after": goal, "observed_at": snapshot["observed_at"]})
                next_started = False
                summaries.append(name + " · 已是目标状态")
                continue
            if not next_started:
                batch.insert_item(db, code, index, {"message": child, "status": "started"})
            if lights:
                cmd = target
                # Score one member ahead after the current POST. Only this loop can send
                # another POST, after storing and checking the previous field receipt.
                next_score = None
                prepared = None
                if group_score is not None:
                    if observed is None:
                        batch.record(db, code, index, {"message": child, "status": "observation_failed"})
                        summaries.append(name + " · 房间读数已过期，停止后续项目")
                        successful = False
                        break
                    # Bind the genuine group decision to this reviewed member. The field
                    # executor still verifies the child, current power, and gateway receipt.
                    try:
                        prepared = sign_named_room_power(policy, child, cmd, observed, group_score)
                    except (OSError, KeyError, TypeError, ValueError):
                        batch.record(db, code, index, {"message": child, "status": "scoring_failed"})
                        summaries.append(name + " · 单项签名未通过，停止后续项目")
                        successful = False
                        break
                elif index + 1 < len(steps):
                    next_score = partial(score_next_lamp, index + 1)
                if absolute and observed is None:
                    observed = read_status(policy, named_lamp=name)
                    try:
                        reference = batch.lamp_reference(current[targets[index]["label"]], observed, policy)
                    except (OSError, KeyError, ValueError, TypeError):
                        reference = None
                    if not reference or reference != plan["lamp_handles"][name]:
                        batch.record(db, code, index, {"message": child, "status": "binding_changed"})
                        summaries.append(name + " · 现场绑定已变化，未发送")
                        successful = False
                        break
                if group_score is None and observed is not None:
                    prepared = pending_scores.pop(child, None)
                response = request_lamp(request, policy, child, history, cmd, room_named=observed,
                                        **({"absolute_goal": goal} if absolute else {}),
                                        restore_reference=restore, employee_text=employee_text,
                                        prepared_score=prepared,
                                        after_submit=next_score)
                output = response.result[0].content
                reason = getattr(response.result[0], "response_metadata", {}).get("office_batch_failure")
                if isinstance(reason, str) and reason in BATCH_STOP_REASONS:
                    missing_status = reason
            else:
                prepared = None
                future = pending_scores.pop(child, None)
                if future is not None:
                    try:
                        prepared = future.result()
                    except Exception as exc:
                        logging.getLogger(__name__).warning("Next contact score unavailable (%s)", type(exc).__name__)
                        prepared = {}
                    if not room_sample_current(snapshot):
                        # Obtain a new observation and score together before signing.
                        observed, prepared = None, None
                next_score = partial(start_contact_score, index + 1) if index + 1 < len(steps) else None
                output = score_channel_target(request, policy, employee_text, child, *target, goal,
                                              closed=observed, reviewed_member=True, prepared=prepared,
                                              after_submit=next_score)
            try:
                receipt = json.loads(output.rsplit("\n\n", 1)[-1])
                if (not isinstance(receipt, dict) or receipt.get("message") != child
                        or not isinstance(receipt.get("status"), str)):
                    raise ValueError("Different child receipt")
            except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                receipt = {"message": child, "status": missing_status}
            expected = ("power_observed" if absolute else ("applied" if goal else "restored")) if lights else "contact_observed"
            verified = (receipt.get("status") == expected and receipt.get("gateway_ack") is True
                        and receipt.get("executed") is True)
            if verified:
                # The field client has already validated the acknowledgement and target readback.
                # Timestamp its return before local SQLite persistence and UI rendering.
                elapsed = round((time.perf_counter() - started) * 1000)
                timing.setdefault("first_verified_write_ms", elapsed)
                timing["last_verified_write_ms"] = elapsed
                timing["verified_writes"] += 1
            # Commit the preceding verified result and the next intent before any
            # further field call. A stopped process never replays a running batch.
            next_started = verified and index + 1 < len(steps)
            batch.record(db, code, index, receipt, start_next=next_started)
            if verified:
                summaries.append(name + " · 网关已确认并读回")
            elif receipt.get("status") in ("already_at_state", "already_on") and receipt.get("executed") is False:
                summaries.append(name + " · 已是目标状态")
            else:
                reason = BATCH_STOP_REASONS.get(receipt.get("status"), BATCH_STOP_REASONS["unverified"])
                summaries.append(f"{name} · {reason}，停止后续项目")
                successful = False
                break
        report = None
        if successful or group_packet:
            report = timed_call(timing, "final_room_read_ms", batch_readback, policy, plan, snapshot,
                                read_options, timing["verified_writes"], earliest=earliest)
            if not successful:
                report["write_receipts_complete"] = False
                if report["status"] == "verified":
                    report["status"] = "pending_reconciliation"
                if "field_group_status" in timing:
                    report["field_group_status"] = timing["field_group_status"]
            with db:
                updated = db.execute(
                    "UPDATE batches SET state=?,plan=? WHERE code=? AND state='running'",
                    ("complete" if report["status"] == "verified" else "requires_review",
                     json.dumps({**plan, "final_readback": report}, ensure_ascii=False), code),
                )
                if updated.rowcount != 1:
                    raise ValueError("Group result could not be recorded")
        else:
            batch.finish(db, code, "requires_review")
        reply = chat_reply("批量操作回执\n" + "\n".join(summaries) +
                           (f"\n其余 {len(steps)-len(summaries)} 项未发送。" if len(summaries) < len(steps) else ""))
        if report is not None:
            reply.result[0].content += "\n" + describe_batch_readback(report)
            reply.result[0].response_metadata["office_batch_readback"] = report
        if group_score is not None:
            reply.result[0].response_metadata["office_batch_score"] = {
                "source": "approved_repeat" if repeat is not None else "reviewed_room", "model": group_score["model"],
                "inference_ms": group_score["inference_ms"], "observed_at": group_score["observed_at"],
                "selected_members": len(targets),
            }
        return reply


def finish_review(request, policy, message, text, history, saved, *, selection=None):
    from . import lamp_review

    if not registered_model(request, policy):
        return chat_reply("当前会话未连接登记的住宅模型。")
    plan = json.loads(saved["offer"])
    if "scene" in plan and saved["status"] == "claimed" and plan["raw_digest"] == lamp_review.raw_digest(text):
        from contextlib import closing

        from . import room_batch, room_scene

        with closing(room_batch.database()) as db:
            report = room_scene.previous(db, policy, message, plan["scene"])
        return scene_reply(plan["scene"], report) if report else chat_reply("这条场景请求已受理，现场结果待核对。")
    approved, status = lamp_review.decide(policy, message, saved, text)
    if not approved:
        return chat_reply(status)
    if "scene" in plan:
        return execute_scene(request, policy, message, text, history, plan["scene"],
                             selection=selection if plan.get("direct_scene") is True else None)
    if "batch" in plan:
        if policy.get("room_batch_control") is not True:
            return chat_reply("当前会话的批量控制授权已变更，整批未发送。")
        return execute_room_batch(request, policy, message, history, reviewed_plan=plan["batch"])
    snapshot = read_status(policy, room=True)
    if not isinstance(snapshot, dict):
        return chat_reply("确认后未取得新的房间读数，未发令。")
    rows = snapshot["devices"]
    matches = [r for r in rows if r["label"] == plan["label"] and r.get("display_name", r["label"]) == plan["name"]]
    if len(matches) != 1 or matches[0]["product_type"] != 3 or matches[0]["online"] is not True:
        return chat_reply("确认时未找到原来展示的在线灯具，未发令。")
    row = matches[0]
    if plan.get("absolute_off"):
        try:
            current = absolute_binding(policy, snapshot, row)
        except (KeyError, TypeError, ValueError, OSError):
            current = None
        if not current or current[0] != plan["binding"]:
            return chat_reply("确认时目标灯的现场绑定已变化，未发令。")
        return request_lamp(request, policy, message, history, text, room_named=current[1], absolute_off=True)
    # Re-derive the scoped field command and recovery reference from current enrollment.
    cmd = lamp_preview_command(policy, row, rows, plan["action"], history)
    if cmd is None or cmd != plan["command"]:
        return chat_reply("确认时灯态、现场授权或可恢复的操作已变化，未发令。")
    if plan["action"] == "turn_off" and last_restore_ref(history, plan["handle"]) != plan["restore_ref"]:
        return chat_reply("原开灯回执已发生变化，未发令。")
    if cmd in DEMO_OPEN_REQUESTS or cmd == DEMO_RESTORE:
        return request_lamp(request, policy, message, history, cmd, recheck_open=plan["action"] == "turn_on",
                            employee_text=text, room_power=row["state"]["power"], restore_reference=plan["restore_ref"])
    named = read_status(policy, named_lamp=plan["name"])
    if (not isinstance(named, dict) or not plan["handle"] or named.get("target_handle") != plan["handle"]
            or named.get("bound") is not True or named.get("power") is not row["state"]["power"]):
        return chat_reply("现场单灯绑定或开关读数已变化，未发令。")
    return request_lamp(request, policy, message, history, cmd, room_named=named, employee_text=text,
                        restore_reference=plan["restore_ref"])


def _scene_steps_input(frame):
    return "residential.scene.steps.v1\n" + json.dumps(frame, ensure_ascii=False)


def execute_scene(request, policy, message, text, history, proposal, *, selection=None, prepared_steps=None,
                  room_identity=None):
    from . import room_scene

    def score(frame):
        return json.loads(score_advice(request, _scene_steps_input(frame), text).text)

    def take_steps(frame):
        # Never use a prepared answer for a different model input or turn.
        model, source, raw, prompt, future = prepared_steps
        if (source != message or raw != text or request.model is not model or prompt != _scene_steps_input(frame)):
            raise ValueError("Prepared scene steps belong to a different request")
        joined = time.perf_counter_ns()
        advice, started, finished = future.result()
        owner = getattr(getattr(request, "runtime", None), "control", None)
        if (owner is None or getattr(owner, "drain_requested", False) or not registered_model(request, policy)
                or _load_binding() != policy or not _history_read_mode(policy, notice_only=True)
                or not room_sample_current(frame)):
            raise ValueError("Scene steps changed while awaiting the model")
        return advice, max(0, min(joined, finished) - started)

    pending = None

    def sample_room():
        marks = {}
        started = time.perf_counter()
        room = read_status(policy, room=True, room_properties=True, timing_out=marks)
        return room, marks, started, time.perf_counter()

    def start_readback():
        # Never start from ACK alone. The field must have checked the changed
        # power and unchanged brightness and temperature after the write.
        nonlocal pending
        if pending is None and not getattr(control, "drain_requested", False):
            try:
                pending = pool.submit(sample_room)
            except RuntimeError:
                pass  # A draining executor leaves the ordinary read in place.

    def write(child, snapshot, member, decision, *, single_power=False):
        nonlocal pending
        row, = (r for r in snapshot["devices"] if r["label"] == member["label"])
        receipt = {}
        if member["property"] == "power":
            if single_power:
                power_delivery.arm_scene(policy, message, child, proposal, row.get("display_name"), member["goal"])
            extras = {"on_power_sample": start_readback} if single_power and control is not None else {}
            try:
                room_power_turn(request, policy, child, text, history, snapshot, row, decision, member["goal"], {},
                                receipt_out=receipt, single_scene_power=single_power, **extras)
            finally:
                # A missing or invalid final receipt gets the ordinary
                # diagnostic read. A sample alone can never close a batch.
                if pending is not None and not room_scene.confirmed_member(child, member, receipt):
                    pending = None
        elif member["property"] == "position_percent":
            if policy.get("curtain_web_score_key_file"):
                execute_room_curtain(policy, child, text, snapshot, row, decision, request=request, receipt_out=receipt)
            else:
                reference = {"scene_id": proposal["scene_id"], "revision": proposal["plan_revision"],
                             "catalog_revision": proposal["catalog_revision"]}
                request_curtain_position(policy, child, text, member["goal"], field_scene=reference, receipt_out=receipt)
        else:
            execute_room_contact(policy, child, text, snapshot, row, decision, receipt_out=receipt)
        return receipt

    def write_lamps(packet, snapshot, jobs):
        devices = {row["label"]: row for row in snapshot["devices"]}
        members = []
        score = jobs[0][2]
        mixed = len({member["goal"] for _, member, _ in jobs}) > 1
        if mixed and snapshot.get("group_lamp_member_goals") is not True:
            raise ValueError("Field service does not support distinct lamp goals")
        for child, member, vote in jobs:
            row = devices[member["label"]]
            bound = absolute_binding(policy, snapshot, row)
            if (not bound or vote["target"] != row["label"]
                    or vote["action"] != ("turn_on" if member["goal"] else "turn_off")
                    or vote["observed_at"] != score["observed_at"]):
                raise ValueError("Scene lamp votes or live bindings disagree")
            _, named = bound
            members.append({"message": child, "name": named["name"], "handle": named.get("target_handle"),
                            "before": named["power"]})
            if mixed:
                members[-1]["goal"] = member["goal"]
        if (snapshot.get("group_lamp_power") is not True or not room_sample_current(snapshot)
                or not room_sample_current({"observed_at": score["observed_at"]})):
            raise ValueError("Missing current group capability, room observation or scene vote")
        return dispatch_lamp_group(policy, packet, text, members,
                                   {**score, "action": "set_member_power"} if mixed else score)

    last_sample = None

    def read(timings):
        nonlocal last_sample
        last_sample = read_once(timings)
        return last_sample

    def read_once(timings):
        nonlocal pending, room_identity
        if room_identity is not None:
            # room_scene calls read for the first time after the atomic batch claim.
            # No retry, next member or final read may consume this connection.
            identity, room_identity = room_identity, None
            if control is None or getattr(control, "drain_requested", False):
                raise ValueError("The original scene is no longer active")
            return read_status(policy, room=True, room_properties=True, timing_out=timings,
                               prepared_room=(identity, message))
        if pending is not None:
            # This one-shot future belongs to the only changing member of
            # this turn. A retry for timestamp ordering must read again.
            job, pending = pending, None
            joined = time.perf_counter()
            sample, marks, started, finished = job.result()
            if _load_binding() != policy:
                raise ValueError("Scene binding changed during readback")
            if joined - finished <= 1.0:
                timings.update(marks)
                timings["overlap_ms"] = round(max(0, min(joined, finished) - started) * 1000, 3)
                return sample
        return read_status(policy, room=True, room_properties=True, timing_out=timings)

    interactive = selection is not None and isinstance(message, str) and not message.startswith("cron:")
    control = _identity_control(request, policy, message) if interactive and selection.power_ordinal is not None else None

    def prepare_identity(child):
        # Stagger the two discovery probes. Once scoring has already finished,
        # only the fresh room check remains to overlap the field's own probe.
        # The timer cannot consume the vote or select a device.
        steps = prepared_steps[-1] if prepared_steps is not None else None
        ready = steps is not None and steps.done() and not steps.cancelled() and steps.exception() is None
        _start_identity(policy, child, control, .015 if ready else .045)

    # No thread is started unless the signed single-lamp path emits a sample.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="office-scene-readback") as pool:
        report = room_scene.run(policy, message, proposal, raw=text, read=read,
                                fresh=room_sample_current, score=score, write=write, write_lamps=write_lamps,
                                selection=selection, prepare_identity=prepare_identity if control is not None else None,
                                write_single_power=partial(write, single_power=True) if interactive else None,
                                early_score=take_steps if interactive and prepared_steps is not None else None)
    # The final room read is already ordered after the field response. Only
    # the owner of an accepted scene ACK may pass this evidence to a query.
    turn = power_delivery.current_scene(policy, message)
    if (turn is not None and report.get("complete") is True and last_sample
            and report.get("final_observed_at") == last_sample["observed_at"]):
        turn.scene_sensors = _sensor_sample(policy, last_sample)
    return scene_reply(proposal, report)


def scene_reply(proposal, report):
    if report["complete"]:
        if report["verified_writes"] == 0 and report.get("initially_at_goal") == report["targets"]:
            body = (f"「{proposal['name']}」的 {report['targets']} 项在执行前就已到位。"
                    f"再次读取确认 {report['at_goal']}/{report['targets']} 项到位，本次未发送设备指令。")
        else:
            body = (f"「{proposal['name']}」已完成。房间复读 {report['at_goal']}/{report['targets']} 项到位，"
                    f"其中 {report['verified_writes']} 项有本次写入的网关确认。")
    else:
        body = f"「{proposal['name']}」尚未完成。有 {report['verified_writes']} 项取得网关写入确认。"
        if report.get("device_reference_conflict"):
            body += "原请求还提到了具体设备，无法按整套场景处理。本次没有发送指令。"
        if report.get("field_group_status") == "pending_reconciliation":
            body += "现场控制服务已收到这批灯的请求，逐灯执行结果待核对。"
        if report.get("field_group_status") == "previous_power_unresolved":
            body += (f"{report['blocked_lamp']}上次操作的网关确认与读回不一致，"
                     "这批灯的指令未发送。请先核对该灯上次的操作记录。")
        if report.get("observation_order_failed"):
            body += "房间采样时间未能核实操作顺序，请核对现场状态。"
        if report.get("unverified_member") and report.get("field_group_status") != "previous_power_unresolved":
            pending = report.get("unverified_members") or [report["unverified_member"]]
            names = [m["label"] if m["channel"] is None else f"{m['label']}第 {m['channel']} 路" for m in pending]
            body += f"请核对{'、'.join(names)}的状态。"
        if report.get("at_goal") is not None:
            body += f"房间复读 {report['at_goal']}/{report['targets']} 项到位。"
        if report.get("other_properties_unchanged") is False:
            body += "场景目标之外的设备状态也有变化，请核对现场。"
        elif report.get("at_goal") == report["targets"] and report.get("status") == "requires_review":
            body += "读数已达到目标，但写入回执不完整，请勿重复执行。"
    reply = chat_reply(body)
    reply.result[0].response_metadata["office_scene"] = report
    return reply


def history_bindings(policy, snapshot):
    from .room_batch import lamp_reference

    bindings = {}
    for row in snapshot["devices"]:
        if row["product_type"] != 3:
            continue
        name = row.get("display_name")
        binding = snapshot.get("lamp_bindings", {}).get(name)
        if not binding or binding.get("bound") is not True:
            continue
        try:
            identity = lamp_reference(row, binding, policy)
        except (KeyError, ValueError, OSError):
            continue
        if identity in bindings:
            raise ValueError("Ambiguous lamp binding")
        bindings[identity] = row["label"]
    return bindings


def adjustment_help(row, about):
    name = row.get("display_name") or row["label"]
    state = row["state"] if row.get("online") is True else {}
    if row["product_type"] == 3 and about in ("dim", "brighten"):
        current = state.get("brightness_percent")
        prefix = f"{name}当前亮度为 {current}%。" if type(current) is int else ""
        return prefix + f"要调整亮度，请说要把{name}的亮度调到百分之多少。"
    if row["product_type"] == 3 and about in ("warmer", "cooler"):
        current = state.get("color_temperature_kelvin")
        prefix = f"{name}当前色温为 {current} K。" if type(current) is int else ""
        return prefix + f"要调整色温，请说出{name}的目标色温，单位为 K。"
    if row["product_type"] == 6 and about in ("position", "open", "close"):
        current = state.get("position_percent")
        prefix = f"{name}当前停在 {current}%。" if type(current) is int else ""
        return prefix + "要移动窗帘，请说出要停在哪个百分比位置。"
    if row["product_type"] in (7, 13) and about in ("close_contact", "open_contact"):
        return f"要操作{name}的触点，请指明第几路，以及要闭合还是断开。"
    if row["product_type"] in (7, 13) and about in ("backlight_on", "backlight_off"):
        return f"要调整{name}自身的背光，请指明要打开还是关闭背光。"
    return f"请说明想了解{name}的哪项操作。"


def current_room_history(policy, snapshot, message, history, *, connection=None):
    from . import room_power_history

    history_ids = dict.fromkeys(field_message_id(m) for m in history if isinstance(m, HumanMessage) and m.id)
    return room_power_history.observed(policy, message, history_ids, history_bindings(policy, snapshot),
                                       connection=connection)


# Remember only wire compatibility. Every request still gets a fresh score.
_ROOM_PROTOCOLS = {}
_ROOM_PROTOCOL_LOCK = threading.Lock()


def room_protocol_order(request, versions):
    model = getattr(request, "model", None)
    client = getattr(model, "root_client", None)
    url = getattr(client, "base_url", None)
    credential = getattr(client, "api_key", None)
    if not url or not isinstance(credential, str) or not credential:
        return None, versions
    key = (str(url), model.model_name, hashlib.sha256(credential.encode()).digest(), tuple(versions))
    with _ROOM_PROTOCOL_LOCK:
        saved = _ROOM_PROTOCOLS.get(key)
    if saved and time.monotonic() < saved[1]:
        preferred = saved[0]
        return key, [preferred] + [version for version in versions if version != preferred]
    return key, versions


def remember_room_protocol(key, version):
    with _ROOM_PROTOCOL_LOCK:
        if key not in _ROOM_PROTOCOLS and len(_ROOM_PROTOCOLS) >= 32:
            del _ROOM_PROTOCOLS[next(iter(_ROOM_PROTOCOLS))]
        _ROOM_PROTOCOLS[key] = (version, time.monotonic() + 60)


def room_capability_context(policy, text):
    context = {}
    if policy.get("registered_scenes"):
        from . import office_scene_plan
        context["catalog"] = office_scene_plan.catalog(policy)
    if policy.get("property_control") is True and policy.get("property_web_score_key_file"):
        from .lamp_score_receipt import brightness_mentions
        step = policy.get("brightness_step_pp", 10)
        if type(step) is not int or not 1 <= step <= 100:
            raise ValueError("Invalid registered brightness step")
        context["brightness"] = {"step_pp": step, "amounts": brightness_mentions(text)}
        if policy.get("lamp_kelvin_choices"):
            context["kelvin_choices"] = policy["lamp_kelvin_choices"]
    return context


def local_scene_name_review(request, policy, text, entry):
    """Review an exact catalog label only. None means a legacy model contract."""
    if not registered_model(request, policy):
        return None
    from .office_scene_plan import catalog

    visible = catalog(policy)
    if text != entry["name"] or visible["scenes"].count(entry) != 1:
        return False
    frame = "residential.scene.name_review.v1\n" + json.dumps(
        {"catalog": visible, "scene_id": entry["id"]}, ensure_ascii=False)
    try:
        answer = score_advice(request, frame, text)
    except BadRequestError as exc:
        if isinstance(exc.body, dict) and exc.body.get("message") == "unsupported residential observation schema":
            return None
        raise
    vote = json.loads(answer.text)
    if (not isinstance(vote, dict)
            or set(vote) != {"mode", "model", "revision", "scene_id", "purpose", "executed", "inference_ms"}
            or vote["mode"] != "advice" or vote["model"] != "home-decision-9b" or vote["executed"] is not False
            or vote["revision"] != visible["revision"] or vote["scene_id"] != entry["id"]
            or type(vote["inference_ms"]) is not int or vote["inference_ms"] < 0):
        return False
    return vote["purpose"] == "operate"


class _SceneVote(dict):
    """Keep the transport nonce outside the model response, prompt, and signed advice."""

    def __init__(self, vote, turn):
        super().__init__(vote)
        self.turn = turn


def initial_scene_vote(request, text, catalog, *, paired=False):
    """Ask only the catalog question that precedes the resident room decision."""
    turn = uuid.uuid4().hex if paired else None
    if turn is not None:
        catalog = {**catalog, "office_turn": turn}
    frame = "residential.scene.catalog.v1\n" + json.dumps(catalog, ensure_ascii=False)
    try:
        answer = score_advice(request, frame, text)
    except BadRequestError as exc:
        if isinstance(exc.body, dict) and exc.body.get("message") == "unsupported residential observation schema":
            # Older providers may support only the combined room contract.
            return None
        raise
    vote = json.loads(answer.text)
    if (not isinstance(vote, dict)
            or set(vote) != {"mode", "model", "revision", "action", "scene_id", "executed", "inference_ms"}
            or vote["mode"] != "advice" or vote["model"] != "home-decision-9b" or vote["executed"] is not False
            or vote["revision"] != catalog["revision"] or type(vote["inference_ms"]) is not int
            or vote["inference_ms"] < 0):
        raise ValueError("Scene response does not match this catalog")
    if vote["action"] == "run_scene":
        if vote["scene_id"] not in {item["id"] for item in catalog["scenes"]}:
            raise ValueError("Unregistered scene")
    elif vote["action"] not in ("delegate", "clarify_scene") or vote["scene_id"] is not None:
        raise ValueError("Unknown scene routing decision")
    return _SceneVote(vote, turn) if turn and vote["action"] == "delegate" else vote


def _parallel_read(policy, with_history):
    return (with_history and policy.get("registered_scenes") and policy.get("scene_booking")
            and policy.get("room_property_receipts") is True and policy.get("property_control") is True
            and policy.get("property_web_score_key_file") and policy.get("lamp_kelvin_choices")
            and not policy.get("legacy_field_transport") and policy.get("parallel_scene_read", True) is True)


def _load_binding(*, marks=None):
    path = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    if not path.is_file():
        return None
    if marks is not None:
        marks.append(time.perf_counter())
    content = path.read_bytes()
    if marks is not None:
        marks.append(time.perf_counter())
    return json.loads(content)


def _baseline_enabled(policy, *, group=False):
    """Opt in only for the matching installation, after its field service was upgraded."""
    if not _identity_enabled(policy):
        return False
    path = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    try:
        encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        name = "office-lamp-group-baseline.txt" if group else "office-lamp-baseline.txt"
        prefix = b"group-baseline-v1 " if group else b"baseline-v1 "
        expected = prefix + hashlib.sha256(encoded).hexdigest().encode()
        with path.with_name(name).open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except (OSError, ValueError, TypeError):
        return False


def _identity_enabled(policy):
    """Allow a local identity-only hint for exactly one installation."""
    if (policy.get("host") != "127.0.0.1" or policy.get("port") != 18770
            or not policy.get("service_key") or not policy.get("web_score_key_file")
            or not _parallel_read(policy, True)):
        return False
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    try:
        with binding.with_name("office-lamp-identity.txt").open("rb") as stream:
            data = stream.read(72)
        encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        return data == b"udp-v1 " + hashlib.sha256(encoded).hexdigest().encode()
    except (OSError, TypeError, ValueError):
        return False


def _hint_gateway(policy, message, control):
    """No utterance, target, action, score, or device command crosses this boundary."""
    try:
        if (getattr(control, "drain_requested", False) or not _identity_enabled(policy)
                or _load_binding() != policy):
            return
        body = {"actor": policy["actor"], "thread": policy["thread"], "message": message}
        headers = {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"}
        with closing(http.client.HTTPConnection("127.0.0.1", 18770, timeout=1)) as conn:
            conn.request("POST", "/prepare-lamp-identity", json.dumps(body), headers)
            conn.getresponse().read(128)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        # No retries. The normal control path obtains its own checks on a miss.
        return


def _identity_control(request, policy, message):
    control = getattr(getattr(request, "runtime", None), "control", None)
    if (control is None or getattr(control, "drain_requested", False) or not isinstance(message, str)
            or not 1 <= len(message) <= 200 or message.startswith("cron:")
            or not _identity_enabled(policy)):
        return None
    return control


def _skip_identity(outcome):
    if isinstance(outcome, _ScenePurpose):
        return True
    # Group writes cannot use single-lamp markers. Even a zero-delay timer
    # can occupy the private worker while a completed group is dispatched.
    # Never wait for advice here. The normal route still validates its result.
    if outcome is None or not outcome.done():
        return False
    if outcome.cancelled() or outcome.exception() is not None:
        return True
    result, _, _ = outcome.result()
    return result.get("target") == "group"


def _schedule_identity(request, policy, message, vote, *, score_started=None, outcome=None):
    if not vote or vote.get("action") != "delegate" or _skip_identity(outcome):
        return None
    control = _identity_control(request, policy, message)
    if control is None:
        return None
    # A paired vote has already evaluated purpose during the catalog call.
    # Its remaining room call can finish before the ordinary 350 ms timer.
    # Leave time for the probe within the same 250 ms field freshness limit.
    delay = .180 if isinstance(vote, _SceneVote) else .350
    lead = max(0, time.perf_counter() - score_started) if score_started is not None else 0
    return _start_identity(policy, message, control, max(0, delay - lead), outcome=outcome)


def _start_identity(policy, message, control, delay, *, outcome=None):
    def while_useful(*args):
        if not _skip_identity(outcome):
            _hint_gateway(*args)

    timer = threading.Timer(delay, _hint_gateway if outcome is None else while_useful, (policy, message, control))
    timer.daemon = True
    try:
        timer.start()
    except RuntimeError:
        return None
    return timer


def _can_prepare(policy, message, *, reading_during=None):
    """Read existing tables only. The normal route still owns the atomic claim."""
    from . import lamp_review

    key = policy["actor"], policy["thread"], message
    path = lamp_review._database().resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        # Keep a single snapshot while letting each arm use its own index.
        # A read may overlap its predecessor but must never replay that message.
        conflict = db.execute("""
            SELECT 1 FROM room_power_history WHERE actor=?1 AND thread=?2 AND message=?3
            UNION ALL
            SELECT 1 FROM room_power_history
            WHERE actor=?1 AND thread=?2 AND status='pending' AND message IS NOT ?4
            UNION ALL
            SELECT 1 FROM reviews WHERE actor=?1 AND thread=?2 AND message=?3
            LIMIT 1""", (*key, reading_during)).fetchone()
    return conflict is None


def _prepare_read(context, actor, thread, message, text, ref, observed, history_policy=None, on_vote=None):
    """Read and score the original request without preparing any device action."""
    try:
        checked = _checked_request(context, actor, thread, message, ref)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error, RuntimeError):
        # No I/O to the model or gateway yet. Let the normal route own errors.
        return None
    if checked is None:
        return None
    request, policy = checked
    timings, server = {}, {}
    if history_policy is not None:
        if history_policy != policy or not _history_read_mode(policy):
            return None
        timings["before_history"] = 1
    started = time.perf_counter()

    def notice(snapshot):
        # The authenticated consumer, never this worker, owns the live stream.
        observed.set_result((policy, request.model, text, snapshot, time.perf_counter()))

    pair = first_room_read(request, policy, text, timings, server, with_history=True, on_read=notice,
                           on_vote=on_vote)
    return policy, request.model, text, pair, timings, server, started, time.perf_counter()


def _checked_request(context, actor, thread, message, ref, *, reading_during=None):
    policy = _load_binding()
    if (not policy or actor != policy["actor"] or thread != policy["thread"]
            or policy.get("room_advice") is not True or not policy.get("web_score_key_file")
            or not (policy.get("room_lamp_control") is True or policy.get("room_named_lamp_control") is True)
            or not _parallel_read(policy, True) or policy.get("early_room_read", True) is not True
            or not _can_prepare(policy, message, reading_during=reading_during)):
        return None
    factory = context.model_factory
    if not ref:
        ref = factory.resolve_for_turn()
    if not ref or ref.rsplit("/", 1)[-1] != "home-decision-9b":
        return None
    model = factory.get_chat_model(ref)
    # Do not publish anything from a speculative worker. The real model
    # middleware owns the writer and reports only an accepted observation.
    request = SimpleNamespace(model=model)
    if not registered_model(request, policy):
        return None
    return request, policy


def _advice_enabled(policy):
    """Local deployment switch bound to the complete employee registration."""
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    try:
        with binding.with_name("office-lamp-advice.txt").open("rb") as stream:
            data = stream.read(80)
        encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        return data == b"advice-v1 " + hashlib.sha256(encoded).hexdigest().encode()
    except (OSError, ValueError, TypeError):
        return False


def _dashboard_read_registered(path, policy, digest):
    """Explicit release opt-in for the tested local dashboard and paired scorer."""
    status = policy.get("status")
    if (not isinstance(status, dict) or status.get("host") != "127.0.0.1" or status.get("port") != 18774
            or "model_endpoint_sha256" in policy or policy.get("early_room_read", True) is not True
            or not policy.get("actor") or not policy.get("thread") or not _identity_enabled(policy)):
        return False
    marker = path.with_name("office-lamp-dashboard.txt")
    if marker.is_symlink():
        return False
    # A different binding or plugin release must qualify independently.
    manifest = Path(__file__).with_name("plugin.yaml").read_bytes()
    expected = b"dashboard-v1 " + hashlib.sha256(manifest + b"\0" + digest).hexdigest().encode()
    with marker.open("rb") as stream:
        return stream.read(len(expected) + 1) == expected


def _history_read_mode(policy, *, paired_only=False, notice_only=False):
    """An explicit experiment always takes precedence, including on expiration."""
    path = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    flag = path.with_name("office-lamp-history-read.txt")
    try:
        encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest().encode()
        try:
            trial = flag.open("rb")
        except FileNotFoundError:
            if not flag.is_symlink() and _dashboard_read_registered(path, policy, digest):
                return "overlap"
            return False
        with trial as stream:
            modified = os.fstat(stream.fileno()).st_mtime_ns
            if not 0 <= time.time_ns() - modified < 600_000_000_000:
                return False
            marker = stream.read(96)
        if marker == b"notice-v1 " + digest:
            return "overlap"
        if notice_only:
            return False
        if marker == b"paired-v1 " + digest:
            return "overlap"
        if paired_only:
            return False
        if marker == b"overlap-v1 " + digest:
            return "overlap"
        if marker == b"live-v1 " + digest:
            return "live"
        return "history" if marker == b"history-v1 " + digest else False
    except (OSError, ValueError, TypeError):
        return False


def _offer_enabled(policy, overlap):
    return _history_read_mode(policy) == "overlap" if overlap else _advice_enabled(policy)


def _score_key(snapshot, text, vote, options):
    # The order of history entries, labels, and options matters to the model.
    # Keep this private to a single authenticated message and control object.
    inputs = json.dumps([snapshot, text, vote, options], ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(inputs.encode()).digest()


def _score_options(policy, events, latest, context):
    return dict(require_groups=policy.get("room_batch_control") is True, events=events, latest=latest,
                legacy_writer=policy.get("legacy_field_transport") is True, **context)


def _thread_cpu():
    try:
        return time.thread_time()
    except (AttributeError, OSError, NotImplementedError):
        return None


def _binding_costs(finished, resumed, marks, binding_end, cpu_start, cpu_end):
    """Partition score_binding_ms using its original clock and rounding boundaries."""
    if len(marks) != 4:
        return {}
    start, key, stat, read, policy, end = (
        max(0, round(1000 * (t - finished))) for t in (resumed, *marks, binding_end)
    )
    costs = {
        "score_key_ms": key - start,
        "score_binding_stat_ms": stat - key,
        "score_binding_read_ms": read - stat,
        "score_binding_decode_ms": policy - read,
        "score_model_check_ms": end - policy,
    }
    # Thread CPU is an independent, sometimes coarse clock. Never count it
    # as extra wall time or infer the cause of a pause from it alone.
    if cpu_start is not None and cpu_end is not None and cpu_end >= cpu_start:
        costs["score_binding_cpu_ms"] = round(1000 * (cpu_end - cpu_start))
    return costs


def _score_join_costs(finished, context_start, ids_end, context_end, resumed, binding_end, claim_end, started):
    """Split the pause between votes, omitting work already hidden by the first vote."""
    # Round cumulative boundaries once so individual sub-ms calls cannot inflate the gap.
    offsets = [max(0, round(1000 * (t - finished))) for t in
               (context_start, ids_end, context_end, resumed, binding_end, claim_end, started)]
    return {
        "score_context_ms": round(1000 * (context_end - context_start)),
        "score_context_hidden_ms": round(1000 * max(0, min(context_end, finished) - context_start)),
        "after_scene_ms": offsets[-1],
        "score_start_lag_ms": offsets[0],
        "score_ids_tail_ms": offsets[1] - offsets[0],
        "score_history_tail_ms": offsets[2] - offsets[1],
        "score_resume_ms": offsets[3] - offsets[2],
        "score_binding_ms": offsets[4] - offsets[3],
        "score_conflict_check_ms": offsets[5] - offsets[4],
        "score_handoff_ms": offsets[6] - offsets[5],
    }


def _single_power_ready(snapshot, result):
    """Only advance an existing identity check for a scored change to one bound lamp."""
    if (result.get("mode") != "advice" or result.get("model") != "home-decision-9b"
            or result.get("executed") is not False or result.get("observed_at") != snapshot.get("observed_at")
            or result.get("action") not in ("turn_on", "turn_off") or not result.get("target")
            or result["target"] in ("group", "scene", "room") or snapshot.get("absolute_lamp_power") is not True
            or any(k in result for k in ("room_brightness", "room_kelvin", "same_lamp_open",
                                         "room_backlight", "room_contact", "curtain_position"))):
        return False
    lamps = [row for row in snapshot["devices"] if row["label"] == result["target"]]
    if len(lamps) != 1:
        return False
    lamp = lamps[0]
    name = lamp.get("display_name")
    return (lamp.get("product_type") == 3 and lamp.get("online") is True and bool(name)
            and lamp["state"].get("power") is (result["action"] == "turn_off")
            and snapshot.get("lamp_bindings", {}).get(name, {}).get("bound") is True)


class _ScenePurposeStopped(Exception):
    """A dashboard turn stopped after beginning its purpose check."""


class _TextPurpose:
    """Pure original-text score owned by one catalog vote and one dashboard read."""

    def __init__(self, vote, cancel, future):
        self.vote, self.cancel, self.future = vote, cancel, future

    def consume(self, vote):
        result = self.future.result()
        if self.vote is not vote or self.cancel.is_set():
            raise ValueError("Scene purpose ownership changed")
        return result


class _ScenePurpose(Future):
    """Read-only model results for one authenticated turn. No execution authority."""

    name_vote = None
    steps = None
    receiver = None
    room_identity = None
    prepared_interval = None
    purpose_cancel = None

    def prepare_reader(self, policy, message, snapshot, vote, current):
        from . import office_scene_plan, room_scene

        if (not _room_identity_enabled(policy) or not policy.get("direct_scene_approvals")
                or message.startswith("cron:")):
            return
        try:
            proposal, selection = room_scene.offer_and_frame(policy, snapshot, {**vote, "target": "scene"})
            if (selection.power_ordinal is not None and office_scene_plan.approved_directly(policy, proposal)
                    and current()):
                self.room_identity = _RoomIdentity(policy, message)
        except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
            # A failure to send a speculative hint leaves the normal check intact.
            return

    def publish(self, decision, request, policy, text, vote, options, current, *, message=None, snapshot=None):
        finished = time.perf_counter()
        if (decision[0] == "hold" and options["require_groups"] and policy.get("direct_scene_approvals")
                and len(options["catalog"]["scenes"]) == 1):
            entry, = options["catalog"]["scenes"]
            if entry["id"] == vote["scene_id"] and text == entry["name"]:
                key = office_booking.pending_local_review_key(text, entry, policy)
                if key is not None and current():
                    self.name_vote = (key, Future())
        if (message and options["require_groups"] and (decision[0] == "operate" or self.name_vote is not None)
                and current()):
            self.prepare_reader(policy, message, snapshot, vote, current)
        # The original purpose is available even if the main route resolves a
        # pending booking or returns early without ever needing a name review.
        self.set_result((decision, finished))
        if self.name_vote is not None:
            _, pending = self.name_vote
            try:
                began = time.perf_counter()
                result = local_scene_name_review(request, policy, text, entry)
                pending.set_result((result, began, time.perf_counter()))
                return result is True
            except BaseException as exc:
                pending.set_exception(exc)
                if not isinstance(exc, Exception):
                    raise
        return decision[0] == "operate"

    def prepare_steps(self, request, policy, message, text, vote, options, snapshot, current, attach):
        """Ask the same model question early, without claiming or starting the scene."""
        from . import office_scene_plan, room_scene

        if (not options["require_groups"] or not policy.get("direct_scene_approvals")
                or not policy.get("status") or message.startswith("cron:") or not current()):
            return
        try:
            proposal, selection = room_scene.offer_and_frame(policy, snapshot, {**vote, "target": "scene"})
            if (not selection.frame["steps"] or not office_scene_plan.approved_directly(policy, proposal)
                    or office_scene_plan.scene_scope_issue(proposal["name"], text, snapshot)):
                return
            prompt = _scene_steps_input(selection.frame)
        except (KeyError, TypeError, ValueError, OSError):
            # No model call was started. The normal route must still rebuild
            # the plan against its live registration or decline the request.
            return
        future = Future()
        if not current() or not attach((request.model, message, text, prompt, future)):
            return
        try:
            began = time.perf_counter_ns()
            advice = json.loads(score_advice(request, prompt, text).text)
            future.set_result((advice, began, time.perf_counter_ns()))
        except BaseException as exc:
            future.set_exception(exc)
            if not isinstance(exc, Exception):
                raise

    def review(self, timings, request, policy, text, entry, snapshot, control):
        if self.name_vote is None:
            return timed_call(timings, "scene_name_model", local_scene_name_review, request, policy, text, entry)
        key, pending = self.name_vote
        joined = time.perf_counter()
        result, began, finished = pending.result()
        timings["scene_name_prepared_ms"] = round(1000 * (finished - began))
        timings["scene_name_overlap_ms"] = round(1000 * max(0, min(joined, finished) - began))
        if (getattr(control, "drain_requested", False) or not registered_model(request, policy)
                or _load_binding() != policy or not _history_read_mode(policy, notice_only=True)
                or not room_sample_current(snapshot) or office_booking._review_key(text, entry, policy) != key):
            raise ValueError("Scene name context changed")
        return result


def _purpose_candidate(policy, vote, options, overlap):
    if (not overlap or not policy.get("scene_booking") or not _history_read_mode(policy, notice_only=True)
            or options["legacy_writer"] or vote.get("action") != "run_scene"
            or vote.get("mode") != "advice" or vote.get("executed") is not False
            or vote.get("model") != "home-decision-9b"):
        return False
    catalog = options.get("catalog")
    return bool(catalog and catalog["revision"] == vote["revision"]
                and sum(item["id"] == vote["scene_id"] for item in catalog["scenes"]) == 1)


def _resolve_scene_purpose(request, policy, text, message, snapshot, vote, options, timings,
                           purpose_offer, text_purpose):
    """Join only the score belonging to this message, after normal booking resolution."""
    joined = time.perf_counter()
    prepared_interval = None
    if purpose_offer is not None:
        offered, outcome = purpose_offer
        (purpose, _), finished = outcome.result()
        if outcome.purpose_cancel is not None and outcome.purpose_cancel.is_set():
            raise ValueError("Scene purpose cancelled")
        prepared_interval = outcome.prepared_interval
        began = offered
    else:
        # The foreground graph can take the read before a history offer exists.
        # Only an original-text purpose follows it. No name, device or step decision can.
        answer = None
        if text_purpose is not None:
            if (getattr(request.runtime.control, "drain_requested", False)
                    or not _purpose_candidate(policy, vote, options, True)):
                raise ValueError("Scene purpose no longer active")
            answer = text_purpose.consume(vote)
        if answer is None:
            purpose, _ = scoped_operation(timed_call(timings, "scene_request_purpose", scoped_advice,
                                                     request, policy, text, message))
            return purpose
        (purpose, _), began, finished = answer
        prepared_interval = began, finished
        offered = joined
    if (getattr(request.runtime.control, "drain_requested", False)
            or not registered_model(request, policy) or _load_binding() != policy
            or not _history_read_mode(policy, notice_only=True) or not room_sample_current(snapshot)):
        raise ValueError("Scene purpose context changed")
    if prepared_interval is not None:
        began, finished = prepared_interval
        timings["scene_purpose_prepared"] = 1
        timings["scene_purpose_lead_ms"] = round(1000 * max(0, min(finished, offered) - began))
    timings["scene_request_purpose"] = round(1000 * (finished - began))
    timings["scene_purpose_overlap_ms"] = round(1000 * max(0, min(joined, finished) - began))
    return purpose


class _EarlyRead:
    """One short-lived, single-consumer slot for the bound office conversation."""

    def __init__(self):
        self.lock = threading.Lock()
        self.slot = None
        self.pending = None
        self.graph_notice = None
        self.live_slot = None
        self.live_lag_ms = None
        self.live_after_hook = False
        self.power_slot = None
        self.dashboard_notice = False
        self.advice = None
        self.identity_timer = None
        self.identity_started = None
        self.identity_probe = None
        self.identity_from_score = False

    def _clear_identity(self):
        # Caller owns the slot lock. A fired timer must still win that lock
        # against take/discard before it can send an identity-only request.
        if self.identity_timer is not None:
            self.identity_timer.cancel()
        self.identity_timer = self.identity_started = self.identity_probe = None
        self.identity_from_score = False

    def _arm_identity(self, cancel, future):
        """Only the admitted graph may overlap a gateway check with its own work."""
        try:
            prepared = future.result()
            if not prepared:
                return
            policy, _, _, (snapshot, vote), _, _, _, finished = prepared
            if (not isinstance(vote, _SceneVote) or vote.get("action") != "delegate"
                    or not isinstance(snapshot, dict) or cancel.is_set()):
                return
            # Leave headroom for graph work and transport. Starting 200 ms
            # after the vote expired the field's 250 ms hint on slow joins.
            delay = max(0, finished + .250 - time.perf_counter())
            with self.lock:
                slot = self.slot
                if slot is None or slot[2] is not future or cancel.is_set():
                    return
                # A short resident-model call can already be finished when
                # the graph admits this message. Never start from history alone.
                outcome = self.advice[3] if self.advice else None
                self.identity_probe = (slot, cancel, policy, snapshot)
                if (outcome is not None and outcome.done() and not outcome.cancelled()
                        and outcome.exception() is None and _single_power_ready(snapshot, outcome.result()[0])):
                    delay = 0
                    self.identity_from_score = True
                timer = threading.Timer(delay, self._probe_identity, self.identity_probe)
                timer.daemon = True
                self.identity_timer = timer
                timer.start()
        except Exception:
            return  # A missing hint leaves the regular turn unchanged.

    def _scored_identity(self, outcome, snapshot, result):
        # Only the admitted graph can have installed this probe. The score
        # worker has already handed off its result. Neither timer nor callback
        # can reserve a second probe or delay the thread consuming the score.
        try:
            with self.lock:
                probe = self.identity_probe
                if (not probe or self.identity_started is not None or probe[3] is not snapshot
                        or not self.advice or self.advice[3] is not outcome
                        or not _single_power_ready(snapshot, result)):
                    return
            self._probe_identity(*probe, scored=True)
        except Exception:
            return  # Optional hint only. The normal turn owns every device check.

    def _probe_identity(self, slot, cancel, policy, snapshot, *, scored=False):
        control, message, _, _ = slot
        with self.lock:
            if (self.slot is not slot or self.advice is None or cancel.is_set()
                    or self.identity_started is not None):
                return
        try:
            if (not _history_read_mode(policy, notice_only=True) or not _identity_enabled(policy)
                    or _load_binding() != policy or not _can_prepare(policy, message)
                    or not room_sample_current(snapshot)):
                return
        except (OSError, sqlite3.Error, TypeError, KeyError, ValueError):
            return
        with self.lock:
            if (self.slot is not slot or self.identity_started is not None or cancel.is_set()
                    or self.advice is None or _skip_identity(self.advice[3])
                    or getattr(control, "drain_requested", False)):
                return
            self.identity_started = time.perf_counter()
            self.identity_from_score |= scored
        # No utterance, device or action. The field validates both identities
        # on use or repeats the checks itself if the hint missed its window.
        _hint_gateway(policy, message, control)

    def _catalog_ready(self, observed, request, policy, text, catalog, vote):
        """Use the idle second reader for a text-only purpose while the room is still loading."""
        if (not vote or vote.get("action") != "run_scene" or observed.done()
                or policy.get("room_batch_control") is not True or not policy.get("direct_scene_approvals")
                or len(catalog["scenes"]) != 1 or catalog["scenes"][0]["name"] != text):
            return

        def eligible():
            # Under the slot lock. Never enqueue behind an already running history worker.
            return (pending is not None and self.pending is pending and pending.observed is observed
                    and pending.overlap and pending.ticket.armed and pending.ticket.signal is not None
                    and callable(getattr(pending.ticket, "recent_ids", None))
                    and not pending.ticket.power.cancel.is_set() and not observed.done()
                    and type(pending.message) is str and 1 <= len(pending.message) <= 200
                    and not pending.message.startswith("cron:"))

        def ask():
            with self.lock:
                if not eligible():
                    return None
            try:
                options = dict(legacy_writer=policy.get("legacy_field_transport") is True, catalog=catalog)
                if (not _purpose_candidate(policy, vote, options, True) or _load_binding() != policy
                        or not registered_model(request, policy) or not _can_prepare(policy, pending.message)):
                    return None
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error):
                return None
            with self.lock:
                if not eligible():
                    return None
            began = time.perf_counter()
            decision = scoped_operation(_model_purpose(request, text))
            return decision, began, time.perf_counter()

        with self.lock:
            pending = self.pending
            if eligible():
                # This future travels only with the same private read, not the prompt or the vote.
                observed.scene_purpose = _TextPurpose(
                    vote, pending.ticket.power.cancel, pending.pool.submit(copy_context().run, ask))

    def before_history(self, context, actor, thread, message, text, ref):
        """Start only authenticated reads and text scoring, with no history or writer."""
        if context is None or not message or not ref or employee_text(text) != text or not text:
            return None
        policy = _load_binding()
        if not policy or actor != policy["actor"] or thread != policy["thread"]:
            return None
        mode = _history_read_mode(policy)
        if not mode:
            return None
        loop = asyncio.get_running_loop()
        with self.lock:
            if self.slot or self.pending:
                return None
            pool = ThreadPoolExecutor(max_workers=2 if mode == "overlap" else 1, thread_name_prefix="office-read")
            try:
                observed = Future()
                future = pool.submit(copy_context().run, _prepare_read, context, actor, thread,
                                     message, text, ref, observed, policy, partial(self._catalog_ready, observed))
                pending = SimpleNamespace(context=context, actor=actor, thread=thread, message=message,
                                          text=text, ref=ref, pool=pool, future=future, observed=observed,
                                          live=mode in ("live", "overlap"), overlap=mode == "overlap")
                self.pending = pending
                close = partial(self._release, pending)
                pending.ticket = SimpleNamespace(signal=None, armed=False, announced=None)
                if pending.live and _history_read_mode(policy, notice_only=True):
                    close.bind_read_notice = partial(self._bind_notice, pending)
                    close.arm_read_notice = partial(self._arm_notice, pending, loop)
                    close.supports_power_receipt = True
                    close.supports_group_receipt = True
                    close.supports_history_hint = pending.overlap
                loop.call_later(3, close)
                return close
            except BaseException:
                self.pending = None
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def _bind_notice(self, pending, signal):
        # This capability belongs to exactly one authenticated dashboard turn.
        # The read worker cannot invoke it. Only the graph owner may signal.
        with self.lock:
            if (self.pending is not pending or pending.ticket.signal is not None
                    or not callable(signal)):
                return False
            pending.ticket.signal = signal
            return True

    def _arm_notice(self, pending, loop, cancel, *, offer_power=None, recent_ids=None, offer_group=None):
        # Only the normalized, authenticated stream owns a cancellation event.
        if (asyncio.get_running_loop() is not loop or not isinstance(cancel, asyncio.Event)
                or cancel.is_set()):
            return False
        with self.lock:
            if self.pending is not pending or not pending.ticket.signal or pending.ticket.armed:
                return False
            pending.ticket.armed = True
            if callable(offer_power):
                pending.ticket.power = power_delivery.PowerTurn(
                    (pending.actor, pending.thread, pending.message), offer_power, cancel, offer_group=offer_group)
                if pending.overlap and callable(recent_ids):
                    pending.ticket.recent_ids = recent_ids

        def ready(_):
            try:
                loop.call_soon_threadsafe(self._before_graph, pending, cancel)
            except RuntimeError:
                pass  # The owner has already closed the loop.

        pending.observed.add_done_callback(ready)
        return True

    def _before_graph(self, pending, cancel):
        # Never publish from a worker or wait for the scene vote. Once the
        # graph joins, the original graph consumer owns progress as usual.
        with self.lock:
            if self.pending is not pending or cancel.is_set() or pending.ticket.announced is not None:
                return
        try:
            checked = _checked_request(pending.context, pending.actor, pending.thread, pending.message, pending.ref)
            if checked is None:
                return
            request, policy = checked
            now = time.perf_counter()
            if (not _history_read_mode(policy, notice_only=True)
                    or not self._matches_notice(pending.observed, request, policy, pending.text, None, now)):
                return
            ready = pending.observed.result()[-1]
            with self.lock:
                if self.pending is not pending or cancel.is_set():
                    return
                signal = pending.ticket.signal
            if signal is not None and signal() is True:
                # start() and this synchronous registration run on the owner loop.
                pending.ticket.announced = now, round(1000 * (now - ready))
                # A verified stream may supply a bounded hint from its own
                # dashboard history. No message content or graph writer follows it.
                if getattr(pending.ticket, "recent_ids", None) is not None:
                    with self.lock:
                        if self.pending is pending and not cancel.is_set():
                            pending.ticket.prefetch = pending.pool.submit(
                                copy_context().run, self._offer,
                                (None, pending.message, pending.future, pending.observed),
                                None, True, pending)
        except Exception:
            return  # The ordinary graph owns all failures and the final answer.

    def _release(self, pending):
        with self.lock:
            pending.ticket.signal = None
            if self.pending is pending:
                self.pending = None
            if self.slot and self.slot[2] is pending.future:
                self._clear_identity()
                self.slot = None
                self.power_slot = None
                self.live_slot = None
                self.graph_notice = None
                self.advice = None
        pending.pool.shutdown(wait=False)

    def power_ticket(self, control):
        with self.lock:
            if self.slot and self.slot[0] is control:
                ticket, self.power_slot = self.power_slot, None
                return ticket

    def discard(self, control):
        with self.lock:
            if self.slot and self.slot[0] is control:
                self._clear_identity()
                self.slot = None
                self.power_slot = None
                self.live_slot = None
                self.graph_notice = None
                self.advice = None

    def start(self, context, state, runtime):
        control = getattr(runtime, "control", None)
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if (control is None or getattr(control, "drain_requested", False) or context is None
                or not isinstance(last, HumanMessage) or not last.id
                or last.additional_kwargs.get("mosswork_cron_occurrence") is not None):
            return
        cfg = runtime_config(SimpleNamespace(runtime=runtime)).get("configurable") or {}
        text = employee_text(last.content)
        if (cfg.get("user") is None or not cfg.get("thread_id") or text is None
                or cfg.get("mosswork_cron_occurrence") is not None):
            return
        loop = asyncio.get_running_loop()
        with self.lock:
            if self.slot:
                return
            pending = self.pending
            if pending is not None:
                if (pending.context is not context or pending.actor != str(cfg["user"])
                        or pending.thread != str(cfg["thread_id"]) or pending.message != last.id
                        or pending.text != text or (cfg.get("model") or pending.ref) != pending.ref):
                    return
                self.pending = None
                pool = pending.pool
            else:
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="office-read")
            try:
                if pending is not None:
                    observed, future = pending.observed, pending.future
                else:
                    observed = Future()
                    future = pool.submit(copy_context().run, _prepare_read, context, str(cfg["user"]),
                                         str(cfg["thread_id"]), last.id, text, cfg.get("model"), observed)
                self.slot = control, last.id, future, observed
                self.power_slot = getattr(pending.ticket, "power", None) if pending is not None else None
                probe_cancel = self.power_slot.cancel if (
                    self.power_slot is not None and pending.overlap
                    and callable(getattr(pending.ticket, "recent_ids", None))
                ) else None
                self.graph_notice = None
                self.live_lag_ms = None
                self.live_after_hook = False
                self.dashboard_notice = False
                ticket_hint = pending.ticket if pending is not None and pending.live else None
                ticket = ticket_hint
                if ticket is not None and ticket.announced is not None:
                    self.graph_notice, self.live_lag_ms = ticket.announced
                    self.dashboard_notice = True
                    ticket = None
                self.live_slot = (ticket, copy_context(), context, state, runtime) if ticket is not None else None
                self.advice = getattr(ticket_hint, "advice", None)
                loop.call_later(3, self.discard, control)
                # The optional second worker can prepare read-only context
                # after observation. Only a completed scene vote can delegate.
                if getattr(ticket_hint, "prefetch", None) is None:
                    pool.submit(copy_context().run, self._offer, self.slot, tuple(messages[:-1]),
                                pending is not None and pending.overlap)
            finally:
                pool.shutdown(wait=False)
        if probe_cancel is not None:
            future.add_done_callback(partial(self._arm_identity, probe_cancel))
        if ticket is not None:
            # Do not attach the graph state or writer to the worker's future.
            # A delayed callback carries only a ticket for this exact turn.
            def ready(_):
                try:
                    loop.call_soon_threadsafe(self._announce, ticket)
                except RuntimeError:
                    pass  # The owner has already closed the loop.

            observed.add_done_callback(ready)

    def _announce(self, ticket):
        with self.lock:
            live = self.live_slot
            if live is None or live[0] is not ticket:
                return
        _, graph, context, state, runtime = live
        graph.run(self.report_before_model, context, state, runtime, live=live)

    def _owns_offer(self, slot, pending):
        # Called under the slot lock. The exact same observation future
        # follows the authenticated request across the graph hand-off.
        if pending is None:
            return self.slot is slot and not getattr(slot[0], "drain_requested", False)
        if pending.ticket.power.cancel.is_set():
            return False
        if self.pending is pending:
            return True
        return (self.slot is not None and self.slot[2] is pending.future
                and not getattr(self.slot[0], "drain_requested", False))

    def _can_finish_scene(self, slot, pending, outcome):
        # Under the slot lock. Once the graph takes this exact model result,
        # only its still-active consumer may receive a late steps score.
        if self._owns_offer(slot, pending):
            return True
        return (outcome.receiver is not None and self.slot is None and self.pending is None
                and not getattr(outcome.receiver, "drain_requested", False)
                and (pending is None or not pending.ticket.power.cancel.is_set()))

    def finish_scene_offer(self, outcome, control):
        with self.lock:
            if outcome.receiver is not control:
                raise ValueError("Different scene consumer")
            # The ordinary scorer wins if no worker attached before this point.
            outcome.receiver = None
            return outcome.steps

    def _offer(self, slot, history, overlap, pending=None):
        from . import lamp_review, room_power_history

        control, message, future, observed = slot
        if not isinstance(message, str) or not 1 <= len(message) <= 200 or message.startswith("cron:"):
            return
        if overlap:
            wait((observed, future), return_when=FIRST_COMPLETED)
            if not observed.done():
                return
            policy, model, text, snapshot, _ = observed.result()
        else:
            prepared = future.result()
            if not prepared:
                return
            policy, model, text, (snapshot, vote), *_ = prepared
            if not vote or vote.get("action") != "delegate":
                return
        with self.lock:
            if not self._owns_offer(slot, pending):
                return
        if (not isinstance(snapshot, dict) or getattr(control, "drain_requested", False)
                or not _offer_enabled(policy, overlap) or not room_sample_current(snapshot)):
            return
        # The ordinary route still claims the message and computes its own
        # current history. This worker cannot create a database, claim a turn,
        # start a timer, dispatch a device command, or post a response.
        context_start = time.perf_counter()
        if pending is not None:
            ids = pending.ticket.recent_ids()
            if (type(ids) is not tuple or not 0 < len(ids) <= 64
                    or not all(type(i) is str and 0 < len(i) <= 200 for i in ids)
                    or message in ids or len(set(ids)) != len(ids)):
                return
        ids_end = time.perf_counter() if pending is not None else context_start
        path = lamp_review._database().resolve(strict=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            if pending is None:
                events, latest = current_room_history(policy, snapshot, message, history, connection=db)
            else:
                events, latest = room_power_history.observed(
                    policy, message, dict.fromkeys(ids), history_bindings(policy, snapshot), connection=db)
        options = _score_options(policy, events, latest, room_capability_context(policy, text))
        context_end = time.perf_counter()
        prepared = future.result()
        resumed = time.perf_counter()
        cpu_start = _thread_cpu()
        if not prepared:
            return
        binding, owner, original, (sample, vote), _, _, _, finished = prepared
        if (not vote or sample is not snapshot or owner is not model or original != text or binding != policy):
            return
        # Keep scene choice and permission checks in the normal route. Only
        # read-only model questions and an identity probe can overlap graph work.
        scene = vote.get("action") == "run_scene"
        if vote.get("action") != "delegate" and not _purpose_candidate(policy, vote, options, overlap):
            return
        key = _score_key(snapshot, text, vote, options)
        request = SimpleNamespace(model=model)
        marks = [time.perf_counter()]
        if _load_binding(marks=marks) != policy:
            return
        marks.append(time.perf_counter())
        if not registered_model(request, policy):
            return
        binding_end = time.perf_counter()
        cpu_end = _thread_cpu()
        if not _can_prepare(policy, message):
            return
        claim_end = time.perf_counter()
        if not room_sample_current(snapshot) or not _offer_enabled(policy, overlap):
            return
        outcome = _ScenePurpose() if scene else Future()
        with self.lock:
            started = time.perf_counter()
            if not self._owns_offer(slot, pending) or not 0 <= started - finished <= 1:
                return
            # take() still requires the actual graph, current registration,
            # successful claim and exact score key recomputed from full history.
            before_join = pending is not None and self.pending is pending
            if before_join:
                pending.ticket.advice = key, started, overlap, outcome
            else:
                self.advice = key, started, overlap, outcome
        try:
            if scene:
                # This is reached only through the original scene offer checks. Binding, snapshot,
                # history, vote and actor must still match when the graph consumes the offer.
                purpose = getattr(observed, "scene_purpose", None)
                prepared_purpose = purpose.consume(vote) if purpose is not None else None
                if prepared_purpose is None:
                    decision = scoped_operation(_model_purpose(request, text))
                else:
                    decision, began, ended = prepared_purpose
                    outcome.prepared_interval = began, ended
                    outcome.purpose_cancel = purpose.cancel

                def current():
                    with self.lock:
                        owned = self._can_finish_scene(slot, pending, outcome)
                    return (owned and not getattr(control, "drain_requested", False)
                            and registered_model(request, policy) and _load_binding() == policy
                            and _offer_enabled(policy, overlap) and room_sample_current(snapshot))

                def attach(steps):
                    # finish_scene_offer() closes this handoff under the same
                    # lock before the ordinary scorer can ask this question.
                    with self.lock:
                        if not self._can_finish_scene(slot, pending, outcome):
                            return False
                        outcome.steps = steps
                        return True

                if outcome.publish(decision, request, policy, text, vote, options, current,
                                   message=message, snapshot=snapshot):
                    outcome.prepare_steps(request, policy, message, text, vote, options, snapshot, current, attach)
                return
            result = score_initial_room(request, snapshot, text, vote, **options)
            scored_at = time.perf_counter()
            costs = _score_join_costs(finished, context_start, ids_end, context_end, resumed,
                                      binding_end, claim_end, started)
            costs.update(_binding_costs(finished, resumed, marks, binding_end, cpu_start, cpu_end))
            if pending is not None:
                costs.update(early_history_score=1, score_before_graph=int(before_join))
            outcome.set_result((result, scored_at, costs))
        except BaseException as exc:
            if not outcome.done():
                outcome.set_exception(exc)
            raise
        self._scored_identity(outcome, snapshot, result)

    @staticmethod
    def _matches_notice(observed, request, policy, text, control, now):
        binding, model, original, snapshot, ready = observed.result()
        return (model is request.model and text == original and policy == binding
                and now - ready <= 1.0 and room_sample_current(snapshot)
                and not getattr(control, "drain_requested", False))

    def report_before_model(self, context, state, runtime, *, live=None):
        """Publish only a completed observation to this run's live graph writer.

        Never wait for a pending read here. The usual model hook remains the
        sole consumer of the result and the owner of the employee receipt.
        """
        control = getattr(runtime, "control", None)
        with self.lock:
            slot = self.slot
            if live is not None:
                if self.live_slot is not live:
                    return
            elif slot is not None and slot[0] is control:
                if self.live_slot is not None and not slot[3].done():
                    # The next hook can run before the LAN read completes.
                    # Switch to its current state and writer until the route
                    # takes over. The queued callback still rechecks both.
                    self.live_slot = (self.live_slot[0], copy_context(), context, state, runtime)
                    self.live_after_hook = True
                    return
                self.live_slot = None
            if (slot is None or slot[0] is not control or self.graph_notice is not None
                    or not slot[3].done() or not callable(getattr(runtime, "stream_writer", None))):
                return
        last = (state.get("messages") or [None])[-1]
        if (not isinstance(last, HumanMessage) or last.id != slot[1]
                or last.additional_kwargs.get("mosswork_cron_occurrence") is not None):
            return
        try:
            cfg = runtime_config(SimpleNamespace(runtime=runtime)).get("configurable") or {}
            if (cfg.get("user") is None or not cfg.get("thread_id")
                    or cfg.get("mosswork_cron_occurrence") is not None):
                return
            text = employee_text(last.content)
            binding, model, original, _, ready_at = slot[3].result()
            if live is not None and _history_read_mode(binding) not in ("live", "overlap"):
                return
            if (text != original or str(cfg["user"]) != binding["actor"]
                    or str(cfg["thread_id"]) != binding["thread"]):
                return
            ref = cfg.get("model") or context.model_factory.resolve_for_turn()
            if (not ref or ref.rsplit("/", 1)[-1] != "home-decision-9b"
                    or context.model_factory.get_chat_model(ref) is not model):
                return
            request = SimpleNamespace(model=model, runtime=runtime)
            if (not registered_model(request, binding)
                    or not self._matches_notice(slot[3], request, _load_binding(), text, control, time.perf_counter())):
                return
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError, sqlite3.Error):
            return
        # Only the graph thread can announce before wrap_model_call. Keep the
        # run identity check and timestamp together, without holding a lock
        # during the stream callback.
        now = time.perf_counter()
        with self.lock:
            if (self.slot is not slot or self.graph_notice is not None
                    or (live is not None and self.live_slot is not live)):
                return
            self.graph_notice = now
            if live is not None:
                self.live_lag_ms = round(1000 * (now - ready_at))
                self.live_slot = None
        if live is not None and live[0].signal is not None and _history_read_mode(binding, notice_only=True):
            try:
                if live[0].signal() is True:
                    with self.lock:
                        if self.slot is slot:
                            self.dashboard_notice = True
                    return
            except Exception:
                pass  # Keep the original graph writer on an unavailable stream.
        if not device_progress(request, "state_read"):
            with self.lock:
                if self.slot is slot:
                    self.graph_notice = None
                    self.live_lag_ms = None

    def notify_ready(self, request, policy, message, text, timings, entered):
        """Only the authenticated stream consumer can announce a completed read.

        Never wait for the worker here. The normal path still claims the message,
        checks history and consumes the prepared result exactly once.
        """
        control = getattr(getattr(request, "runtime", None), "control", None)
        with self.lock:
            if not self.slot or self.slot[0] is not control or self.slot[1] != message:
                return
            self.live_slot = None
            observed = self.slot[3]
            announced = self.graph_notice
            lag = self.live_lag_ms
            late = self.live_after_hook
            dashboard = self.dashboard_notice
        try:
            if (not observed.done() or not registered_model(request, policy)
                    or not self._matches_notice(observed, request, policy, text, control, time.perf_counter())):
                return
        except (KeyError, TypeError, ValueError, RuntimeError):
            # The normal route still owns invalid observations and failures.
            return
        if announced is not None:
            timings["graph_read_lead_ms"] = round(1000 * (entered - announced))
            if dashboard:
                timings["dashboard_read_notice"] = 1
            if lag is not None:
                timings["live_read_lag_ms"] = lag
                if late:
                    timings["live_after_hook"] = 1
            return
        timings["entry_read_notice_ms"] = round(1000 * (time.perf_counter() - entered))
        device_progress(request, "state_read")

    def take(self, request, policy, message, text, timings, server_ms, *, offers=None):
        control = getattr(getattr(request, "runtime", None), "control", None)
        with self.lock:
            if not self.slot or self.slot[0] is not control:
                return None
            _, expected, future, observed = self.slot
            advice, self.advice = self.advice, None
            identity_started = self.identity_started
            from_score = self.identity_from_score
            self._clear_identity()
            self.slot = None
            self.power_slot = None
            self.live_slot = None
            self.graph_notice = None
        if message != expected:
            return None
        if getattr(control, "drain_requested", False):
            if advice is not None and isinstance(advice[3], _ScenePurpose):
                raise _ScenePurposeStopped
            return None
        joined = time.perf_counter()
        # A refused preparation, an error or an empty read can finish without
        # a notice. In that case the normal route/error must remain available.
        wait((future, observed), return_when=FIRST_COMPLETED)
        if ("entry_read_notice_ms" not in timings and "graph_read_lead_ms" not in timings and observed.done()
                and self._matches_notice(observed, request, policy, text, control, time.perf_counter())):
            timings["early_read_notice_ms"] = round(1000 * (time.perf_counter() - joined))
            device_progress(request, "state_read")
        prepared = future.result()
        if prepared is None:
            return None
        binding, model, original, pair, costs, server, started, finished = prepared
        if (timings.get("dashboard_read_notice") and model is request.model
                and text == original and policy == binding):
            timings["prepared_wait_ms"] = round(1000 * max(0, joined - finished))
            if joined - finished > 1.0:
                timings["prepared_expired"] = 1
        if (model is not request.model or text != original or policy != binding
                or joined - finished > 1.0
                or (isinstance(pair[0], dict) and not room_sample_current(pair[0]))):
            return None
        if identity_started is not None:
            timings["graph_identity_lead_ms"] = round(1000 * (joined - identity_started))
            if from_score:
                timings["identity_after_score"] = 1
        timings.update(costs)
        server_ms.update(server)
        timings["early_overlap_ms"] = round(1000 * max(0, min(joined, finished) - started))
        timings["early_join_ms"] = round(1000 * (time.perf_counter() - joined))
        if advice is not None and offers is not None:
            if isinstance(advice[3], _ScenePurpose):
                with self.lock:
                    advice[3].receiver = control
            offers.append(advice)
        elif offers is not None and getattr(observed, "scene_purpose", None) is not None:
            # The foreground graph won before a history offer could attach. It still owns this
            # exact observation. Only the text question can follow it, never a plan or a claim.
            offers.append(observed.scene_purpose)
        return pair


_early_read = _EarlyRead()


def first_room_read(request, policy, text, timings, server_ms, *, with_history, on_read=None,
                    followup_probe=False, on_vote=None):
    # LangGraph looks up the current graph namespace when publishing an event.
    # A pool worker has no such context. Carry it only for the notification.
    progress_context = copy_context()

    def read():
        options = {"followup_probe": True} if followup_probe else {}
        snapshot = timed_call(timings, "room_read", read_status, policy, room=True,
                              room_properties=True, timing_out=server_ms, **options)
        # The room observation is independent of the scene vote. Report only
        # that observation, even if the model is still deciding what to do.
        if isinstance(snapshot, dict) and snapshot.get("devices"):
            if on_read is None:
                progress_context.run(device_progress, request, "state_read")
            else:
                on_read(snapshot)
        return snapshot

    if not _parallel_read(policy, with_history):
        return read(), None
    from . import office_scene_plan

    catalog = office_scene_plan.catalog(policy)
    # The worker may publish a read notification but cannot issue a command.
    # Keep LangGraph's model call and cancellation context on its original thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read)
        # Older servers require exactly the original observation fields. Enable
        # paired scoring only on a qualified installation or in a bounded trial.
        extra = {"paired": True} if _history_read_mode(policy, paired_only=True) else {}
        vote = timed_call(timings, "scene_catalog", initial_scene_vote, request, text, catalog, **extra)
        if on_vote is not None and not pending.done():
            on_vote(request, policy, text, catalog, vote)
        return pending.result(), vote


def score_initial_room(request, snapshot, text, vote, *, require_groups, events, latest, legacy_writer, **context):
    if vote is None:
        return score_room(request, snapshot, text, require_groups=require_groups, events=events, latest=latest,
                          legacy_writer=legacy_writer, **context)
    catalog = context.pop("catalog")
    if vote["revision"] != catalog["revision"] or legacy_writer:
        raise ValueError("Scene catalog changed during observation")
    if vote["action"] != "delegate":
        # The catalog vote carries no device timestamp. The registered scene
        # planner must still bind its steps to the independently validated read.
        return {**vote, "target": "scene" if vote["action"] == "run_scene" else "clarify"}
    if isinstance(vote, _SceneVote):
        context["office_turn"] = vote.turn
    result = score_room(request, snapshot, text, require_groups=require_groups, events=events, latest=latest,
                        reviewed_format="lamp_goals", **context)
    if result.get("target") == "scene" or result["action"] in ("run_scene", "clarify_scene", "delegate"):
        raise ValueError("A device-only reply cannot select a scene")
    # A later employee approval rechecks both scene and device choices together.
    return {**result, "scene_routing_ms": vote["inference_ms"],
            "inference_ms": result["inference_ms"] + vote["inference_ms"]}


def score_room(request, snapshot, text, *, require_groups, events=None, latest=None, legacy_writer=False,
               brightness=None, catalog=None, reviewed_format=None, kelvin_choices=None, office_turn=None):
    model_room = {"devices": snapshot["devices"], "observed_at": snapshot["observed_at"]}
    versions = ["v4"]
    if events is None:
        # Legacy writers use their original field receipt to identify the action to restore.
        versions = ["v3"] if legacy_writer else ["v4", "v3"]
        if not require_groups:
            versions.append("v2")
    if brightness is not None and not legacy_writer:
        versions[:0] = ["v6", "v5"]
        if kelvin_choices:
            versions.insert(1, "lamp_goals")
    if catalog is not None:
        versions = ["v5" if brightness is not None else "v4"]
        if kelvin_choices and brightness is not None and not legacy_writer:
            versions.insert(0, "lamp_goals")
    if reviewed_format is None:
        cache_key, versions = room_protocol_order(request, versions)
    else:
        # Confirmation must interpret the original words with the same capability contract.
        versions = [v for v in versions if reviewed_format == ("scenes/" + v if catalog is not None else v)]
        if not versions:
            raise ValueError("Reviewed room model format is no longer available")
        cache_key = None
    for version in versions:
        observation = model_room
        if version in ("v4", "v5", "v6", "lamp_goals"):
            observation = dict(model_room, completed_power_changes=[event for _, event in (events or {}).values()],
                               latest_change=latest)
            if version in ("v5", "v6", "lamp_goals"):
                observation["brightness_request"] = brightness
        try:
            prefix = f"residential.room.observation.{version}"
            if version == "lamp_goals":
                prefix = "residential.room.lamp_goals.v1"
                observation["lamp_kelvin_choices"] = kelvin_choices
            if catalog is not None:
                prefix = "residential.room.with_scenes.v1"
                observation = {"room_schema": version, "room": observation, "catalog": catalog}
            if office_turn is not None:
                if catalog is not None or version != "lamp_goals" or reviewed_format != "lamp_goals":
                    raise ValueError("Unexpected continuation frame")
                observation = {**observation, "office_turn": office_turn}
            answer = score_advice(request, prefix + "\n" + json.dumps(observation, ensure_ascii=False), text)
            break
        except BadRequestError as exc:
            detail = exc.body if isinstance(exc.body, dict) else {}
            reason = detail.get("message")
            # The prior scene provider uses this exact error for an unknown inner version.
            older_catalog = (catalog is not None and version == "lamp_goals"
                             and reason == "expected a room observation and site scene catalog")
            if version == versions[-1] or not (reason == "unsupported residential observation schema" or older_catalog):
                raise
    result = json.loads(answer.text)
    if (not isinstance(result, dict) or result.get("mode") != "advice" or result.get("executed") is not False
            or result.get("model") != "home-decision-9b" or result.get("observed_at") != snapshot["observed_at"]
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0):
        raise ValueError("unmatched room decision")
    result["room_model_format"] = "scenes/" + version if catalog is not None else version
    result["compound_kelvin_supported"] = version in ("v6", "lamp_goals")
    if cache_key is not None and version != versions[0]:
        remember_room_protocol(cache_key, version)
    return result


def room_inventory_reply(snapshot, history):
    rows = snapshot["devices"]
    if snapshot.get("primary_only"):
        description = f"此连接只提供办公室演示灯的读数。网关读取时间 {snapshot['observed_at']}。"
    else:
        names = []
        for row in rows:
            label = row["label"]
            alias = row.get("display_name", label)
            names.append(label if alias == label else f"{alias}（{label}）")
        description = (f"本次查到 {len(rows)} 台已登记设备。\n" + "、".join(names)
                       + f"。\n网关读取时间 {snapshot['observed_at']}。")
    return office_booking.carry_time_question(chat_reply(description, history_read=True), history)


def room_read_reply(policy, snapshot, row, result):
    """Render the observation selected by the room model."""
    target, action = row["label"], result["action"]
    panel = row["product_type"] in (7, 13)
    values = row["state"]
    decision = "住宅模型选择保持当前状态。\n" if action == "keep" else ""
    if row["online"] is not True:
        return chat_reply(decision + f"{target} 的在线状态未确认，当前读数未知。")
    if panel and action in ("read", "keep"):
        query = ("panel", target, None, "read_panel_state")
        sampled = type(values.get("backlight_on")) is bool
        if action == "read":
            part, number = result.get("panel_part"), result.get("channel")
            if part not in (None, "overview", "channel", "backlight"):
                raise ValueError("unknown read target")
            if part == "channel" or number is not None:
                if (part not in (None, "channel") or type(number) is not int
                        or not 1 <= number <= (2 if row["product_type"] == 7 else 6)):
                    raise ValueError("invalid contact read target")
                query = ("panel", target, str(number), "read_contact_state")
                channels = values.get("channel_power")
                sampled = isinstance(channels, dict) and type(channels.get(str(number))) is bool
            elif part == "backlight":
                query = ("panel", target, None, "read_backlight")
        if action == "keep" or sampled:
            when = datetime.fromisoformat(snapshot["observed_at"]).astimezone(
                timezone(timedelta(hours=8))
            ).strftime("%Y-%m-%d %H:%M:%S")
            return chat_reply(decision + device_readback([row], query, when), history_read=True)
        # Legacy room snapshots omit the indicator. Fetch the same registered device's full reading.
        return chat_reply(read_status(policy, all_devices=True, query=query), history_read=True)
    if action == "read_lux":
        value = values.get("illuminance_lux")
        value = f"{value} 勒克斯" if type(value) in (int, float) else "未知"
    elif action == "read_motion":
        value = {True: "检测到移动", False: "未检测到移动", None: "未知"}[values.get("motion_detected")]
    else:
        value = json.dumps(values, ensure_ascii=False)
    return chat_reply(f"{target} · {value}（网关读取时间 {snapshot['observed_at']}）", history_read=True)


class _CollectionTimings:
    """Opt-in wall spans for correlating server pauses with the same host's UI clock.

    An operator can create an empty office-lamp-collection-timing marker beside
    the server-owned binding before loading the plugin. It expires in ten
    minutes. This never initiates a collection or adjusts the GC thresholds.
    """

    def __init__(self):
        from collections import deque

        self.spans = deque(maxlen=256)
        self.started = None
        self.armed = False

    def arm(self):
        import gc

        config = os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))
        marker = Path(config).with_name("office-lamp-collection-timing")
        try:
            meta = marker.stat()
        except OSError:
            return
        remaining = meta.st_mtime + 600 - time.time()
        if self.armed or not 0 < remaining <= 600 or meta.st_size or not marker.is_file():
            return
        self.armed = True
        gc.callbacks.append(self)
        timer = threading.Timer(remaining, self.stop)
        timer.daemon = True
        try:
            timer.start()
        except RuntimeError:
            self.stop()

    def stop(self):
        import gc

        if self in gc.callbacks:
            gc.callbacks.remove(self)
        self.armed = False

    def __call__(self, phase, info):
        if phase == "start":
            self.started = time.perf_counter_ns()
        elif phase == "stop" and self.started is not None:
            elapsed = time.perf_counter_ns() - self.started
            self.started = None
            self.spans.append((time.time_ns() // 1_000_000, elapsed, info["generation"]))

    def report(self, entry):
        if not self.armed:
            return {}
        spans = [s for s in self.spans.copy() if 0 <= entry - s[0] <= 3000]
        result = {"collection_count_3s": len(spans)}
        if spans:
            ended, elapsed, generation = max(spans, key=lambda s: s[1])
            result.update(collection_longest_ms=round(elapsed / 1e6), collection_end_before_entry_ms=entry - ended,
                          collection_generation=generation)
        return result


_collection_timings = _CollectionTimings()


class _IdleCollection:
    """Optional idle collection for the dedicated office host only.

    Use the same automatic GC policy. After a reload or web turn, try one
    collection when the old generation is near its threshold and the local
    scheduler is idle. Never wait for a DB lock or retry a missed opportunity.
    """

    def __init__(self):
        self.deadline = 0
        self.setting = None
        self.pending = None
        self.ticket = None
        self.completed = 0
        self.last = None
        self.lock = threading.Lock()

    @staticmethod
    def enabled(path):
        """A dedicated host can opt in across reloads. Treat any other content as off."""
        try:
            return (not path.is_symlink() and path.is_file() and path.stat().st_size == 8
                    and path.read_bytes() == b"idle-v1\n")
        except OSError:
            return False

    def arm(self):
        self.cancel_pending()
        self.deadline = 0
        self.setting = None
        binding = os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))
        root = Path(binding).parent
        marker = root / "office-lamp-idle-trial"
        setting = root / "office-lamp-idle-maintenance"
        persistent = self.enabled(setting)
        try:
            if persistent:
                remaining = float("inf")
            else:
                meta = marker.stat()
                remaining = meta.st_mtime + 600 - time.time()
                if not 0 < remaining <= 600 or meta.st_size or not marker.is_file():
                    return
            self.db = (root.parent / "state" / "office.db").resolve(strict=True).as_uri() + "?mode=ro"
        except (OSError, ValueError):
            return
        self.deadline = time.monotonic() + remaining
        if persistent:
            self.setting = setting
            # A reload itself can leave the old generation close to a full
            # collection. Offer one idle slot before the first employee turn.
            self.schedule()

    def schedule(self):
        if time.monotonic() >= self.deadline:
            return
        with self.lock:
            if self.pending is not None:
                self.pending.cancel()
            ticket = object()
            self.ticket = ticket
            # Leave time for the final frame to paint. A later timer was
            # colliding with the next turn even when the scheduler looked idle.
            timer = self.pending = threading.Timer(0.35, self.attempt, (ticket,))
            timer.daemon = True
            try:
                timer.start()
            except RuntimeError:
                self.pending = None
                self.ticket = None

    def cancel_pending(self):
        if not self.deadline:
            return
        with self.lock:
            self.ticket = None
            if self.pending is not None:
                self.pending.cancel()
                self.pending = None

    def idle(self):
        try:
            with closing(sqlite3.connect(self.db, uri=True, timeout=0)) as db:
                return not db.execute(
                    "SELECT EXISTS(SELECT 1 FROM execution_runs WHERE state IS NULL OR "
                    "state NOT IN ('completed','failed','cancelled')) OR EXISTS(SELECT 1 FROM cron_jobs WHERE enabled)"
                ).fetchone()[0]
        except sqlite3.Error:
            return False

    def attempt(self, ticket):
        import gc

        with self.lock:
            if ticket is not self.ticket:
                return
            self.pending = None
        if self.setting is not None and not self.enabled(self.setting):
            with self.lock:
                if ticket is self.ticket:
                    self.ticket = None
                    self.deadline = 0
            return
        if time.monotonic() >= self.deadline or not gc.isenabled() or not gc.get_freeze_count():
            return
        if gc.get_count()[2] + 2 < gc.get_threshold()[2] or not self.idle():
            return
        with self.lock:
            now = time.monotonic()
            if (ticket is not self.ticket or now >= self.deadline or (self.last and now - self.last[0] < 10)
                    or not gc.isenabled() or gc.get_count()[2] + 2 < gc.get_threshold()[2]):
                return
            self.ticket = None
        reclaimed = gc.collect(2)
        end = time.monotonic()
        self.completed += 1
        self.last = (end, round(1000 * (end - now)), reclaimed)

    def report(self):
        if time.monotonic() >= self.deadline:
            return {}
        import gc

        last = self.last
        result = {"idle_collections": self.completed, "old_generation_count": gc.get_count()[2]}
        if last:
            result.update(idle_collection_ms=last[1],
                          idle_reclaimed=last[2],
                          idle_end_before_entry_ms=round(1000 * (time.monotonic() - last[0])))
        return result


_idle_collection = _IdleCollection()


def route_room(request, policy, text, message, history, booking_context=None):
    started = time.perf_counter()
    phases = {"entered_at_ms": time.time_ns() // 1_000_000}
    timings = {}
    _early_read.notify_ready(request, policy, message, text, timings, started)
    phases.update(_collection_timings.report(phases["entered_at_ms"]))
    phases.update(_idle_collection.report())
    # Cumulative offsets on the original monotonic clock. Never add these
    # to each other, or to the overlapping read and model spans.
    if timings.get("dashboard_read_notice"):
        phases["notice_end_ms"] = round(1000 * (time.perf_counter() - started))
    reply = _route_room_with_receipt(request, policy, text, message, history, timings, phases, started, booking_context)
    if isinstance(reply, ModelResponse) and reply.result and isinstance(reply.result[0], AIMessage):
        phases.update(timings)
        phases["total_ms"] = round((time.perf_counter() - started) * 1000)
        reply.result[0].response_metadata["office_room_timing"] = phases
        meta = reply.result[0].response_metadata
        if meta.get("office_batch_timing", {}).get("same_turn_group") and "office_batch_readback" in meta:
            power_delivery.group_costs(policy, message, meta)
            reply.result[0].content += (
                f"\n办公室插件处理 {phases['total_ms']} 毫秒，含模型推理 {phases['room_model_inference_ms']} 毫秒。"
            )
        if "early_overlap_ms" in phases:
            _idle_collection.schedule()
    return reply


def _route_room_with_receipt(request, policy, text, message, history, timings, phases, started, booking_context):
    from . import room_power_history

    power_control = bool(policy.get("web_score_key_file")) and (
        policy.get("room_lamp_control") is True or policy.get("room_named_lamp_control") is True)
    property_control = policy.get("property_control") is True and bool(policy.get("property_web_score_key_file"))
    if not (power_control or property_control):
        return _route_room(request, policy, text, message, history, False, timings, phases, started, booking_context)
    try:
        turn = room_power_history.open_turn()
        if "notice_end_ms" in phases:
            phases["ledger_open_end_ms"] = round(1000 * (time.perf_counter() - started))
    except (OSError, sqlite3.Error):
        return chat_reply("无法匹配本次员工消息与现场回执记录。")
    with turn as connection:
        return _registered_room(request, policy, text, message, history, power_control, timings, phases, started,
                                booking_context, connection)


def _registered_room(request, policy, text, message, history, power_control, timings, phases, started, booking_context,
                     connection):
    from . import lamp_review, room_power_history

    try:
        previous = room_power_history.begin(policy, message, text, connection=connection)
        if "ledger_open_end_ms" in phases:
            phases["ledger_claim_end_ms"] = round(1000 * (time.perf_counter() - started))
        if previous == "booking":
            return office_booking.BookingTurn(policy, text, message, history)
        if previous in ("power", "restored"):
            return chat_reply("已处理这条员工消息，原操作已有网关确认及读回。")
        if previous == "read":
            return chat_reply("这条员工消息已处理，未改变设备。")
        if previous in ("pending", "boundary") and lamp_review.lookup(
                policy, message, connection=connection) is None:
            return chat_reply("这条员工消息已受理，请核对原回执。")
    except (OSError, ValueError, sqlite3.Error):
        return chat_reply("无法匹配本次员工消息与现场回执记录。")
    reply = _route_room(request, policy, text, message, history, power_control, timings, phases, started,
                        booking_context, connection=connection)
    if isinstance(reply, office_booking.BookingTurn):
        room_power_history.finish(policy, message, "booking", connection=connection)
        return reply
    msg = reply.result[0]
    extra = dict(msg.additional_kwargs)
    event = extra.pop("room_power_event", None)
    msg = msg.model_copy(update={"additional_kwargs": extra})
    try:
        if event is None and (group := power_delivery.current_group(policy, message)):
            if room_power_history.finish(policy, message, event, connection=connection, expected_status="boundary"):
                power_delivery.group_recorded(group, msg.response_metadata)
        elif event is None and (scene := power_delivery.current_scene(policy, message)):
            if room_power_history.finish(policy, message, event, connection=connection, expected_status="boundary"):
                power_delivery.scene_recorded(scene, msg.response_metadata)
        elif room_power_history.finish(policy, message, event, connection=connection):
            power_delivery.recorded(policy, message, event)
    except (OSError, ValueError, sqlite3.Error):
        msg = msg.model_copy(update={"content": msg.content + "\n本机未能登记本次结果，后续恢复需核对现场回执。"})
    reply.result[0] = msg
    return reply


def native_review_turn(request, context, policy, text, message, history, snapshot, result, options, timings,
                       *, daily=False):
    """Daily mode may only veto a named power turn already selected by the ordinary route."""
    from . import native_review as native

    try:
        window = native.active_profile(policy, daily=daily)
        if window is None:
            return None
        if daily:
            if (message.startswith("cron:") or result.get("action") not in ("turn_on", "turn_off")
                    or result.get("request_purpose") or not _baseline_enabled(policy)):
                raise ValueError("not an eligible direct power turn")
            names = set(native.lamps(snapshot))
            if names != set(window["targets"]):
                raise ValueError("changed lamp roster")
            # An unnamed request (e.g. the demo alias) stays on its established path.
            # A named request must get an independent match or stop here.
            mentioned = {n for n in names if n in text}
            if not mentioned:
                return None
            selected, = (d for d in snapshot["devices"] if d["label"] == result["target"])
            if selected.get("display_name") not in mentioned:
                raise ValueError("not the selected lamp")
        if (not policy.get("web_score_key_file") or not policy.get("room_lamp_control")
                or not registered_model(request, policy) or _load_binding() != policy
                or policy.get("legacy_field_transport") or office_booking.pending_reply(history)):
            return chat_reply("当前对话不适合单灯验收，未发送指令。", history_read=True)
        control = getattr(getattr(request, "runtime", None), "control", None)
        if getattr(control, "drain_requested", False):
            return chat_reply("本次请求已停止，没有发送设备指令。", history_read=True)
        exact = native.exact_room_power(text, snapshot, result) if "targets" in window else None
        if daily and len(mentioned) == 1 and exact is None:
            raise ValueError("missing exact single-lamp score")
        proposal = native.plan(request.model, context, policy, text, snapshot, timings, exact=exact)
        if proposal is None:
            return chat_reply("整句未通过单灯复核，没有发送设备指令。", history_read=True)
        name, goal, preserve, named_review = proposal
        row, = (d for d in snapshot["devices"] if d.get("display_name") == name)
        bound = absolute_binding(policy, snapshot, row)
        if not bound:
            raise ValueError("missing binding")
        identity, _ = bound
        native.check_scope(window, name, goal, identity)
        if daily and (row != selected or goal is not (result["action"] == "turn_on") or named_review):
            raise ValueError("inconclusive or changed target")
        if row["state"]["power"] is goal:
            return chat_reply("目标灯已处于请求的状态。", history_read=True)
        action = "turn_on" if goal else "turn_off"
        if (result.get("observed_at") != snapshot["observed_at"] or result.get("mode") != "advice"
                or result.get("model") != "home-decision-9b" or result.get("executed") is not False
                or any(k in result for k in ("room_kelvin", "room_brightness", "same_lamp_open", "members"))):
            raise ValueError("not a single power reference")
        abstained = (result["action"] == "clarify" and result["target"] in (None, "clarify")
                     and not result.get("request_purpose"))
        # A named but incomplete room decision may be studied in a dry run only.
        # A corroborating per-lamp vote never expands live execution eligibility.
        study = (window["mode"] == "preview" and named_review and result["action"] == "clarify"
                 and result["target"] == row["label"] and not result.get("request_purpose"))
        if not (abstained or study) and (result["action"] != action or result["target"] != row["label"]):
            return chat_reply("房间模型与单灯计划不一致，没有发送设备指令。", history_read=True)
        again = read_status(policy, room=True, room_properties=True)
        if (not native.stable(snapshot, again) or native.active_profile(policy, daily=daily) != window
                or _load_binding() != policy or not registered_model(request, policy)
                or getattr(control, "drain_requested", False)):
            raise ValueError("room changed")
        # The reviewed observation may already be older than the signed
        # baseline's two-second limit. Never attach a new time to an old score.
        # Live requests still require a complete abstention for a canonical confirmation.
        confirm = (("打开" if goal else "关闭") + name) if abstained or study else text
        check = {k: v for k, v in options.items() if k != "catalog"}
        # The first device-only vote already established this provider's schema.
        # Re-read and re-score, but do not negotiate another protocol or reuse a scene turn.
        if daily and result.get("room_model_format") == "lamp_goals":
            check["reviewed_format"] = "lamp_goals"
        fresh = timed_call(timings, "native_confirmation_ms", score_room, request, again, confirm, **check)
        current_row, = (d for d in again["devices"] if d["label"] == row["label"])
        if (fresh.get("observed_at") != again["observed_at"] or fresh.get("target") != current_row["label"]
                or fresh.get("action") != action or fresh.get("executed") is not False
                or fresh.get("mode") != "advice" or fresh.get("model") != "home-decision-9b"
                or ("reviewed_format" in check and fresh.get("room_model_format") != check["reviewed_format"])
                or any(k in fresh for k in ("room_kelvin", "room_brightness", "same_lamp_open", "members"))
                or native.active_profile(policy, daily=daily) != window or _load_binding() != policy
                or (daily and (fresh.get("request_purpose") or not _baseline_enabled(policy)))
                or not registered_model(request, policy) or getattr(control, "drain_requested", False)):
            return chat_reply("最新房间评分未确认这次开关，没有发送设备指令。", history_read=True)
        if window["mode"] == "preview":
            from .lamp_score_receipt import bind_observation

            current_identity, named = absolute_binding(policy, again, current_row)
            if current_identity != identity:
                raise ValueError("changed lamp registration")
            signed = sign_named_room_power(policy, message, text, named, fresh)
            bind_observation(policy["web_score_key_file"], again, signed)
            keep = "，保持" + "、".join(preserve) + "不变" if preserve else ""
            if study:
                return chat_reply("逐灯复核与新读数上的计划一致，建议" + ("打开" if goal else "关闭")
                                  + name + keep + "。仅供对照，未发送设备指令。", history_read=True)
            return chat_reply("单灯彩排通过，计划" + ("打开" if goal else "关闭") + name + keep
                              + "。复读一致，未发送设备指令。", history_read=True)
    except native.Declined as refusal:
        return chat_reply(str(refusal), history_read=True)
    except Exception:
        return chat_reply("无法核实本次单灯计划，未发送设备指令。", history_read=True)
    # The original employee message, authenticated room score and field
    # binding are retained. Do not retry a failed or uncertain field write.
    return room_power_turn(request, policy, message, text, history, again, current_row, fresh, goal, timings,
                           direct=True, reviewed_identity=identity)


def _approved_pair(request, policy, message, text, snapshot, goals, profile, trial, timings, *, context=None):
    """An approved pair uses two independent member scores, one signed packet and one journal."""
    from contextlib import closing
    from . import native_review as native, room_batch as batch

    attempted = False
    try:
        powers = {n: op == "on" for n, (op, _) in goals.items()}
        before = {n: state[0] for n, state in native.lamps(snapshot).items()}
        control = getattr(getattr(request, "runtime", None), "control", None)
        def check(sample):
            if (getattr(control, "drain_requested", False)
                    or not policy.get("web_score_key_file") or not registered_model(request, policy)
                    or not all(policy.get(k) is True for k in ("room_batch_control", "room_named_lamp_control",
                                                                "room_lamp_control"))
                    or not all(sample.get(k) is True for k in ("group_lamp_member_goals", "group_lamp_power"))
                    or not _baseline_enabled(policy) or not _baseline_enabled(policy, group=True)
                    or _load_binding() != policy or native.active_profile(policy, daily=True) != profile
                    or not trial or native.pair_access(profile, text, powers, before) != trial):
                raise ValueError("pair scope changed")
            native.current(sample)
            rows = {r["display_name"]: r for r in sample["devices"] if r["product_type"] == 3}
            if len({r["label"] for r in rows.values()}) != 4:
                raise ValueError("ambiguous room")
            for name, rule in profile["targets"].items():
                bound = absolute_binding(policy, sample, rows[name])
                if not bound or bound[0] != rule["identity"] or bound[1]["power"] is not before[name]:
                    raise ValueError("pair identities changed")
            return rows

        check(snapshot)
        if trial["schema"] == native.PAIR_PLANNED_SCHEMA:
            from . import mixed_lamps

            # The complete plan sees the original text and observed room only.
            # It must agree exactly with the independently scored pair.
            expected = [dict(device=name, operation=op) for name, (op, _) in goals.items()]
            cfg = dict(trial["planner"], schema=trial["schema"])
            # The independent opinion may outlast the planner's observation window.
            age = time.time() - native.current(snapshot).timestamp()
            if age > 2:
                renewed = timed_call(timings, "pair_refresh_ms", read_status, policy,
                                     room=True, room_properties=True)
                if not native.stable(snapshot, renewed):
                    raise ValueError("changed room during independent review")
                check(renewed)
                snapshot = renewed
            proof = timed_call(timings, "pair_plan_ms", mixed_lamps.room_plan,
                               request.model, context, policy, text, snapshot, cfg, expected, [])
            if timings is not None:
                timings["pair_plan_model_ms"] = round(proof["inference_ms"])
            powers = {s["device"]: s["operation"] == "on" for s in proof["steps"]}
            # Keep member ordering independent of the planner's serialization.
            powers = {name: powers[name] for name in goals}
            check(snapshot)
        votes = {}
        for index, name in enumerate(powers):
            observation = dict(lamp_name=name, power=before[name], online=True)
            frame = "residential.lamp.observation.v1\n" + json.dumps(observation)
            raw = timed_call(timings, f"pair_vote_{index}_ms", score_advice, request, frame, text)
            votes[name] = native.member_vote(raw.text, name, before[name])
        # A keep vote is never a write. The original and alias plans must
        # independently agree with the observed state for that member.
        selected = {name: before[name] if vote["model_action"] == "keep" else vote["model_action"] == "turn_on"
                    for name, vote in votes.items()}
        if selected != powers:
            raise ValueError("member scores disagree with full plan")
        fresh = timed_call(timings, "pair_preflight_ms", read_status, policy, room=True, room_properties=True)
        if not native.stable(snapshot, fresh):
            raise ValueError("changed room")
        rows = check(fresh)
        descriptions = [name + ("打开" if goal else "关闭") for name, goal in selected.items()]
        summary = "，".join(descriptions)
        if trial["mode"] == "preview":
            return chat_reply(f"双灯彩排通过，{summary}。逐灯判断与复读一致，未发送设备指令。", history_read=True)
        changes = sum(before[n] is not goal for n, goal in selected.items())
        if not changes:
            return chat_reply(f"{summary}。两盏灯已到位，未发送设备指令。", history_read=True)
        plan = dict(action="set_member_power", decision_source="opposed_pair", text=text,
                    members=[dict(label=rows[n]["label"], name=n, goal=g) for n, g in selected.items()])
        with closing(batch.database()) as db:
            code = batch.start_confirmed(db, policy, message, plan)
            if code is None:
                return chat_reply("这条双灯请求已受理，请查看原回执。")
            members = [dict(name=n, before=before[n], goal=g, message=batch.child_id(code, i),
                            handle=fresh["lamp_bindings"][n].get("target_handle"))
                       for i, (n, g) in enumerate(selected.items())]
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not native.claim_pair(db, trial, policy, message, code, fresh):
                    db.execute("UPDATE batches SET state='held' WHERE code=?", (code,))
                    return chat_reply("请先核对上一条双灯指令的回执。没有重复发送。")
                db.executemany("INSERT INTO batch_items VALUES (?,?,?)", [
                    (code, i, json.dumps(dict(message=m["message"], status="started"))) for i, m in enumerate(members)])
                # A revoked profile before dispatch rolls back this claim. A
                # timeout after dispatch leaves the claim unresolved instead.
                check(fresh)
            # No score from the teacher or from the room abstention is signed.
            score = dict(mode="advice", model="home-decision-9b", executed=False, action="set_member_power",
                         inference_ms=sum(v["inference_ms"] for v in votes.values()))
            attempted = True
            receipts = timed_call(timings, "pair_submit_ms", dispatch_lamp_group, policy, code, text, members, score)
            for i, receipt in enumerate(receipts):
                batch.record(db, code, i, receipt)
            matched = len(receipts) == 2 and all(
                item.get("environment") == "office" and item.get("power_after") is member["goal"]
                and (item["status"] == "power_observed" and item.get("gateway_ack") is True
                     if member["before"] != member["goal"] else item["status"] == "already_at_state")
                for item, member in zip(receipts, members))
            after = timed_call(timings, "pair_readback_ms", read_status, policy, room=True, room_properties=True)
            if not matched or not native.verify_transitions(fresh, after, selected):
                batch.finish(db, code, "requires_review")
                return chat_reply("双灯操作已提交，回执或全房复读未完全匹配，请核对现场。请勿重复发送。")
            with db:
                db.execute("INSERT INTO pair_completions VALUES (?,?)", (code, native.current(after).timestamp()))
                db.execute("UPDATE batches SET state='complete' WHERE code=? AND state='running'", (code,))
        reply = chat_reply(f"{summary}。网关确认 {changes} 项变化，复读两盏灯均到位，其他执行器状态未变。")
        reply.result[0].response_metadata["office_pair_readback"] = dict(
            targets=2, at_goal=2, verified_writes=changes, status="verified", observed_at=after["observed_at"])
        return reply
    except Exception:
        if attempted:
            return chat_reply("双灯操作已提交，结果尚未核实，请勿重复发送。")
        return chat_reply("逐灯判断、读数或登记未能同时核实，本次没有发送设备指令。", history_read=True)


def _pair_review(request, context, policy, text, history, snapshot, result, timings, *, supervised_message=None):
    """Compare two goals. Only a separately approved pair can enter independent scoring."""
    from . import native_review as native
    from .room_batch import lamp_reference

    try:
        names = {r.get("display_name") for r in snapshot["devices"] if r.get("product_type") == 3}
        if sum(bool(n) and n in text for n in names) != 2:
            return None
        if result["action"] == "read" and (result.get("request_purpose") or not any(
                r["label"] == result["target"] and r.get("product_type") == 3
                and r.get("display_name") and r["display_name"] in text for r in snapshot["devices"])):
            return None
        profile = native.active_profile(policy, daily=True)
        if profile is None:
            return None
        control = getattr(getattr(request, "runtime", None), "control", None)
        if (result.get("request_purpose") or result.get("observed_at") != snapshot["observed_at"]
                or result.get("mode") != "advice" or result.get("executed") is not False
                or result.get("model") != "home-decision-9b" or not _baseline_enabled(policy)
                or not registered_model(request, policy) or _load_binding() != policy
                or office_booking.pending_reply(history) or policy.get("legacy_field_transport")
                or set(native.lamps(snapshot)) != set(profile["targets"])
                or getattr(control, "drain_requested", False)):
            raise ValueError("ineligible pair")
        # The primary lamp's reader intentionally omits a target_handle.
        # Resolve it through the same local registration as normal batches.
        def identities():
            return {r["display_name"]: lamp_reference(r, snapshot["lamp_bindings"][r["display_name"]], policy)
                    for r in snapshot["devices"] if r["product_type"] == 3}
        pinned = identities()
        if (len(set(pinned.values())) != 4
                or pinned != {name: rule["identity"] for name, rule in profile["targets"].items()}):
            raise ValueError("changed lamp binding")
        goals = native.pair_goals(request.model, context, policy, text, snapshot, timings)
        if (not room_sample_current(snapshot) or native.active_profile(policy, daily=True) != profile
                or _load_binding() != policy or not registered_model(request, policy)
                or not _baseline_enabled(policy) or getattr(control, "drain_requested", False)
                or identities() != pinned):
            raise ValueError("pair changed during review")
        for name, (operation, _) in goals.items():
            if operation in ("on", "off"):
                native.check_scope(profile, name, operation == "on", pinned[name])
        note = native.compare_pair(snapshot, result, goals)
        abstained = result["target"] == "clarify" or (
            result["target"] is None and set(result) == {
                "mode", "model", "executed", "target", "action", "observed_at", "inference_ms"})
        roles = {op for op, _ in goals.values()}
        if supervised_message and roles in ({"bright", "on"}, {"bright", "off"}, {"bright", "preserve"}):
            from . import mixed_lamps
            import sys
            cfg = mixed_lamps.profile_for(profile)
            if cfg is not None and ("preserve" not in roles or cfg["schema"] in mixed_lamps.WITH_PRESERVE):
                if not mixed_lamps.compatible_primary(result, snapshot, text, goals, schema=cfg["schema"]):
                    return chat_reply("首轮设备判断和两盏灯的目标未能核对一致。两盏灯均未操作。"
                                      "请分别说明每盏灯要怎么调。", history_read=True)
                return chat_reply(mixed_lamps.run(sys.modules[__name__], request, context, policy, supervised_message,
                                                  text, history, snapshot, goals, profile, cfg, timings), history_read=True)
        if (supervised_message and profile["mode"] == "review" and result["action"] == "clarify"
                and result["target"] in (None, "clarify") and roles == {"on", "off"}
                and not any(k in result for k in ("room_brightness", "room_kelvin", "same_lamp_open", "members",
                                                 "room_backlight", "room_contact", "curtain_position"))):
            before = {name: state[0] for name, state in native.lamps(snapshot).items()}
            trial = native.pair_access(profile, text, {n: op == "on" for n, (op, _) in goals.items()}, before)
            if trial and trial["schema"] == native.PAIR_PLANNED_SCHEMA:
                # score_initial_room decorates a null target with timing and protocol
                # fields. Validate those fields without admitting any extra model intent.
                from . import mixed_lamps
                abstained = mixed_lamps.compatible_primary(result, snapshot, text, goals)
            if trial and abstained:
                return _approved_pair(request, policy, supervised_message, text, snapshot,
                                        goals, profile, trial, timings, context=context)
        if note is None and profile["mode"] == "review":
            return None
        return chat_reply(note or "两盏灯的目标一致。当前只供预览，没有发送设备指令。", history_read=True)
    except native.NotImmediate as refusal:
        if result.get("action") == "read":
            return None
        return chat_reply(str(refusal), history_read=True)
    except native.Declined as refusal:
        return chat_reply(str(refusal), history_read=True)
    except Exception:
        return chat_reply("无法核实两盏灯的完整方案，本次没有发送设备指令。", history_read=True)


def _scope_refusal(request, context, policy, text, message, history, snapshot, result, timings, *,
                   group=None, unchanged=None):
    """Check the scope before claiming a local match, even if no write is needed."""
    from . import native_review as native

    try:
        profile = native.active_profile(policy, daily=True)
        if profile is None or message.startswith("cron:"):
            return None
        named = [name for name in profile["targets"] if name in text]
        if not named and unchanged is None:
            return None
        if (len(named) != 1 or (group and group[0] != named[0])
                or (unchanged is not None and unchanged[0] != named[0])
                or result.get("request_purpose") or result.get("observed_at") != snapshot["observed_at"]
                or result.get("mode") != "advice" or result.get("executed") is not False
                or result.get("model") != "home-decision-9b" or not _baseline_enabled(policy)
                or not registered_model(request, policy) or _load_binding() != policy
                or office_booking.pending_reply(history) or policy.get("legacy_field_transport")
                or set(native.lamps(snapshot)) != set(profile["targets"])
                or getattr(getattr(getattr(request, "runtime", None), "control", None), "drain_requested", False)):
            raise ValueError("scope cannot be checked")
        native.review_scope(request.model, context, policy, text, snapshot, timings, group=group, unchanged=unchanged)
        if (group or unchanged is not None) and (
                not room_sample_current(snapshot) or native.active_profile(policy, daily=True) != profile
                or _load_binding() != policy or not registered_model(request, policy)):
            raise ValueError("scope changed during review")
    except native.Declined as refusal:
        return chat_reply(str(refusal), history_read=True)
    except Exception:
        if unchanged is not None:
            return chat_reply("无法核实房间和灯具，暂不能确认灯的状态。本次没有发送设备指令，也没有创建预约。", history_read=True)
        if group:
            return chat_reply("无法核实整条指令的设备范围，本次没有发送设备指令。", history_read=True)
    return None


_WAIT_LENGTH = r"[零〇一二两三四五六七八九十百千半\d]+\s*(?:秒钟?|分钟|小时)"
_RELATIVE_TIME_NOTE = re.compile(rf"(?:等(?:待)?\s*{_WAIT_LENGTH}|{_WAIT_LENGTH}\s*(?:以|之)?后)")


def _hold_reply(policy, snapshot, text):
    note = "本次保持设备现状，没有发送设备指令，也没有创建预约。"
    # The model has already chosen hold. This optional capability note cannot
    # select an action, schedule a job, or infer a timer just from a lamp name.
    if policy.get("scene_booking") and _RELATIVE_TIME_NOTE.search(text):
        named = [row for row in snapshot["devices"] if row.get("display_name") and row["display_name"] in text]
        if len(named) == 1 and named[0].get("product_type") == 3:
            note += "当前只能预约已登记的场景，暂不支持单灯倒计时。"
    return chat_reply(note, history_read=True)


def _route_room(request, policy, text, message, history, with_history, timings, phases, started, booking_context,
                *, independent_request=False, connection=None):
    from . import lamp_review

    saved = lamp_review.lookup(policy, message, connection=connection)
    if "ledger_claim_end_ms" in phases and not independent_request:
        phases["review_lookup_end_ms"] = round(1000 * (time.perf_counter() - started))
    if saved is not None:
        return finish_review(request, policy, message, text, history, saved)
    groups_enabled = policy.get("room_batch_control") is True
    if not registered_model(request, policy):
        return chat_reply("此会话尚未连接登记的住宅模型。")
    decision_started = time.perf_counter()
    phases["before_room_read"] = round((decision_started - started) * 1000)
    if "review_lookup_end_ms" in phases and not independent_request:
        phases["model_check_end_ms"] = phases["before_room_read"]
    server_ms = {}
    try:
        early = None
        offers = []
        if with_history and not independent_request:
            early = _early_read.take(request, policy, message, text, timings, server_ms, offers=offers)
        snapshot, catalog_vote = early or first_room_read(
            request, policy, text, timings, server_ms, with_history=with_history)
    except _ScenePurposeStopped:
        return chat_reply("本次请求已停止，没有发送设备指令。")
    except (APIError, OSError, KeyError, TypeError, ValueError, RuntimeError, http.client.HTTPException):
        return chat_reply("未取得与本次整房间读数匹配的模型回执。")
    if server_ms:
        phases["room_read_server_ms"] = server_ms
        power_delivery.remember_read(policy, message, server_ms)
    if not isinstance(snapshot, dict):
        if not isinstance(snapshot, str):
            snapshot = "现场尚未返回有效设备观测。"
        # The employee can still ask for help or put a request on hold without a device snapshot.
        # The purpose frame contains only their original words. It cannot reach a field write.
        try:
            advice = timed_call(timings, "purpose_model", scoped_advice, request, policy, text, message)
            purpose = scoped_operation(advice)
            phases["purpose_model_inference_ms"] = advice["inference_ms"]
        except (APIError, http.client.HTTPException, KeyError, TypeError, ValueError, OSError):
            return chat_reply(snapshot)
        if purpose == ("hold", "hold"):
            return chat_reply(snapshot + "本次操作已暂缓，没有发送设备指令，也没有创建预约。", history_read=True)
        if purpose == ("help", "help"):
            return chat_reply("可以询问设备状态，或点名设备并说明希望的变化。" + snapshot, history_read=True)
        if purpose == ("text", "text"):
            return chat_reply("已识别为文字处理请求，本次没有发送设备指令。", history_read=True)
        if purpose == ("rule", "rule"):
            if policy.get("scene_booking"):
                return office_booking.BookingTurn(policy, text, message, history)
            return chat_reply("已识别为未来规则，当前连接尚未支持自动化规则。", history_read=True)
        return chat_reply(snapshot)
    purpose_offer = None
    try:
        events, latest = (current_room_history(policy, snapshot, message, history, connection=connection)
                          if with_history else (None, None))
        context = room_capability_context(policy, text)
        options = _score_options(policy, events, latest, context)
        prepared = None
        text_purpose = offers[0] if offers and isinstance(offers[0], _TextPurpose) else None
        if offers and text_purpose is None:
            key, began, overlap, outcome = offers[0]
            if (_offer_enabled(policy, overlap) and key == _score_key(snapshot, text, catalog_vote, options)
                    and _load_binding() == policy
                    and registered_model(request, policy) and room_sample_current(snapshot)):
                if isinstance(outcome, _ScenePurpose):
                    if _purpose_candidate(policy, catalog_vote, options, overlap):
                        purpose_offer = (began, outcome)
                else:
                    prepared = outcome
        hint = None
        if with_history and not independent_request and "graph_identity_lead_ms" not in timings:
            hint = _schedule_identity(request, policy, message, catalog_vote,
                                      score_started=began if prepared is not None else None, outcome=prepared)
        try:
            if prepared is None:
                result = timed_call(timings, "room_model", score_initial_room, request, snapshot, text,
                                    catalog_vote, **options)
            else:
                result, finished, context_costs = prepared.result()
                if (getattr(request.runtime.control, "drain_requested", False) or not room_sample_current(snapshot)
                        or not registered_model(request, policy) or _load_binding() != policy):
                    raise ValueError("Room scoring context changed")
                timings.update(context_costs)
                timings["room_model"] = round(1000 * (finished - began))
                timings["advice_overlap_ms"] = round(1000 * max(0, min(decision_started, finished) - began))
        finally:
            if hint is not None:
                hint.cancel()
        if catalog_vote is not None:
            # Wall time includes both legs, without double counting the overlap.
            phases["room_read_to_decision_ms"] = round((time.perf_counter() - decision_started) * 1000)
            phases["scene_catalog_inference_ms"] = catalog_vote["inference_ms"]
        phases["room_model_inference_ms"] = result["inference_ms"]
        target, action = result["target"], result["action"]
        control = getattr(getattr(request, "runtime", None), "control", None)
        if purpose_offer is not None and getattr(control, "drain_requested", False):
            return chat_reply("本次请求已停止，没有发送设备指令。")
        if with_history and not independent_request and not message.startswith("cron:"):
            reviewed = native_review_turn(request, booking_context, policy, text, message, history, snapshot,
                                          result, options, timings)
            if reviewed is not None:
                return reviewed
        if policy.get("scene_booking") and not independent_request:
            booking = office_booking.after_room_score(policy, text, message, history, result, booking_context)
            if booking is office_booking.INDEPENDENT_REQUEST:
                if not room_sample_current(snapshot):
                    # The mentor may have taken longer than the observation is valid.
                    return _route_room(request, policy, text, message, history, with_history, timings, phases,
                                       started, booking_context, independent_request=True, connection=connection)
            elif booking is not None:
                if isinstance(booking, office_booking.BookingTurn):
                    booking.room = snapshot
                    if catalog_vote and catalog_vote["action"] == "delegate" and action == "future_rule":
                        booking.delegated_revision = catalog_vote["revision"]
                return booking
        elif independent_request and action == "future_rule" and target in (None, "future_rule"):
            return office_booking.BookingTurn(policy, text, message, [], room=snapshot)
        if "catalog" in context:
            from .office_scene_plan import device_scope_issue
            conflict = device_scope_issue(context["catalog"], text, result)
            if conflict:
                return chat_reply(conflict, history_read=True)
        if action == "clarify_scene":
            from .office_scene_plan import clarify_scene_reply, scene_scope_issue

            directory = context.get("catalog")
            if directory and len(directory["scenes"]) == 1:
                title = directory["scenes"][0]["name"]
                if text.count(title) == 1:
                    conflict = scene_scope_issue(title, text, snapshot)
                    if conflict:
                        return chat_reply(conflict, history_read=True)
            return chat_reply(clarify_scene_reply(directory), history_read=True)
        if target == "scene" and action == "run_scene":
            from . import room_scene
            from .office_scene_plan import approved_directly, scene_scope_issue

            entry, = (s for s in context["catalog"]["scenes"] if s["id"] == result["scene_id"])
            purpose = None
            if policy.get("scene_booking"):
                purpose = _resolve_scene_purpose(request, policy, text, message, snapshot, catalog_vote,
                                                 options, timings, purpose_offer, text_purpose)
                if purpose == "rule":
                    return office_booking.BookingTurn(policy, text, message, history, room=snapshot)
                if purpose in ("help", "read"):
                    return chat_reply(f"「{entry['name']}」：{entry['description']}。", history_read=True)
                if purpose not in ("operate", "hold"):
                    return chat_reply("已保持设备现状。", history_read=True)
            # A name review cannot adapt a fixed scene to an extra device request.
            conflict = scene_scope_issue(entry["name"], text, snapshot)
            if conflict:
                return chat_reply(conflict, history_read=True)
            if purpose == "hold":
                local_review = (partial(purpose_offer[1].review, timings, request, policy, text, entry, snapshot, control)
                                if purpose_offer is not None else partial(
                                    timed_call, timings, "scene_name_model",
                                    local_scene_name_review, request, policy, text, entry))
                if not timed_call(timings, "scene_name_resolution", office_booking.confirm_scene_now,
                                  text, entry, booking_context, policy, local_review=local_review):
                    return chat_reply("已保持设备现状。", history_read=True)
            if not with_history or not groups_enabled or not room_sample_current(snapshot):
                return chat_reply("当前会话无法核对这套场景的设备和批量控制登记。", history_read=True)
            draining = getattr(control, "drain_requested", False)
            if (purpose_offer is not None or text_purpose is not None) and draining:
                return chat_reply("本次请求已停止，没有发送设备指令。")
            proposal, selection = room_scene.offer_and_frame(policy, snapshot, result)
            if not lamp_review.interactive():
                return chat_reply(f"请在员工对话中核对「{proposal['name']}」的{proposal['display']}。", history_read=True)
            direct = approved_directly(policy, proposal)
            # Keep synchronous drain handling on the original review path.
            # A speculative purpose offer has already stopped above on drain.
            if direct and connection is not None and not draining:
                if getattr(control, "drain_requested", False):
                    return chat_reply("本次请求已停止，没有发送设备指令。")
                if (not registered_model(request, policy) or _load_binding() != policy
                        or not timed_call(timings, "scene_claim", lamp_review.claim_direct_scene,
                                          policy, message, proposal, text, connection)):
                    return chat_reply("未能确认本次场景登记，请核对原请求和现场回执。")
                if (getattr(control, "drain_requested", False) or _load_binding() != policy
                        or not registered_model(request, policy)):
                    return chat_reply("本次请求已停止或登记发生变化，没有发送设备指令。")
                power_delivery.remember_scene_timing(policy, message, timings)
                steps = (_early_read.finish_scene_offer(purpose_offer[1], control)
                         if purpose_offer is not None else None)
                return execute_scene(request, policy, message, text, history, proposal, selection=selection,
                                     prepared_steps=steps,
                                     room_identity=purpose_offer[1].room_identity if purpose_offer else None)
            power_delivery.remember_scene_timing(policy, message, timings)
            offer = {"scene": proposal, "raw_digest": lamp_review.raw_digest(text)}
            if direct:
                offer["direct_scene"] = True
            saved = lamp_review.lookup(policy, message, offer=offer)
            return finish_review(request, policy, message, text, history, saved, selection=selection)
        if (with_history and not message.startswith("cron:") and action not in (
                "help_request", "text_request", "hold", "future_rule", "review_restore",
                "list_devices", "read_lux", "read_motion", "question", "unavailable")):
            supervised = (message if groups_enabled and not independent_request and catalog_vote is not None
                          and catalog_vote.get("action") == "delegate" else None)
            pair_note = _pair_review(request, booking_context, policy, text, history, snapshot, result, timings,
                                     supervised_message=supervised)
            if pair_note is not None:
                return pair_note
        if target is None and action == "help_request":
            if result["topic"] == "other" and context.get("catalog"):
                from .room_scene import explain_registered_scene

                explanation = explain_registered_scene(policy, context["catalog"], snapshot, text)
                if explanation:
                    return chat_reply(explanation, history_read=True)
            topics = {
                "recovery": ("可以点名要恢复的灯，也可以说「撤销上一步的开关操作」。"
                             + ("我会按本对话的开关回执核对灯的当前状态。" if events else
                                "当前对话还没有可供恢复的开关记录。")),
                "lamp": "请告诉我是哪盏灯，以及希望的开关状态、亮度或色温。",
                "curtain": "可以指定窗帘和目标开度，例如「把窗帘调到一半」。",
                "contact": "请指明面板或继电器、通道编号，以及希望的开合状态。调背光时可以直接点名背光。",
                "other": "你想了解哪台设备的哪项操作？",
            }
            return chat_reply(topics[result["topic"]], history_read=True)
        if target is None and action in ("text_request", "hold", "future_rule"):
            if (action == "hold" and not independent_request and policy.get("scene_booking")
                    and office_booking.pending_reply(history)):
                return chat_reply("这笔待补时间的预约已暂缓，已有定时任务保持原样。", history_read=True)
            if action == "hold":
                return _hold_reply(policy, snapshot, text)
            replies = {
                "text_request": "我理解你在处理文字。这个设备助手支持查询和控制，本次没有改动设备。",
                "future_rule": "你要求设置以后的自动操作。当前助手尚未支持创建这条规则。",
            }
            return chat_reply(replies[action], history_read=True)
        if target is None and action in ("question", "clarify", "unavailable"):
            if with_history and action == "clarify" and not independent_request:
                note = _scope_refusal(request, booking_context, policy, text, message, history, snapshot, result, timings)
                if note is not None:
                    return note
            return chat_reply("本次没有匹配到需要立即执行的操作。如果要恢复设备，请指定有已完成回执的操作。", history_read=True)
        if with_history and action == "review_restore":
            current, current_latest = current_room_history(policy, snapshot, message, history)
            entry = events.get(target)
            row = next((r for r in snapshot["devices"] if r["label"] == target), None)
            if (entry is None or current.get(target) != entry or current_latest != latest or row is None
                    or result.get("target_power") is not entry[1]["before"]
                    or row["state"].get("power") is not entry[1]["after"]):
                return chat_reply("找不到与这盏灯及当前开关状态一致的已完成操作。", history_read=True)
            return room_power_turn(request, policy, message, text, history, snapshot, row, result,
                                   entry[1]["before"], timings, restoring=True)
        if target == "group":
            if not groups_enabled:
                return chat_reply("住宅模型将本次请求识别为整组操作。当前员工会话未启用批量控制，没有提交设备指令。")
            from . import room_batch as batch

            try:
                targets = batch.members(result, snapshot, policy)
                issue = batch.scope_issue(result, snapshot, text)
                if issue:
                    return chat_reply(issue, history_read=True)
            except (KeyError, TypeError, ValueError):
                return chat_reply("这组设备的授权、成员或在线状态尚未全部核实，未发送批量指令。")
            if (with_history and not independent_request and len(targets) == 1
                    and action in ("turn_on", "turn_off")):
                note = _scope_refusal(request, booking_context, policy, text, message, history, snapshot, result,
                                      timings, group=(targets[0]["name"], action == "turn_on"))
                if note is not None:
                    return note
            plan = {"group": result["group"], "action": action, "members": targets, "text": text}
            if not lamp_review.interactive():
                heading, names = batch.describe(plan)
                return chat_reply(f"批量预览 · {heading}：{names}。请在员工对话中核对并确认。")
            rows = {r["label"]: r for r in snapshot["devices"]}
            if action in ("turn_on", "turn_off"):
                handles = {}
                try:
                    observations = group_lamp_observations(policy, snapshot, rows, targets)
                    for item in targets:
                        name = item["name"]
                        handles[name] = batch.lamp_reference(rows[item["label"]], observations[name], policy)
                except (OSError, KeyError, TypeError, ValueError):
                    return chat_reply("这组灯的现场绑定尚未全部核实，整批未发送。")
                plan["lamp_handles"] = handles
                plan["decision_source"] = "room"
                plan["room_model_format"] = ("scenes/lamp_goals" if catalog_vote is not None
                                             else result["room_model_format"])
                if with_history:
                    plan["room_history"] = True
            if batch.at_goal_count(plan, rows) == len(targets) and room_sample_current(snapshot):
                report = timed_call(timings, "group_readback", batch_readback, policy, plan, snapshot,
                                    {"room_properties": True}, 0)
                if report["status"] == "verified":
                    state = {"turn_on": "开启", "turn_off": "关闭",
                             "close_contact": "闭合", "open_contact": "断开"}[action]
                    _, names = batch.describe(plan)
                    reply = chat_reply(f"{names}均已{state}，无需写入。网关复核时间 {report['observed_at']}。",
                                       history_read=True)
                    reply.result[0].response_metadata["office_batch_readback"] = report
                    return reply
                if report.get("retained_lamps_changed"):
                    reply = chat_reply(describe_batch_readback(report) + "本次没有写入。", history_read=True)
                    reply.result[0].response_metadata["office_batch_readback"] = report
                    return reply
                if report["status"] == "unavailable":
                    return chat_reply("未能复核整组设备的绑定和当前状态，本次没有写入。", history_read=True)
                # A member changed during scoring. Keep the usual review and fresh pre-write checks.
            offer = {"batch": plan, "raw_digest": lamp_review.raw_digest(text)}
            if (with_history and not independent_request and catalog_vote is not None
                    and catalog_vote.get("action") == "delegate" and action in ("turn_on", "turn_off")
                    and registered_model(request, policy)):
                repeat = batch.approved_repeat(policy, message, plan, snapshot, result)
                if repeat is not None:
                    if lamp_review.lookup(policy, message, offer=offer, repeat=repeat) is None:
                        return chat_reply("未能独占本条灯组请求，请核对原回执。")
                    return execute_room_batch(request, policy, message, history, reviewed_plan=plan, repeat=repeat)
            saved = lamp_review.lookup(policy, message, offer=offer)
            return finish_review(request, policy, message, text, history, saved)
        if (with_history and groups_enabled and catalog_vote is not None
                and action in ("list_devices", "read", "read_lux", "read_motion")
                and not independent_request and not office_booking.pending_reply(history)
                and lamp_review.interactive() and room_sample_current(snapshot)):
            office_booking.prepare_scene_name(booking_context, policy)
        if (target, action) == ("room", "list_devices"):
            return room_inventory_reply(snapshot, history)
        special = {"clarify": "请说明想调整的设备或位置。", "future_rule": "这是一条未来规则，创建规则的功能尚未启用。",
                   "unsupported": "此房间尚无对应的已登记设备或能力。"}
        if target == action == "clarify" and result.get("request_purpose") == "help":
            return chat_reply("同时开关多盏灯时，先说明要操作哪些灯以及要开还是关。网页会列出设备，核对清单后确认即可。", history_read=True)
        if target == action == "clarify" and policy.get("channel_control") is True:
            # A room may return no target even when the scoped model identifies one contact request.
            # Preserve the room clarification for all other purposes.
            try:
                advice = timed_call(timings, "contact_purpose", scoped_advice, request, policy, text, message)
                contact_request = scoped_operation(advice) == ("operate", "channel_write")
            except (APIError, http.client.HTTPException, KeyError, TypeError, ValueError, OSError):
                contact_request = False
            if contact_request:
                return scoped_contact_turn(request, policy, text, message, snapshot)
        if target in special and action == target:
            if with_history and target == "clarify" and not independent_request:
                note = _scope_refusal(request, booking_context, policy, text, message, history, snapshot, result, timings)
                if note is not None:
                    return note
            return chat_reply(special[target], history_read=True)
        row, = (r for r in snapshot["devices"] if r["label"] == target)
        if action in ("read", "read_lux", "read_motion"):
            return office_booking.carry_time_question(room_read_reply(policy, snapshot, row, result), history)
        if (any(k in result for k in ("room_brightness", "room_kelvin", "same_lamp_open", "room_backlight",
                                      "room_contact", "curtain_position"))
                or action in ("brighten", "dim", "warmer", "cooler", "backlight_on", "backlight_off")):
            from .room_batch import single_property_scope_issue

            issue = single_property_scope_issue(snapshot, row, text)
            if issue:
                return chat_reply(issue, history_read=True)
        if "same_lamp_open" in result:
            if (result.get("compound_kelvin_supported") is not True or result["same_lamp_open"] is not True
                    or row["product_type"] != 3 or row["online"] is not True
                    or not row.get("display_name") or not isinstance(result.get("room_kelvin"), dict)
                    or action not in ("warmer", "cooler", "keep")
                    or any(k in result for k in ("room_brightness", "room_backlight", "room_contact", "curtain_position"))
                    or not room_sample_current(snapshot)):
                return chat_reply("本条开灯和调色温建议与现场读数不符，请重新查询。")
            return open_with_kelvin(request, policy, message, text, snapshot, row, result,
                                   history, row["display_name"])
        if "room_brightness" in result:
            if policy.get("property_control") is not True or not policy.get("property_web_score_key_file"):
                return chat_reply("当前会话尚未登记灯具亮度控制。")
            if not room_sample_current(snapshot):
                return chat_reply("灯具亮度读数已过期，请重新读取。")
            return chat_reply(request_property(policy, message, text, snapshot["devices"], row, result))
        if "room_backlight" in result:
            if policy.get("property_control") is not True or not policy.get("property_web_score_key_file"):
                return chat_reply("当前会话尚未启用整房背光控制。")
            if not room_sample_current(snapshot):
                return chat_reply("背光读数已过期，请重新读取。")
            return chat_reply(request_property(policy, message, text, snapshot["devices"], row, result))
        if "room_contact" in result:
            return execute_room_contact(policy, message, text, snapshot, row, result)
        if action == "position" and "curtain_position" in result:
            return execute_room_curtain(policy, message, text, snapshot, row, result, request=request)
        if row["product_type"] == 6 and action == "unavailable":
            return chat_reply("请先核对窗帘是否在线、已校准并停止移动。", history_read=True)
        if action == "hold":
            return _hold_reply(policy, snapshot, text)
        if action == "explain":
            return chat_reply(adjustment_help(row, result.get("about_action")), history_read=True)
        if (action == "clarify" and result.get("power_confirmation_required") is True
                and row["product_type"] == 3 and row["online"] is True and row["state"].get("power") is False):
            name = row.get("display_name") or target
            return chat_reply(f"{name}当前关着。如果要先开灯，请说「打开{name}」。", history_read=True)
        if action == "clarify" and row["product_type"] in (7, 13) and room_sample_current(snapshot):
            choices = registered_channels([row], target)
            if choices:
                return chat_reply(choices, history_read=True)
        if action in special:
            return chat_reply(special[action], history_read=True)
        if "room_kelvin" in result:
            # V5 can return a fully grounded Kelvin-only decision. The version
            # identifies supported features, not additional actions to execute.
            if policy.get("property_control") is not True or not policy.get("property_web_score_key_file"):
                return chat_reply("当前员工会话尚未启用灯具色温控制。")
            if not room_sample_current(snapshot):
                return chat_reply("灯具色温读数已过期，请重新读取。")
            return chat_reply(request_property(policy, message, text, snapshot["devices"], row, result))
        # A bare keep carries no property or power goal for a legacy writer.
        if row["product_type"] == 3 and action == "keep":
            name = row.get("display_name") or target
            power = row["state"].get("power")
            observed = snapshot["observed_at"]
            if with_history and not message.startswith("cron:"):
                note = _scope_refusal(request, booking_context, policy, text, message, history, snapshot, result,
                                      timings, unchanged=(name, power))
                if note is not None:
                    return note
            if row["online"] is not True or type(power) is not bool or not room_sample_current(snapshot):
                return chat_reply(f"住宅模型选择保持{name}的状态。当前开关状态未核实，本次没有写入。"
                                  f"网关采样时间 {observed}。", history_read=True)
            state = "开启" if power else "关闭"
            return chat_reply(f"网关读到{name}当前{state}。住宅模型选择保持现状，本次没有写入。"
                              f"网关采样时间 {observed}。", history_read=True)
        if row["product_type"] in (7, 13) and action == "keep":
            return room_read_reply(policy, snapshot, row, result)
        model_properties = policy.get("room_property_receipts") is True or result.get("compound_kelvin_supported")
        if model_properties and policy.get("property_control") is True and action in (
                "brighten", "dim", "warmer", "cooler", "backlight_on", "backlight_off"):
            # All structured property results have already been handled above.
            return chat_reply("模型尚未给出与本次设备读数匹配的属性目标，本次未改变设备。", history_read=True)
        if (not result.get("compound_kelvin_supported") and re.match(r"(?:请)?打开", text.strip())
                and re.search(r"色温(?:调|设)", text)):
            if policy.get("room_property_receipts") is True:
                return chat_reply("模型尚未给出完整的开灯和目标色温建议，本次未改变设备。", history_read=True)
            from .lamp_score_receipt import open_kelvin_command
            compound = open_kelvin_command(text)
            if compound:
                return open_with_kelvin(request, policy, message, text, snapshot, row, result, history,
                                        compound[0])
            return chat_reply("请指定一盏灯和一个 2700–6500 K 的目标色温，例如「打开阅读灯 色温调到3800K」。")
        if policy.get("property_control") is True and not model_properties:
            property_reply = request_property(policy, message, text, snapshot["devices"], row, result)
            if property_reply is not None:
                return chat_reply(property_reply)
        if row["product_type"] == 3 and action in ("warmer", "cooler"):
            if policy.get("property_control") is not True:
                return chat_reply("当前员工会话尚未启用灯具色温控制。请管理员核对该灯的属性登记。")
            return chat_reply("请指定一盏灯的完整网关名称和目标色温，例如「把阅读灯的色温调到3800K」。")
        names = {"read": "查询状态", "turn_on": "开灯", "turn_off": "关灯", "brighten": "调亮", "dim": "调暗",
                 "warmer": "调暖色温", "cooler": "调冷色温", "open": "打开窗帘", "close": "关闭窗帘",
                 "position": "设置位置", "close_contact": "闭合触点", "open_contact": "断开触点",
                 "backlight_on": "开启背光", "backlight_off": "关闭背光",
                 "read_lux": "查询照度", "read_motion": "查询移动情况", "keep": "保持当前状态"}
        if policy.get("legacy_field_transport") and row["product_type"] == 3 and action in ("turn_on", "turn_off"):
            return legacy_lamp_turn(request, policy, message, text, history, snapshot, row, result, timings)
        if with_history and row["product_type"] == 3 and action in ("turn_on", "turn_off") and snapshot.get("absolute_lamp_power") is True:
            if not message.startswith("cron:"):
                reviewed = native_review_turn(request, booking_context, policy, text, message, history, snapshot,
                                              result, options, timings, daily=True)
                if reviewed is not None:
                    return reviewed
            return room_power_turn(request, policy, message, text, history, snapshot, row, result, action == "turn_on", timings, direct=True)
        demo_open = action == "turn_on" and text.strip() in DEMO_OPEN_REQUESTS
        if demo_open:
            if (row["product_type"] != 3 or row.get("demo_lamp") is not True
                    or sum(device.get("demo_lamp") is True for device in snapshot["devices"]) != 1):
                return chat_reply("模型选中的目标与登记的演示灯不匹配，未发送开灯指令。")
            if row["online"] is not True:
                return chat_reply("演示灯未确认在线，未发送开灯指令。")
            if row["state"].get("power") is True:
                return chat_reply(f"网关读到演示灯已经开启，无需再次开灯。读取时间 {snapshot['observed_at']}。")
            if row["state"].get("power") is not False:
                return chat_reply("未取得有效开关读数，未发送开灯指令。")
            if policy.get("room_lamp_control") is not True:
                return chat_reply("住宅模型建议开灯。当前员工会话未启用演示灯写入，未发送开灯指令。")
            if not policy.get("web_score_key_file"):
                return chat_reply("住宅模型建议开灯。当前员工会话尚未配置写入所需的评分签名，未发送开灯指令。")
        if action == "turn_off" and snapshot.get("absolute_lamp_power") is True:
            current = absolute_binding(policy, snapshot, row)
            if not current:
                return chat_reply("住宅模型选择关灯，现场未能核实该灯的绑定。")
            identity, named = current
            from .lamp_score_receipt import named_command
            if named_command(text) == (named["name"], False) and named["power"] and room_sample_current(snapshot):
                # Reuse the actual room score. The field executor independently rereads this physical lamp.
                signed = sign_named_room_power(policy, message, text, named, result)
                return request_lamp(request, policy, message, history, text, room_named=named, absolute_off=True,
                                    prepared_score=signed, timings=timings)
            if not lamp_review.interactive():
                return chat_reply(f"住宅模型建议关闭{named['name']}，请在员工对话核对。")
            offer = {"label":target, "name":named["name"], "action":action, "absolute_off":True,
                     "binding":identity, "raw_digest":lamp_review.raw_digest(text)}
            saved = lamp_review.lookup(policy, message, offer=offer)
            return finish_review(request, policy, message, text, history, saved)
        if action == "keep":
            return chat_reply(f"住宅模型选择保持{target}的当前状态。", history_read=True)
        description = names[action]
    except (APIError, OSError, KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error):
        return chat_reply("未取得与本次整房间读数匹配的模型回执。")
    finally:
        if purpose_offer is not None and purpose_offer[1].room_identity is not None:
            purpose_offer[1].room_identity.close()

    if demo_open:
        room_power = row["state"]["power"] if room_sample_current(snapshot) else None
        name = row.get("display_name")
        binding = snapshot.get("lamp_bindings", {}).get(name) if name else None
        if (room_power is False and binding and binding.get("bound") is True
                and not binding.get("target_handle")
                and sum(device.get("display_name") == name for device in snapshot["devices"]) == 1):
            signed = primary_room_score(policy, message, text, snapshot, result, timings)
            if isinstance(signed, str):
                return chat_reply(signed)
            if signed is not None:
                return request_lamp(request, policy, message, history, text, recheck_open=True, room_power=False,
                                    prepared_score=signed, timings=timings)
            room_power = None
        return request_lamp(request, policy, message, history, text, recheck_open=True, room_power=room_power,
                            timings=timings)

    if row["online"] is True:
        product = row["product_type"]
        if product == 3 and policy.get("room_named_lamp_control") is True and policy.get("web_score_key_file"):
            from .lamp_score_receipt import named_command

            command = named_command(text)
            if (command and text.strip() not in DEMO_OPEN_REQUESTS and command[0] == row.get("display_name")
                    and action == ("turn_on" if command[1] else "turn_off")
                    and row["state"].get("power") is (not command[1])):
                name = command[0]
                binding = snapshot.get("lamp_bindings", {}).get(name)
                if binding is not None and room_sample_current(snapshot):
                    named = {**binding, "name": name, "power": row["state"]["power"], "online": True}
                    if action == "turn_on" and binding.get("bound") is True and binding.get("target_handle"):
                        signed = sign_named_room_power(policy, message, text.strip(), named, result)
                        return request_lamp(request, policy, message, history, text, room_named=named,
                                            prepared_score=signed, employee_text=text, timings=timings)
                    return request_lamp(request, policy, message, history, text, room_named=named,
                                        employee_text=text, timings=timings)
                return request_lamp(request, policy, message, history, text, employee_text=text, timings=timings)
        if product == 6 and action in ("open", "close"):
            if policy.get("curtain_control") is not True:
                return chat_reply("当前员工会话尚未登记窗帘控制。")
            positions = policy.get("curtain_positions")
            if (isinstance(positions, list) and positions
                    and all(type(v) is int and 0 <= v <= 100 for v in positions)):
                allowed = "、".join(f"{v}%" for v in sorted(set(positions)))
                example = next((v for v in positions if v != row["state"].get("position_percent")), positions[0])
                return chat_reply(f"当前窗帘可选位置为 {allowed}。请选择目标位置，例如「把办公室窗帘调到{example}%」。")
            return chat_reply("当前窗帘按登记的位置操作。请用百分比指定本次目标位置。")
        if product == 6 and policy.get("curtain_control") is True and action == "position":
            if sum(device["product_type"] == 6 for device in snapshot["devices"]) == 1:
                return move_curtain(request, policy, message, text)
        if product in (7, 13) and action in ("close_contact", "open_contact"):
            # Older room schemas can select a device and direction without naming its channel.
            if result.get("room_model_format") in ("v2", "v3"):
                return scoped_contact_turn(request, policy, text, message, snapshot, expected=(target, action))
            return chat_reply("住宅模型尚未给出与当前读数匹配的具体通道，本次没有改变触点。")

    preview = f"住宅模型建议对{target}执行「{description}」。本次为预览，未操作设备。"
    command = lamp_preview_command(policy, row, snapshot["devices"], action, history)
    if command and command != text.strip():
        from . import lamp_review

        if not lamp_review.interactive():
            return chat_reply(preview)
        name = row.get("display_name", target)
        handle = None
        if command not in DEMO_OPEN_REQUESTS and command != DEMO_RESTORE:
            named = snapshot.get("lamp_bindings", {}).get(name) or read_status(policy, named_lamp=name)
            if not isinstance(named, dict) or named.get("bound") is not True or not named.get("target_handle"):
                return chat_reply(preview)
            handle = named["target_handle"]
        restore = last_restore_ref(history, handle) if action == "turn_off" else None
        offer = {"label": target, "name": name, "command": command, "handle": handle, "restore_ref": restore,
                 "action": action, "raw_digest": lamp_review.raw_digest(text)}
        saved = lamp_review.lookup(policy, message, offer=offer)
        return finish_review(request, policy, message, text, history, saved)
    return chat_reply(preview)


def primary_room_score(policy, message, field_text, snapshot, result, timings):
    """Bind the room decision to the old field protocol after a fresh primary-lamp read."""
    from .lamp_score_receipt import LAMP, lamp_context, sign

    fresh = timed_call(timings, "lamp_read", read_status, policy, lamp_observation=True)
    if not isinstance(fresh, dict):
        return fresh
    if fresh.get("online") is not True or fresh.get("power") is not False:
        return "复读演示灯时状态已变化，请按当前灯态重新发起请求。"
    if not room_sample_current(snapshot):
        return None
    advice = {k: result[k] for k in ("mode", "model", "executed", "inference_ms")}
    advice.update(model_action=result["action"], power_before=False)
    context = lamp_context(policy["actor"], policy["thread"], message, field_text.strip())
    try:
        return sign(policy["web_score_key_file"], advice, context, LAMP)
    except (OSError, ValueError):
        return "未能签发本次演示灯的房间评分回执，未发令。"


def legacy_lamp_turn(request, policy, message, text, history, snapshot, row, result, timings, *, named_primary=False):
    """Translate a scored single-lamp decision onto the enrolled field protocol."""
    name = row.get("display_name", row["label"])
    goal = result["action"] == "turn_on"
    power = row["state"].get("power")
    if row["online"] is not True or type(power) is not bool or not room_sample_current(snapshot):
        return chat_reply("没有取得目标灯的新鲜在线读数，本次未发令。")
    if power is goal:
        return chat_reply(f"{name}已处于请求的开关状态。", history_read=True)
    primary = row.get("demo_lamp") is True
    named = signed = handle = None
    if primary:
        if not policy.get("legacy_primary_control"):
            return chat_reply("当前员工会话未启用演示灯写入。")
        if sum(r.get("demo_lamp") is True for r in snapshot["devices"]) != 1:
            return chat_reply("现场演示灯绑定不唯一，未发令。")
        command = "打开办公室演示灯" if goal else DEMO_RESTORE
        if goal and (snapshot.get("primary_only") or named_primary) and policy.get("web_score_key_file"):
            signed = primary_room_score(policy, message, command, snapshot, result, timings)
            if not isinstance(signed, dict):
                return chat_reply(signed or "演示灯读数已过期，本次未发令。")
    else:
        from .lamp_score_receipt import named_command

        command = ("打开办公室" if goal else "关闭办公室") + name
        if (not policy.get("legacy_named_control") or not policy.get("web_score_key_file")
                or named_command(command) != (name, goal)
                or command in DEMO_OPEN_REQUESTS or sum(r.get("display_name") == name for r in snapshot["devices"]) != 1):
            return chat_reply(f"住宅模型选择了{name}，当前单灯入口无法核实该目标。")
        original = snapshot.get("lamp_bindings", {}).get(name)
        named = timed_call(timings, "lamp_read", read_status, policy, named_lamp=name)
        if (not isinstance(named, dict) or named.get("bound") is not True or named.get("online") is not True
                or named.get("name") != name or named.get("power") is not power or not room_sample_current(snapshot)):
            return chat_reply("复读未能核实原先选中的灯和状态，本次未发令。")
        handle = named.get("target_handle")
        if original is not None and (original.get("bound") is not True or original.get("target_handle") != handle):
            return chat_reply("评分后现场绑定发生变化，本次未发令。")
        if not handle and not (named_primary and original == {"bound": True} and policy.get("legacy_primary_control") is True):
            return chat_reply("现场未能核实该灯的写入绑定。")
        signed = sign_named_room_power(policy, message, command, named, result)
    restore = None if goal else last_restore_ref(history, handle)
    if not goal and not restore:
        return chat_reply("此单灯入口只能恢复一笔已确认的开灯操作，当前对话没有匹配的回执。")
    return request_lamp(request, policy, message, history, command, room_named=named, employee_text=text,
                        recheck_open=primary and goal, room_power=power, restore_reference=restore,
                        prepared_score=signed, timings=timings)


def route(request, booking_context=None):
    policy = _load_binding()
    if policy is None:
        return None
    cfg = runtime_config(request).get("configurable") or {}
    if str(cfg.get("thread_id")) != policy["thread"]:
        return None
    if cfg.get("user") is None or str(cfg["user"]) != policy["actor"]:
        return chat_reply("无法核实此对话的员工身份，本次未操作设备。请用登记的员工账号重新打开对话。")
    # Other middleware can add workspace context to the model-facing copy.
    # Use the latest original graph turn for the bound authenticated thread.
    messages = request.state.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, HumanMessage) or not last.id:
        return ModelResponse(result=[AIMessage(content="本次没有可核验的单灯请求。")])
    occurrence = cfg.get("mosswork_cron_occurrence")
    message = field_message_id(last)
    if occurrence != last.additional_kwargs.get("mosswork_cron_occurrence") or message is None:
        return chat_reply("无法核对这次定时投递的编号，请查看原预约的执行记录。")
    text = employee_text(last.content)
    if text is None:
        return chat_reply("请用简短文字说明办公室设备请求。")
    if policy.get("room_advice") is True:
        return route_room(request, policy, text, message, messages[:-1], booking_context)

    if "room_advice" not in policy and policy.get("status"):
        keys = ["actor", "thread", "status", "model_endpoint_sha256"]
        writer = all(policy.get(key) for key in ("host", "port", "service_key"))
        if writer:
            # Retain only operations supported by those old field bindings.
            # A control transport alone does not add group or property grants.
            keys.extend(("host", "port", "service_key", "web_score_key_file", "curtain_control",
                         "curtain_positions", "curtain_raw_request", "curtain_web_score_key_file", "curtain_policy_sha256",
                         "channel_control", "channel_web_score_key_file", "channel_policy_sha256"))
        scoped = {key: policy[key] for key in keys if key in policy}
        scoped["legacy_primary_reader"] = True
        if writer:
            scoped["legacy_field_transport"] = True
            scoped["legacy_primary_control"] = policy.get("room_lamp_control", True) is True
            scoped["legacy_named_control"] = policy.get("room_named_lamp_control", True) is True
        return route_room(request, scoped, text, message, messages[:-1])

    return route_individual(request, policy, text, message, messages[:-1])


def _model_purpose(request, text):
    return json.loads(score_advice(request, "residential.request.purpose.v1\n{}", text).text)


def scoped_advice(request, policy, text, message):
    """Ask for the purpose without disclosing any room observations."""
    if registered_model(request, policy):
        return _model_purpose(request, text)
    # Early deployments registered the model on the field service only.
    if "model_endpoint_sha256" in policy or policy.get("host") not in LOCAL_HOSTS:
        raise ValueError("No registered model for this binding")
    conn = http.client.HTTPConnection(policy["host"], policy["port"], timeout=25)
    try:
        body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
        conn.request("POST", "/request-purpose", json.dumps(body, ensure_ascii=False).encode("utf-8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + policy["service_key"]})
        reply = conn.getresponse()
        raw = reply.read(4097)
        if reply.status != 200 or len(raw) > 4096:
            raise ValueError("Field model unavailable")
        envelope = json.loads(raw)
        if not isinstance(envelope, dict) or envelope.get("message") != message:
            raise ValueError("Unmatched field model reply")
        return envelope["advice"]
    finally:
        conn.close()


def scoped_operation(result):
    if (not isinstance(result, dict) or result.get("mode") != "advice" or result.get("executed") is not False
            or result.get("model") != "home-decision-9b" or type(result.get("inference_ms")) is not int
            or result["inference_ms"] < 0):
        raise ValueError("Invalid purpose receipt")
    decision = (result["purpose"], result["operation"])
    if not all(isinstance(v, str) for v in decision):
        raise ValueError("Invalid scoped operation")
    return decision


def scoped_named_power(request, policy, text, message, history, *, opening_only=False):
    """Resolve the raw request against the old connection's actual lamp inventory."""
    if policy.get("room_named_lamp_control", True) is not True or not policy.get("web_score_key_file"):
        return chat_reply("此连接尚未登记点名灯具控制。")
    if not registered_model(request, policy):
        return chat_reply("当前会话未连接登记的 DGX 住宅模型。")
    snapshot = read_status(policy, named_inventory=True)
    if not isinstance(snapshot, dict):
        return chat_reply(snapshot)
    try:
        # Expose both the short gateway name and the qualified address used by this legacy office transport.
        # Keep the field lookup on the registered name and never derive a target from the employee text.
        names = set(snapshot["lamp_bindings"])
        devices = []
        for row in snapshot["devices"]:
            name = row["display_name"]
            address = "办公室" + name
            label = address if len(address) <= 50 and address not in names and not name.startswith("办公室") else name
            devices.append({**row, "label": label})
        snapshot = {**snapshot, "devices": devices}
        result = score_room(request, snapshot, text, require_groups=False)
        # This binding can execute one plain power decision. Other plans need their own executor.
        fields = {"mode", "model", "observed_at", "executed", "inference_ms", "target", "action",
                  "room_model_format", "compound_kelvin_supported"}
        allowed = ("keep", "turn_on") if opening_only else ("keep", "turn_on", "turn_off")
        primary = next((r for r in devices if snapshot["lamp_bindings"][r["display_name"]] == {"bound": True}), None)
        if (opening_only and primary and policy.get("room_lamp_control", True) is True
                and result.keys() <= fields and result.get("action") == "clarify"
                and room_sample_current(snapshot)):
            # A primary lamp also has the field role “演示灯”. Retain all other lamps as alternatives.
            alias = "办公室演示灯"
            if not any(r is not primary and (r["label"] == alias or r["display_name"] in (alias, "演示灯"))
                       for r in devices):
                role_rows = [{**r, "label": alias, "display_name": "演示灯", "demo_lamp": True}
                             if r is primary else r for r in devices]
                role_result = score_room(request, {**snapshot, "devices": role_rows}, text,
                                         require_groups=False, reviewed_format="v3")
                if role_result.get("target") == alias and role_result.get("action") in allowed:
                    # Restore the registered name for the field lookup, retaining the scored label.
                    devices = [{**r, "label": alias} if r is primary else r for r in devices]
                    snapshot = {**snapshot, "devices": devices}
                    result = role_result
        if result.keys() - fields or result["action"] not in allowed:
            return chat_reply("模型未选出可由此连接完整执行的单灯开关动作。")
        row, = (r for r in snapshot["devices"] if r["label"] == result["target"])
        name = row["display_name"]
        binding = snapshot["lamp_bindings"][name]
        if binding.get("bound") is not True:
            return chat_reply(f"现场单灯执行器未绑定这盏灯（{name}），未发令。")
        if not binding.get("target_handle") and policy.get("room_lamp_control", True) is not True:
            return chat_reply("当前员工会话未启用演示灯写入。")
        if result["action"] == "keep":
            return room_read_reply(policy, snapshot, row, result) if room_sample_current(snapshot) else chat_reply(
                "本次灯具读数已过期，请重新查询。")
        transport = {**policy, "legacy_named_control": True,
                     "legacy_primary_control": policy.get("room_lamp_control", True) is True}
        named_primary = not binding.get("target_handle")
        if named_primary and (opening_only or "打开办公室" + name in DEMO_OPEN_REQUESTS):
            row = {**row, "demo_lamp": True}
            snapshot = {**snapshot, "devices": [row if r["label"] == row["label"] else r for r in devices]}
        return legacy_lamp_turn(request, transport, message, text, history, snapshot, row, result, {},
                                named_primary=named_primary)
    except (APIError, http.client.HTTPException, OSError, KeyError, TypeError, ValueError):
        return chat_reply("未能用本次灯具清单核实模型选择的设备和开关动作。")


def scoped_contact_turn(request, policy, text, message, snapshot=None, *, expected=None):
    """Resolve a channel against the inventory, retaining the employee's original wording."""
    if not registered_model(request, policy):
        return chat_reply("当前会话未连接登记的 DGX 住宅模型。")
    individual = snapshot is None
    if individual:
        snapshot = read_status(policy, room=True, room_properties=True, scoped_read=True)
    if not isinstance(snapshot, dict):
        return chat_reply(snapshot)
    if not room_sample_current(snapshot):
        return chat_reply("通道读数已过期，请重新查询。")
    channels = {}
    catalog = []
    for row in snapshot["devices"]:
        kind = {7: "双路继电器", 13: "开关面板"}.get(row["product_type"])
        if not kind:
            continue
        label = row["label"]
        index = re.fullmatch(re.escape(kind) + r"([1-9][0-9]?)", label)
        for number, before in (row["state"].get("channel_power") or {}).items():
            component = f"{label}第{number}路触点"
            alias = f"{row.get('display_name', label)}第{number}路触点"
            catalog.append({**row, "label": component, "display_name": alias if len(alias) <= 50 else component,
                            "state": {"channel_power": {number: before}}})
            if index and number in ("1", "2", "3", "4", "5", "6") and (kind != "双路继电器" or int(number) <= 2):
                channels[component] = (row, kind, int(index[1]), int(number), before)
    try:
        # For larger installations keep every physical device in the normal room frame.
        # The v2 inventory contract admits at most thirteen selectable entries.
        if individual or len(catalog) > 13:
            result = score_room(request, snapshot, text, require_groups=False)
            target, action = result["target"], result["action"]
            rows = [row for row in snapshot["devices"] if row["label"] == target and row["product_type"] in (7, 13)]
            if (len(rows) == 1 and "room_contact" in result and action in ("close_contact", "open_contact")
                    and expected in (None, (target, action))):
                return execute_room_contact(policy, message, text, snapshot, rows[0], result)
            if action not in ("clarify", "close_contact", "open_contact"):
                return chat_reply("住宅模型没有选择立即切换一个触点，本次没有改变触点。")
            if action in ("close_contact", "open_contact") and len(rows) == 1:
                expected = (target, action)
        if 0 < len(catalog) <= 13:
            observation = {"observed_at": snapshot["observed_at"], "devices": catalog}
            result = score_room(request, observation, text, require_groups=False, reviewed_format="v2")
            selected = channels.get(result["target"])
            action = result["action"]
            if selected and action in ("close_contact", "open_contact", "keep"):
                row, kind, index, number, before = selected
                if (row["online"] is not True or type(before) is not bool or not room_sample_current(snapshot)
                        or expected not in (None, (row["label"], action))):
                    return chat_reply("所选触点的现场读数或模型动作未能核实，本次没有改变触点。")
                if action == "keep":
                    return chat_reply(f"住宅模型选择保持{row['label']}第 {number} 路的状态，本次没有改变触点。")
                goal = action == "close_contact"
                if before is goal:
                    return chat_reply(f"网关读到{row['label']}第 {number} 路已是目标状态，本次没有改变触点。")
                if expected is None:
                    # The full room has physical devices and group choices, including other device classes.
                    # Require an independent single-device decision before using the per-contact executor.
                    scope = score_room(request, snapshot, text, require_groups=False, reviewed_format="v3")
                    if (scope["target"], scope["action"]) != (row["label"], action):
                        return chat_reply("模型未能确认只操作这台设备的这一条触点，本次没有改变触点。")
                if not room_sample_current(snapshot):
                    return chat_reply("通道读数已过期，请重新查询。")
                return chat_reply(score_channel_target(request, policy, text, message, row["label"], kind, index,
                                                       number, goal, closed=before, reviewed_member=True))
    except (APIError, http.client.HTTPException, KeyError, TypeError, ValueError, OSError):
        return chat_reply("未取得与本次房间读数匹配的 DGX 触点评分。")
    return chat_reply("住宅模型未选定一个已登记触点及其目标状态，本次没有改变触点。")


def route_individual(request, policy, text, message, history):
    try:
        decision = scoped_operation(scoped_advice(request, policy, text, message))
    except (APIError, http.client.HTTPException, KeyError, TypeError, ValueError, OSError):
        return chat_reply("尚未取得当前员工会话的 DGX 单设备意图回执。请核对模型及现场服务版本。")

    if decision == ("read", "primary_state"):
        return chat_reply(read_status(policy))
    if decision == ("read", "inventory"):
        return chat_reply(read_status(policy, all_devices=True))
    if decision in (("read", "sensor_or_channel"), ("read", "unsupported")):
        return scoped_device_read(request, policy, text)
    if (decision == ("operate", "primary_on") and policy.get("status")
            and policy.get("room_named_lamp_control") is True and policy.get("web_score_key_file")):
        # A purpose classification alone does not identify the target when other lamps are enrolled.
        return scoped_named_power(request, policy, text, message, history, opening_only=True)
    if decision in (("operate", "primary_on"), ("undo_named", "primary_restore")):
        if policy.get("room_lamp_control", True) is not True or not all(policy.get(k) for k in ("host", "port", "service_key")):
            return chat_reply("此连接尚未登记演示灯控制。")
        restoring = decision[0] == "undo_named"
        ref = last_restore_ref(history, None) if restoring else None
        if restoring and not ref:
            return chat_reply("本对话尚无可核对的演示灯开灯回执。")
        command = DEMO_RESTORE if restoring else "打开办公室演示灯"
        return request_lamp(request, policy, message, history, command, employee_text=text, restore_reference=ref)
    if decision == ("operate", "channel_write"):
        return scoped_contact_turn(request, policy, text, message)
    if decision == ("operate", "named_power"):
        return scoped_named_power(request, policy, text, message, history)
    if decision in (("operate", "curtain_move"), ("read", "curtain_read")):
        if decision[0] == "operate" and policy.get("curtain_control") is True:
            return move_curtain(request, policy, message, text)
        if not registered_model(request, policy):
            return chat_reply("当前会话未连接登记的窗帘评分服务。")
        observation = read_status(policy, all_devices=True, curtain_observation=True)
        if not isinstance(observation, dict):
            return chat_reply(observation)
        if decision[0] == "read":
            return chat_reply(f"窗帘当前读数为 {observation['position']}%。")
        frame = "residential.curtain.observation.v1\n" + json.dumps(observation)
        return curtain_reply(score_advice(request, frame, text), SystemMessage(content=frame))
    passive = {("hold", "hold"): "已保持现场设备现状。", ("help", "help"): "可以查询已登记设备的状态，或指定设备和要执行的动作。",
               ("text", "text"): "已识别为文字处理请求，本设备会话仅提供设备操作和查询。",
               ("rule", "rule"): "已识别为未来规则，当前连接尚未支持自动化规则。",
               ("undo_latest", "undo_latest"): "这条旧连接不能核对不同设备的操作顺序，请点名要恢复的灯。"}
    return chat_reply(passive.get(decision, "请说明想查询或调整的具体设备。"))


def request_lamp(request, policy, message, history, text, *, recheck_open=False, room_named=None,
                 restore_reference=None, room_power=None, employee_text=None, prepared_score=None, after_submit=None,
                 timings=None, absolute_off=False, absolute_goal=None, history_binding=None, restoring=False, receipt_out=None,
                 single_scene_power=False, lamp_baseline=None, dashboard_power=False, on_power_sample=None):
    lamp_started = time.perf_counter()
    timings = {} if timings is None else timings
    named = None
    named_goal = None
    if absolute_off:
        absolute_goal = False
    absolute = type(absolute_goal) is bool
    if absolute:
        if (not isinstance(room_named, dict) or room_named.get("bound") is not True or
                type(room_named.get("power")) is not bool or not policy.get("web_score_key_file")):
            return chat_reply("未核实本条关灯请求的目标和现场状态。")
        named, name, named_goal = room_named, room_named["name"], absolute_goal
    elif not isinstance(text, str) or (text.strip() not in DEMO_OPEN_REQUESTS and text.strip() != DEMO_RESTORE):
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
    if absolute:
        body["text"] = text if employee_text is None else employee_text
    elif body["text"] == "恢复办公室演示灯" or named_goal is False:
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
    if policy.get("web_score_key_file") and (absolute or body["text"] != "恢复办公室演示灯"):
        advice = prepared_score
        if advice is None:
            advice = web_lamp_score(request, policy, message, body["text"], named=named, room_power=room_power,
                                    employee_text=employee_text, timings=timings)
        elif room_named is None:
            from .lamp_score_receipt import lamp_context, verify

            try:
                if not recheck_open or room_power is not False or not isinstance(advice, dict):
                    raise ValueError("Unmatched primary room score")
                verify(policy["web_score_key_file"], advice,
                       lamp_context(policy["actor"], policy["thread"], message, body["text"]), False)
            except (OSError, ValueError, TypeError):
                return chat_reply("房间评分与本次演示灯开灯请求不符，未发令。")
        elif isinstance(advice, dict):
            from .lamp_score_receipt import lamp_context, verify_named
            context = lamp_context(policy["actor"], policy["thread"], message, body["text"], named.get("target_handle"))
            try:
                verify_named(policy["web_score_key_file"], advice, context, name)
                if advice["power_before"] is not named["power"]:
                    raise ValueError("Changed power")
            except (OSError, ValueError):
                return chat_reply("下一盏灯的评分与本次成员或读数不符，未发送设备指令。")
        if not isinstance(advice, dict):
            return ModelResponse(result=[AIMessage(content=advice, response_metadata={"office_batch_failure": "scoring_failed"})])
        if absolute:
            expected = "keep" if named["power"] is absolute_goal else ("turn_on" if absolute_goal else "turn_off")
            if advice.get("model_action") != expected:
                return chat_reply("本次模型评分与目标开关状态不一致，未发令。")
        if recheck_open and (advice["power_before"] is not False or advice["model_action"] != "turn_on"):
            return chat_reply("复读目标灯后，当前状态或模型建议不再符合本次开灯条件。")
        body["advice"] = advice
        path = "/named-lamp-turn" if named is not None else "/scored-lamp-turn"
        if absolute:
            path = "/absolute-lamp-turn"
            if lamp_baseline is not None:
                body["baseline"] = lamp_baseline
        before = "开" if advice["power_before"] else "关"
        model_summary = f"操作前网关读数为{before}。DGX 建议 {advice['model_action']}，推理 {advice['inference_ms']} 毫秒。"
        if named is not None:
            if "target_handle" in named:
                body["target_handle"] = named["target_handle"]
            if named["bound"] is not True:
                return ModelResponse(result=[AIMessage(content=f"{name} · " + model_summary + "现场单灯执行器未绑定这盏灯，未发令。")])
            if not absolute and named_goal is False and named["power"] and not body.get("restore_for"):
                return ModelResponse(result=[AIMessage(content=f"{name} · " + model_summary + "当前授权只允许恢复本会话此前打开的灯，未找到对应的开灯回执。")])
    reply = "已尝试提交指令，执行结果待核对。请先查看现场账本，再决定是否重试。"
    if path == "/lamp-turn" and employee_text is not None and employee_text != body["text"]:
        body["employee_text"] = employee_text
    try:
        try:
            timed_call(timings, "control_connect", conn.connect)
            conn.sock.settimeout(200)  # The established bridge can wait for a slow field read or model turn.
        except OSError:
            return ModelResponse(
                result=[AIMessage(content=model_summary + "网页未能连接现场控制通道，本条指令未发送到办公室。",
                                  response_metadata={"office_batch_failure": "control_unreachable"})]
            )
        control_started = time.perf_counter()
        timings["lamp_to_submit"] = round((control_started - lamp_started) * 1000)
        headers = {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"}
        observe = (path == "/absolute-lamp-turn" and (receipt_out is None or single_scene_power) and after_submit is None
                   and callable(getattr(getattr(request, "runtime", None), "stream_writer", None)))
        if observe:
            headers["X-Office-Observe-Power"] = "1"
        sampling = (observe and single_scene_power and lamp_baseline is not None and on_power_sample is not None
                    and absolute and not restoring and receipt_out is not None)
        if sampling:
            headers["X-Office-Observe-Sample"] = "1"
        conn.request(
            "POST",
            path,
            json.dumps(body).encode(),
            headers,
        )
        if after_submit is not None:
            after_submit()
        response = conn.getresponse()
        prefix = b""
        if observe and response.status == 200 and response.getheader("X-Office-Power-Ack") == "1":
            timings["control_to_ack"] = round((time.perf_counter() - control_started) * 1000)
            device_progress(request, "power_ack")
            if (dashboard_power and absolute and not restoring and receipt_out is None
                    and not single_scene_power and not message.startswith("cron:")):
                power_delivery.acknowledge(policy, message, name, history_binding, absolute_goal, timings=timings)
            elif single_scene_power and absolute and not restoring and receipt_out is not None:
                power_delivery.scene_ack(policy, message, name, absolute_goal, timings)
                if sampling and response.getheader("Content-Type") == "application/x-ndjson":
                    prefix = response.readline(4097)
                    if prefix == b'{"stage":"power_sample"}\n':
                        prefix = b""
                        on_power_sample()
        raw = prefix + response.read(4097 - len(prefix))
        timings["control_request"] = round((time.perf_counter() - control_started) * 1000)
        if response.status == 403:
            reply = "本次会话或操作没有可用的现场授权。"
            return ModelResponse(result=[AIMessage(content=model_summary + reply,
                                                  response_metadata={"office_batch_failure": "field_forbidden"})])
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
                "pending_reconciliation": "执行结果待现场核对，尚未确认操作后的灯态",
                "restore_required": "上一轮开灯仍待恢复，请输入「恢复办公室演示灯」",
                "restore_unmatched": "此次恢复未匹配当前开灯记录，请核对现场账本",
            }
            status = receipt["status"]
            if absolute:
                if (receipt.get("environment") not in ("fixture","office") or receipt.get("requested_power") is not absolute_goal
                        or receipt.get("model_action") != advice["model_action"]):
                    raise ValueError("Mismatched absolute off receipt")
                if status == "power_observed" and (
                    receipt.get("power_after") is absolute_goal and receipt.get("gateway_ack") is True and receipt.get("executed") is True
                ):
                    summary[status] = "网关确认开灯，已读回开启" if absolute_goal else "网关确认关灯，已读回关闭"
                    if history_binding:
                        metadata["room_power_event"] = ("restored" if restoring else "power", history_binding,
                                                        advice["power_before"], absolute_goal)
                elif status == "already_at_state" and receipt.get("power_after") is absolute_goal and receipt.get("executed") is False:
                    metadata["room_power_event"] = "read"
                elif status != "pending_reconciliation" or receipt.get("executed") is not None:
                    raise ValueError("Unconfirmed absolute power receipt")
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
            if status == "restored" and body.get("restore_for"):
                # Keep the exact opening paired with this verified restore across transcript reloads.
                receipt["restore_for"] = body["restore_for"]
                metadata["office_lamp_restored_ref"] = body["restore_for"]
                if receipt.get("target_handle"):
                    metadata["office_lamp_target"] = receipt["target_handle"]
            if receipt.get("status") == "applied" and receipt.get("restore_ref") == message:
                metadata["office_lamp_restore_ref"] = message
                if receipt.get("target_handle"):
                    metadata["office_lamp_target"] = receipt["target_handle"]
            # These web intervals describe this submission. They may overlap and never enter the signed score.
            receipt["web_timing_ms"] = timings
            if receipt_out is not None:
                receipt_out.update(receipt)
            reply = (
                label + " · " + summary[receipt["status"]] + "\n\n" + json.dumps(receipt, ensure_ascii=False)
            )
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        pass
    finally:
        conn.close()
    return ModelResponse(result=[AIMessage(content=model_summary + reply, additional_kwargs=metadata)])


def request_curtain_position(policy, message, text, goal, advice=None, *, room_score=False, raw_request=False, receipt_out=None,
                             field_scene=None):
    if policy["host"] not in LOCAL_HOSTS:
        raise ValueError("Curtain service must use the registered local control bridge")
    body = {"actor": policy["actor"], "thread": policy["thread"], "message": message, "text": text}
    if advice is not None:
        body["advice"] = advice
    if raw_request and goal is not None:
        body["expected_position"] = goal
    endpoint = "/curtain-request" if raw_request else "/room-curtain-turn" if room_score else "/curtain-turn"
    if field_scene is not None:
        body["scene"] = field_scene
        endpoint = "/scene-curtain-request"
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
            endpoint,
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
            status = receipt["status"]
            observed_goal = receipt["requested_position"]
            if (
                receipt["message"] != message
                or receipt["environment"] not in ("fixture", "office")
                or (observed_goal is not None and (type(observed_goal) is not int or not 0 <= observed_goal <= 100))
                or (observed_goal is None and status in ("position_observed", "already_at_position"))
                or (goal is not None and observed_goal != goal)
            ):
                raise ValueError("Mismatched curtain receipt")
            goal = observed_goal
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
            if receipt_out is not None:
                receipt_out.update(receipt)
            reply = label + " · " + summary + "\n\n" + json.dumps(receipt, ensure_ascii=False)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        conn.close()
    return ModelResponse(result=[AIMessage(content=reply)])


def curtain_reply(response, frame):
    content = response.content
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    try:
        result = json.loads(content)
        observation = json.loads(frame.content.split("\n", 1)[1])
        if (
            result["mode"] != "advice"
            or result["model"] != "home-decision-9b"
            or result["executed"] is not False
            or type(result["position_before"]) is not int
            or result["position_before"] != observation["position"]
        ):
            raise ValueError("Unmatched model advice")
    except (ValueError, KeyError, TypeError):
        return ModelResponse(result=[AIMessage(content="DGX 回复未匹配本次窗帘读数，已停止处理。")])
    return ModelResponse(result=[AIMessage(content=json.dumps(result, ensure_ascii=False, indent=2))])


def _sensor_sample(policy, sample):
    # This evidence stays on the one pending turn. No sensor cache or second
    # gateway call. Include the complete ordered set so another sensor changing
    # cannot silently alter the meaning of a comparative query.
    rows = [r for r in sample["devices"] if r["product_type"] == 138]
    data = json.dumps([policy, rows], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sample["observed_at"], hashlib.sha256(data.encode()).digest()


class _FollowupRead:
    """One authenticated dashboard query while an earlier power receipt is open.

    No writer, device plan, claim or control ticket can leave this worker.
    The graph still owns the message, exact history comparison and final reply.
    """

    def __init__(self, policy, identity, group, pending, message, text, ref):
        self.policy, self.identity, self.group, self.pending = policy, identity, group, pending
        self.message, self.text, self.ref = message, text, ref
        self.stop = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="office-followup")
        self.control = self.advice = None
        self.scene_ticket = None

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def active(self):
        return not self.stop.is_set() and not self.pending.done()

    def prepare(self, context):
        actor, thread, prior = self.identity
        checked = _checked_request(context, actor, thread, self.message, self.ref, reading_during=prior)
        if checked is None:
            return None
        request, policy = checked
        if (policy != self.policy or not _history_read_mode(policy, notice_only=True)
                or not self.active()):
            return None
        costs = {}
        started = time.perf_counter()
        server = {}
        pair = first_room_read(request, policy, self.text, costs, server, with_history=True,
                               on_read=lambda _: None, followup_probe=True)
        if server.get("followup_probe_timeout"):
            costs["followup_probe_timeout"] = 1
        return request, pair, costs, started, time.perf_counter()

    def bind(self, state, runtime):
        # Run on the graph owner, after history loading and before the model node.
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        control = getattr(runtime, "control", None)
        if (self.control is not None or control is None or getattr(control, "drain_requested", False)
                or not self.active() or not isinstance(last, HumanMessage) or last.id != self.message
                or employee_text(last.content) != self.text or "mosswork_cron_occurrence" in last.additional_kwargs):
            return
        cfg = runtime_config(SimpleNamespace(runtime=runtime)).get("configurable") or {}
        if (cfg.get("user") is None or (str(cfg["user"]), cfg.get("thread_id")) != self.identity[:2]
                or "mosswork_cron_occurrence" in cfg or (cfg.get("model") or self.ref) != self.ref):
            return
        self.control = control
        # Pass only message IDs, never mutable message or graph objects, to the worker.
        ids = dict.fromkeys(field_message_id(m) for m in messages[:-1] if isinstance(m, HumanMessage) and m.id)
        self.advice = self.pool.submit(copy_context().run, self.score, ids)

    def score(self, ids):
        from . import lamp_review, room_power_history

        prepared = self.read.result()
        if prepared is None or not self.active():
            return None
        request, (snapshot, vote), _, _, ready = prepared
        if (not isinstance(snapshot, dict) or not vote or vote.get("action") != "delegate"
                or not room_sample_current(snapshot) or time.perf_counter() - ready > 1):
            return None
        policy = self.policy
        path = lamp_review._database().resolve(strict=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            events, latest = room_power_history.observed(
                policy, self.message, ids, history_bindings(policy, snapshot), connection=db)
        options = _score_options(policy, events, latest, room_capability_context(policy, self.text))
        key = _score_key(snapshot, self.text, vote, options)
        if (policy != _load_binding() or not registered_model(request, policy)
                or not _history_read_mode(policy, notice_only=True)
                or not _can_prepare(policy, self.message, reading_during=self.identity[2])
                or getattr(self.control, "drain_requested", False) or not self.active()):
            return None
        start = time.perf_counter()
        result = score_initial_room(request, snapshot, self.text, vote, **options)
        return key, result, start, time.perf_counter()

    def take(self, request, identity, group, policy, last, text, timings):
        if (not self.active() or self.control is None or getattr(request.runtime, "control", None) is not self.control
                or identity != self.identity or group != self.group or policy != self.policy
                or last.id != self.message or text != self.text):
            return None
        joined = time.perf_counter()
        try:
            prepared = self.read.result()
        except Exception:
            return None
        if not prepared:
            return None
        owner, pair, costs, start, ready = prepared
        now = time.perf_counter()
        # Retain only numeric probe diagnostics if the normal read has to run.
        # Its room_read and scene_catalog still describe the observation actually used.
        if not isinstance(pair[0], dict):
            timings["followup_discarded_ms"] = round(1000 * (ready - start))
            if costs.get("followup_probe_timeout"):
                timings["followup_probe_timeout"] = 1
            return None
        if (not self.active() or getattr(request, "model", None) is not owner.model or policy != _load_binding()
                or not _history_read_mode(policy, notice_only=True) or now - ready > 1
                or getattr(self.control, "drain_requested", False)
                or not room_sample_current(pair[0])):
            return None
        timings.update(costs)
        timings["followup_read_overlap_ms"] = round(1000 * max(0, min(joined, ready) - start))
        timings["followup_read_wait_ms"] = round(1000 * (now - joined))
        device_progress(request, "state_read")
        return pair

    def scored(self, snapshot, text, vote, options, timings):
        if self.advice is None:
            return None
        joined = time.perf_counter()
        try:
            offered = self.advice.result()
        except Exception:
            return None
        if not offered:
            return None
        key, result, start, end = offered
        if (key != _score_key(snapshot, text, vote, options) or self.stop.is_set()
                or time.perf_counter() - end > 1 or getattr(self.control, "drain_requested", False)
                or not _history_read_mode(self.policy, notice_only=True)):
            return None
        timings["room_model"] = round(1000 * (end - start))
        timings["followup_score_overlap_ms"] = round(1000 * max(0, min(joined, end) - start))
        timings["followup_score_wait_ms"] = round(1000 * (time.perf_counter() - joined))
        return result

    def matches_finished_scene(self, request, snapshot, last, history, options, result):
        """Only a joined sensor read can survive the preceding scene finishing."""
        ticket = self.scene_ticket
        if (ticket is None or self.group or ticket.identity != self.identity or ticket.result is not self.pending
                or not ticket.scene or not ticket.confirmed or not ticket.scene_sensors
                or not self.pending.done() or self.pending.cancelled() or self.pending.result() is not True
                or self.stop.is_set() or self.control is not request.runtime.control
                or not result or result.get("action") not in ("read_motion", "read_lux")
                or last.id != self.message or employee_text(last.content) != self.text
                or getattr(request, "model", None) is not self.read.result()[0].model
                or not _history_read_mode(self.policy, notice_only=True)):
            return False
        stamp, evidence = ticket.scene_sensors
        before, fingerprint = _sensor_sample(self.policy, snapshot)
        if (fingerprint != evidence or datetime.fromisoformat(stamp) <= datetime.fromisoformat(before)
                or not room_sample_current({"observed_at": stamp})):
            return False
        row, = (r for r in snapshot["devices"] if r["label"] == result["target"])
        if row["product_type"] != 138 or row["online"] is not True:
            return False
        field = "illuminance_lux" if result["action"] == "read_lux" else "motion_detected"
        if type(row["state"].get(field)) not in ((int, float) if field == "illuminance_lux" else (bool,)):
            return False
        events, latest = current_room_history(self.policy, snapshot, self.message, history)
        return (not events and latest is None and not options["events"] and options["latest"] is None
                and _score_options(self.policy, events, latest, room_capability_context(self.policy, self.text)) == options)


def read_during_power(request, identity, *, group, followup=None):
    """A fresh model-selected observation only. Nothing here can dispatch a command.

    A non-query returns to the normal route AFTER settlement, with its original
    history, a new observation and a new decision. Never reuse a speculative vote.
    """
    from . import room_power_history

    actor, thread, prior = identity
    try:
        policy = _load_binding()
        cfg = runtime_config(request).get("configurable") or {}
        messages = request.state.get("messages") or []
        last = messages[-1] if messages else None
        control = getattr(request.runtime, "control", None)
        if (not isinstance(last, HumanMessage) or not last.id or last.id == prior
                or "mosswork_cron_occurrence" in cfg or "mosswork_cron_occurrence" in last.additional_kwargs
                or cfg.get("user") is None or str(cfg["user"]) != actor or cfg.get("thread_id") != thread
                or not policy or (policy["actor"], policy["thread"]) != (actor, thread)
                or policy.get("room_advice") is not True
                or (group and policy.get("room_batch_control") is not True)
                or (not group and not (policy.get("room_lamp_control") is True
                                       or policy.get("room_named_lamp_control") is True))
                or not _parallel_read(policy, True) or not registered_model(request, policy)
                or getattr(control, "drain_requested", False)
                or not _can_prepare(policy, last.id, reading_during=prior)):
            return None
        text = employee_text(last.content)
        if text is None:
            return None
        history = messages[:-1]
        timings = {"during_group" if group else "during_power": True}
        prepared = followup.take(request, identity, group, policy, last, text, timings) if followup else None
        snapshot, vote = prepared or first_room_read(request, policy, text, timings, {}, with_history=True)
        if (not isinstance(snapshot, dict) or not vote or vote.get("action") != "delegate"
                or not room_sample_current(snapshot)):
            return None
        events, latest = current_room_history(policy, snapshot, last.id, history)
        context = room_capability_context(policy, text)
        options = _score_options(policy, events, latest, context)
        result = followup.scored(snapshot, text, vote, options, timings) if prepared else None
        settled = bool(prepared and not followup.active())
        if prepared and (getattr(control, "drain_requested", False) or not room_sample_current(snapshot)
                         or policy != _load_binding() or not registered_model(request, policy)):
            return None
        if settled:
            # Never carry an action across settlement. The original timed
            # observation must agree with the scene's later independent read.
            if not followup.matches_finished_scene(request, snapshot, last, history, options, result):
                return None
            timings["followup_scene_revalidated"] = 1
        if result is None:
            result = timed_call(timings, "room_model", score_initial_room, request, snapshot, text, vote, **options)
        target, action = result["target"], result["action"]
        if (result.get("executed") is not False or result.get("observed_at") != snapshot["observed_at"]
                or not room_sample_current(snapshot) or not registered_model(request, policy)
                or getattr(control, "drain_requested", False) or policy != _load_binding()):
            return None
        if "catalog" in context:
            from .office_scene_plan import device_scope_issue
            if device_scope_issue(context["catalog"], text, result):
                return None
        if (target, action) == ("room", "list_devices"):
            reply = room_inventory_reply(snapshot, history)
        elif action in ("read", "read_motion", "read_lux"):
            row, = (r for r in snapshot["devices"] if r["label"] == target)
            reply = office_booking.carry_time_question(room_read_reply(policy, snapshot, row, result), history)
        else:
            return None
        if not _can_prepare(policy, last.id, reading_during=prior):
            return None
    except (APIError, OSError, KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error, http.client.HTTPException):
        return None
    # Claim only an actual read. A failed claim cannot be converted into a new write.
    try:
        if settled:
            if (followup.stop.is_set() or getattr(control, "drain_requested", False)
                    or not registered_model(request, policy) or _load_binding() != policy):
                return None
            status = room_power_history.record_scene_read(policy, last.id, text, prior)
            if status == "changed":
                return None
        else:
            status = room_power_history.record_read(policy, last.id, text)
        if status is not None:
            return chat_reply("这条消息已受理，请核对原回执。")
    except (OSError, ValueError, sqlite3.Error):
        return chat_reply("未能登记这次查询，本次没有发出设备指令。")
    msg = reply.result[0]
    msg.additional_kwargs.pop("room_power_event", None)
    noun = "灯组" if group else "开关灯"
    if settled:
        msg.content = "以下为查询时的读数，已与场景完成时的传感器读数核对。\n" + msg.content
    else:
        msg.content = f"以下为查询时的读数，上一条{noun}指令请以单独回执为准。\n" + msg.content
    msg.response_metadata["office_room_timing"] = timings
    return reply


class LampTurn(AgentMiddleware):
    def __init__(self, context=None):
        self.context = context
        self.power = power_delivery.DashboardPower()
        self._followup = None
        self._hook_lock = threading.Lock()
        self._hook_sample = None

    @staticmethod
    def _turn_key(control, messages):
        last = messages[-1] if messages else None
        if control is not None and isinstance(last, HumanMessage) and last.id:
            return id(control), last.id

    def _hook_mark(self, key, now, *, consume=False):
        # At most one sample, no graph, message content or callback retained.
        # Interleaved turns can lose a sample but cannot inherit each other's spans.
        with self._hook_lock:
            if key is None or not self._hook_sample or key != self._hook_sample[0]:
                return None
            _, ended, metrics = self._hook_sample
            if consume:
                self._hook_sample = None
                metrics["agent_to_wrapper_ms"] = round((now - ended) * 1000)
                return metrics
            metrics.setdefault("agent_to_before_model_ms", round((now - ended) * 1000))

    def prepare_read_before_history(self, actor, thread, message, text, ref):
        if not self.power.busy():
            return _early_read.before_history(self.context, actor, thread, message, text, ref)
        identity = self.power.group or self.power.single
        if (self.context is None or self._followup is not None or not identity
                or identity[:2] != (actor, thread) or not message or message == identity[2]
                or not ref or not text or employee_text(text) != text or message.startswith("cron:")):
            return None
        policy = _load_binding()
        group = self.power.group is not None
        if (not policy or (policy.get("actor"), policy.get("thread")) != identity[:2]
                or (group and policy.get("room_batch_control") is not True)
                or not _history_read_mode(policy, notice_only=True)):
            return None
        turn = _FollowupRead(policy, identity, group, self.power.pending, message, text, ref)
        turn.scene_ticket = self.power.scene_ticket

        def release():
            if self._followup is turn:
                self._followup = None
            turn.close()

        self._followup = turn
        try:
            turn.read = turn.pool.submit(copy_context().run, turn.prepare, self.context)
            asyncio.get_running_loop().call_later(3, release)
            return release
        except Exception:
            release()
            return None

    def prepare_read_before_recall(self, state, runtime):
        if self.power.busy():
            return
        _idle_collection.cancel_pending()
        _early_read.start(self.context, state, runtime)

    async def abefore_agent(self, state, runtime):
        wall = time.time_ns() // 1_000_000
        started = time.perf_counter()
        if self.power.group or self.power.single:
            if self._followup is not None:
                try:
                    self._followup.bind(state, runtime)
                except Exception:
                    # A failed hint cannot interrupt a field receipt or a new turn.
                    self._followup.close()
            return
        await self.power.wait()
        waited = time.perf_counter()
        _idle_collection.cancel_pending()
        cancelled = time.perf_counter()
        _early_read.start(self.context, state, runtime)
        ended = time.perf_counter()
        key = self._turn_key(getattr(runtime, "control", None), state.get("messages"))
        if key is not None:
            metrics = {
                "agent_hook_started_at_ms": wall,
                "agent_hook_total_ms": round((ended - started) * 1000),
                "agent_power_wait_ms": round((waited - started) * 1000),
                "agent_idle_cancel_ms": round((cancelled - waited) * 1000),
                "agent_read_start_ms": round((ended - cancelled) * 1000),
            }
            with self._hook_lock:
                self._hook_sample = key, ended, metrics

    async def abefore_model(self, state, runtime):
        self._hook_mark(self._turn_key(getattr(runtime, "control", None), state.get("messages")), time.perf_counter())
        if self.power.group or self.power.single:
            return
        await self.power.wait()
        # Hosts without the recall hook still get the original preparation.
        # If recall already started it, the occupied slot prevents a second read.
        _idle_collection.cancel_pending()
        _early_read.report_before_model(self.context, state, runtime)
        _early_read.start(self.context, state, runtime)

    def before_model(self, state, runtime):
        # Synchronous integrations keep their original, consecutive path.
        return None

    def wrap_model_call(self, request, handler):
        result = route(request, self.context)
        if isinstance(result, office_booking.BookingTurn):
            return asyncio.run(office_booking.handle(result, request, self.context, runtime_config(request)))
        if isinstance(result, ModelRequest):
            frame = result.system_message
            response = result.model.invoke([frame, *result.messages])
            return curtain_reply(response, frame)
        return result if result is not None else handler(request)

    async def awrap_model_call(self, request, handler):
        control = getattr(getattr(request, "runtime", None), "control", None)
        key = self._turn_key(control, getattr(request, "messages", None))
        spans = self._hook_mark(key, time.perf_counter(), consume=True)
        try:
            identity = self.power.group or self.power.single
            if identity:
                group = self.power.group is not None
                pending = self.power.pending
                read = self._followup
                if read is not None and read.pending is not pending:
                    read = None
                query = await asyncio.to_thread(read_during_power, request, identity, group=group, followup=read)
                if query is not None:
                    return query
                # A conflicting request may use only a fresh post-settlement
                # observation. Unknown prior effects must be reconciled first.
                outcome = await asyncio.shield(pending)
                if group:
                    if not outcome or outcome[0] is not True:
                        return chat_reply("上一条灯组指令仍待核对，本次未发送设备指令。请先查询状态。")
                elif outcome is not True:
                    return chat_reply("上一条开关灯指令仍待核对，本次未发送设备指令。请先查询状态。")
                if getattr(control, "drain_requested", False):
                    return chat_reply("本次请求已停止，没有发送设备指令。")
            await self.power.wait()
            result = await self.power.route(_early_read.power_ticket(control), route, request, self.context)
        finally:
            _early_read.discard(control)
        if spans and isinstance(result, ModelResponse) and result.result:
            timing = result.result[0].response_metadata.get("office_room_timing")
            if isinstance(timing, dict):
                timing.update(spans)
        if isinstance(result, office_booking.BookingTurn):
            return await office_booking.handle(result, request, self.context, runtime_config(request))
        if isinstance(result, ModelRequest):
            frame = result.system_message
            response = await result.model.ainvoke([frame, *result.messages])
            return curtain_reply(response, frame)
        return result if result is not None else await handler(request)


def setup(ctx):
    _collection_timings.arm()
    _idle_collection.arm()
    ctx.middleware(LampTurn(ctx), priority=100)
