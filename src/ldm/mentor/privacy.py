"""One-use home-plan exchange. Only a closed export vocabulary ever reaches the transport."""

from __future__ import annotations

import json
import re
import secrets
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from types import MappingProxyType

# These words are the release vocabulary, not an intent recognizer. Never pass
# an unmatched substring through to a provider, even after a successful NER pass.
_PUBLIC_WORDS = """
请 麻烦 帮我 先 然后 现在 以后 之前 同时 之后 再 一下 我想知道 我想 告诉我 看看 过 后
把 的 给 将 跟 和 都 也 只 一起 就 还 记得 帮忙 要 我 再过 等 一会儿
亮度 调到 调成 设为 设成 改为 只要 调 设置 设 设置为 到 就行
开灯 关灯 开启 关闭 打开 关掉 开着 开 关 关上 打开了 熄灭 熄了 点亮 灭了 亮着 亮了
不动 别动 保持原状 不要动 别碰 别管 保持不变 保持 不变 其他 不用管
不要 不要开 先别 别 不用 没让你 不 没有 没 是不是 是 还是 有没有 请问 教我 怎么 在 原样 就好
帮我写 写 一句 说明 查询 状态 预约 延迟 秒后 吗 吧 呢 了 只问 给我 只调
""".split()
_PUNCTUATION = {"，": "，", ",": "，", "。": "。", "？": "？", "?": "？", "、": "、", "；": "；"}
_WORDS = sorted(set(_PUBLIC_WORDS), key=lambda s: (-len(s), s))
_NUMBER = re.compile(r"([1-9][0-9]{0,4})(%|％|秒|分钟)")
# A sensitive context can never be downgraded by a display name or user text.
_LOCAL_CONTEXT = re.compile(r"视频|摄像|人脸|监控|门禁|门锁|开门|安防|报警|身份|密码|住址|卧室|女儿|儿子")
_VALID = {
    "on": None,
    "off": None,
    "read": None,
    "bright": "percent",
    "delay_on": "seconds",
    "delay_off": "seconds",
}


class Rejected(ValueError):
    """The exception contains a fixed code, never the offending content."""


@dataclass(frozen=True, repr=False)
class Step:
    target: str
    action: str
    value: int | None = None


@dataclass(frozen=True, repr=False)
class Plan:
    steps: tuple[Step, ...]
    preserve: frozenset[str] = frozenset()


@dataclass(frozen=True, repr=False)
class Context:
    # Only the local service supplies these fields. An LLM cannot opt in.
    actor: str
    session: str
    room_version: str
    lamps: Mapping[str, str]  # authorized display name -> stable local target
    permit_teacher: bool = False
    private: bool = True

    def __post_init__(self):
        # Snapshot the host's catalog, including when it is mutated in place.
        object.__setattr__(self, "lamps", MappingProxyType(dict(self.lamps)))


@dataclass(frozen=True)
class Projection:
    text: str
    targets: tuple[str, ...]
    values: tuple[str, ...]
    bindings: dict[str, tuple[str, str | int]] = field(repr=False, compare=False)


def project(text: str, ctx: Context) -> Projection:
    """Fail closed outside the reviewed subset. Local inference has already seen the original."""
    return _project(text, ctx, local=False)


def _project(text: str, ctx: Context, *, local: bool) -> Projection:
    if ctx.permit_teacher is not True or ctx.private is not False or _LOCAL_CONTEXT.search(text):
        raise Rejected("local_only")
    if (
        not 1 <= len(text) <= 300
        or not ctx.lamps
        or not all(isinstance(v, str) and v.strip() for pair in ctx.lamps.items() for v in pair)
    ):
        raise Rejected("unsupported_projection")
    names = sorted(ctx.lamps, key=len, reverse=True)
    pieces, tags, bindings = [], {}, {}
    choices = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
    secrets.SystemRandom().shuffle(choices)

    def tag(kind, raw):
        key = (kind, raw)
        if key not in tags:
            if not choices:
                raise Rejected("too_many_entities")
            prefix = {"lamp": "灯", "percent": "亮度值", "seconds": "时长"}[kind]
            tags[key] = prefix + choices.pop()
            bindings[tags[key]] = key
        return tags[key]

    pos = 0
    while pos < len(text):
        if text[pos] in " \t":
            pos += 1
            continue
        name = next((n for n in names if text.startswith(n, pos)), None)
        if name is not None:
            pieces.append(tag("lamp", ctx.lamps[name]))
            pos += len(name)
            continue
        amount = _NUMBER.match(text, pos)
        if amount:
            digits, unit = amount.groups()
            kind = "seconds" if unit in ("秒", "分钟") else "percent"
            value = int(digits) * (60 if unit == "分钟" else 1)
            if value > (86400 if kind == "seconds" else 100):
                raise Rejected("invalid_amount")
            pieces.append(tag(kind, value))
            pos = amount.end()
            continue
        if text[pos] in _PUNCTUATION:
            pieces.append(_PUNCTUATION[text[pos]])
            pos += 1
            continue
        # In “开灯带1” the public word “开灯” overlaps the device “灯带1”.
        # A lexical token must never absorb part of a protected entity.
        word = next(
            (
                w
                for w in _WORDS
                if text.startswith(w, pos)
                and not any(text.startswith(tuple(names), offset) for offset in range(pos + 1, pos + len(w)))
            ),
            None,
        )
        if word is None:
            # Local-only review can see residual Chinese words. Never use this
            # representation for provider traffic, logs, or shared diagnostics.
            if local and "\u4e00" <= text[pos] <= "\u9fff":
                pieces.append(text[pos])
                pos += 1
                continue
            raise Rejected("unsupported_projection")
        pieces.append(word)
        pos += len(word)

    targets = tuple(k for k, (kind, _) in bindings.items() if kind == "lamp")
    if not targets:
        raise Rejected("no_explicit_target")
    return Projection("".join(pieces), targets, tuple(k for k in bindings if k not in targets), bindings)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise Rejected("duplicate_field")
        obj[key] = value
    return obj


def _decode(reply: str) -> dict:
    if type(reply) is not str or not 1 <= len(reply) <= 8192:
        raise Rejected("invalid_envelope")
    try:
        value = json.loads(reply, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise Rejected("invalid_json") from None
    if type(value) is not dict or set(value) != {"request_id", "steps", "preserve"}:
        raise Rejected("invalid_envelope")
    return value


def _restore(value: dict, projection: Projection) -> Plan:
    if type(value["steps"]) is not list or type(value["preserve"]) is not list:
        raise Rejected("invalid_plan")
    if len(value["steps"]) + len(value["preserve"]) != len(projection.targets):
        raise Rejected("incomplete_scope")
    steps, devices, used = [], [], set()
    for item in value["steps"]:
        if type(item) is not dict or set(item) != {"target", "action", "value"}:
            raise Rejected("invalid_step")
        target, action, arg = item["target"], item["action"], item["value"]
        if type(action) is not str or action not in _VALID or target not in projection.targets:
            raise Rejected("invalid_operation")
        devices.append(target)
        param = None
        if _VALID[action]:
            if arg not in projection.values or projection.bindings[arg][0] != _VALID[action]:
                raise Rejected("invalid_parameter")
            used.add(arg)
            param = projection.bindings[arg][1]
        elif arg is not None:
            raise Rejected("unexpected_parameter")
        steps.append(Step(projection.bindings[target][1], action, param))
    if any(k not in projection.targets for k in value["preserve"]):
        raise Rejected("unknown_preserve")
    if Counter(devices + value["preserve"]) != Counter(projection.targets):
        raise Rejected("scope_mismatch")
    if set(projection.values) != used and steps:
        raise Rejected("missing_parameter")
    return Plan(tuple(steps), frozenset(projection.bindings[k][1] for k in value["preserve"]))


class Exchange:
    """A synchronous call owns its map. Nothing needs a shared or persistent alias store."""

    @staticmethod
    def _prepare(text, ctx):
        return project(text, ctx)

    def __init__(self, text: str, ctx: Context, *, ttl: float = 30.0, now=time.monotonic):
        if not 0 < ttl <= 120 or not all((ctx.actor, ctx.session, ctx.room_version)):
            raise Rejected("invalid_context")
        self._now = now
        self._deadline = now() + ttl
        self._projection = self._prepare(text, ctx)
        self._scope = (ctx.actor, ctx.session, ctx.room_version, dict(ctx.lamps))
        self._id = secrets.token_hex(12)
        self._lock = Lock()

    def _check(self, ctx):
        if self._projection is None:
            raise Rejected("already_consumed")
        if self._now() >= self._deadline:
            raise Rejected("expired")
        if (
            (ctx.actor, ctx.session, ctx.room_version, dict(ctx.lamps)) != self._scope
            or ctx.private is not False
            or ctx.permit_teacher is not True
        ):
            raise Rejected("stale_context")

    def _erase(self):
        self._scope = self._projection = None

    def close(self):
        with self._lock:
            self._erase()

    def payload(self, ctx: Context) -> dict:
        with self._lock:
            try:
                self._check(ctx)
            except Rejected:
                self._erase()
                raise
            p = self._projection
            return {
                "request_id": self._id,
                "instruction": p.text,
                "targets": list(p.targets),
                "values": list(p.values),
            }

    def consume(self, reply: str, ctx: Context, verify: Callable[[Plan], bool]) -> Plan:
        with self._lock:
            try:
                self._check(ctx)
                value = _decode(reply)
                if value["request_id"] != self._id:
                    raise Rejected("request_mismatch")
                plan = _restore(value, self._projection)
                if verify(plan) is not True:
                    raise Rejected("unverified_plan")
                self._check(ctx)
                return plan
            finally:
                self._erase()
