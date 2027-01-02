"""Pin the synthetic preview, its displayed reply and independent expectations before a cron trial."""

import hashlib
import json
import re
from dataclasses import dataclass

from ldm.mentor.nine_wire import LAMPS
from ldm.mentor.privacy import Plan, Step, _unique_object
from ldm.mentor.room_delay import render


def _require(condition):
    if not condition:
        raise ValueError("unexpected_delay_rehearsal_input")


def _digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def _pinned(path, expected):
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 * 1024)
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected)
    data = json.loads(raw, object_pairs_hook=_unique_object)
    _require(type(data) is list and 0 < len(data) <= 16)
    return data


@dataclass(frozen=True)
class Trial:
    key: str
    name: str
    power: bool
    seconds: int
    held: tuple[str, ...]


def _check_expectation(expect):
    _require(type(expect) is dict and set(expect) == {"target", "power", "wait", "preserve"})
    name, power, seconds, held = (expect[k] for k in ("target", "power", "wait", "preserve"))
    _require(type(power) is bool and type(seconds) is int and 1 <= seconds <= 30)
    _require(
        name in LAMPS
        and type(held) is list
        and len(held) <= 1
        and name not in held
        and all(k in LAMPS for k in held)
    )
    return name, power, seconds, held


def validate_jobs(jobs):
    """Repeat the synthetic limits after expansion and before process creation."""
    _require(type(jobs) is list and 1 <= len(jobs) <= 16)
    seen = set()
    for trial, pin, mode in jobs:
        _require(type(trial) is Trial and type(trial.held) is tuple)
        _require(mode in ("apply", "cancel_queued", "cancel_saved", "cancel_late", "lost_receipt"))
        for value, length in ((trial.key, 32), (pin, 64)):
            _require(
                type(value) is str and len(value) == length and all(c in "0123456789abcdef" for c in value)
            )
        _require(trial.key not in seen)
        seen.add(trial.key)
        _check_expectation(
            dict(target=trial.name, power=trial.power, wait=trial.seconds, preserve=list(trial.held))
        )
    _require(sum(t.seconds for t, *_ in jobs) <= 90)


def verified(captures, expectations, messages):
    """Return only complete matches. An unexpected action aborts the entire replay."""
    _require(0 < len(captures) <= 16)
    trials, seen, withheld = [], set(), 0
    for i, (row, case, pair) in enumerate(zip(captures, expectations, messages, strict=True)):
        _require(type(row) is dict and type(case) is dict and type(pair) is list and len(pair) == 2)
        _require(set(row) == {"id", "i", "text_sha256", "ui_sha256", "proposal"})
        _require(type(row["i"]) is int and row["i"] == i)
        key = row["id"]
        _require(re.fullmatch("[a-f0-9]{32}", key) and key not in seen)
        seen.add(key)
        _require(set(case) == {"text", "expected"} and row["text_sha256"] == _digest(case["text"]))
        message, _elapsed = pair
        text, split, note = message.rpartition("\n\n")
        _require(
            split
            and note == "每次试用都从同一组模拟灯态开始。要控制实物，请在左侧选择「办公室设备助手」。"
            and _digest(text) == row["ui_sha256"]
            and len(text.split("\n\n")) == 3
        )
        _require(text.startswith("**合成房间 · 仅预览**\n\n") and text.endswith("未操作设备，未创建预约。"))
        expect, proposal = case["expected"], row["proposal"]
        if proposal is None:
            _require(
                text.split("\n\n")[1]
                in (
                    "未能核实完整方案，请补充或拆分要求。",
                    "没有得到完整、明确的操作计划。请说明要改哪些设备、哪些保持原样。",
                    "本次未生成操作计划。当前只预览「办公室」里的设备。如需操作，请说明要改哪些设备、哪些保持原样。",
                )
            )
            if expect is not None:
                _check_expectation(expect)
            withheld += int(expect is not None)
            continue
        _require(expect is not None)
        name, power, seconds, held = _check_expectation(expect)
        _require(
            type(proposal) is dict
            and set(proposal) == {"steps", "preserve"}
            and type(proposal["steps"]) is list
        )
        (step,) = proposal["steps"]
        _require(
            type(step) is dict
            and type(step.get("value")) is int
            and step
            == {"target": LAMPS[name], "action": "delay_on" if power else "delay_off", "value": seconds}
        )
        _require(proposal["preserve"] == [LAMPS[n] for n in held])
        plan = Plan((Step(**step),), frozenset(proposal["preserve"]))
        _require(render(plan) == text.split("\n\n")[1])
        names = {v: k for k, v in LAMPS.items()}
        trials.append(
            Trial(
                key,
                names[step["target"]],
                step["action"] == "delay_on",
                step["value"],
                tuple(names[k] for k in proposal["preserve"]),
            )
        )
    _require(trials and sum(t.seconds for t in trials) <= 90)
    return trials, withheld
