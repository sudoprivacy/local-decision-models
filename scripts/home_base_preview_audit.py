"""Score the displayed synthetic MossWork replies from an offline replay.

No model, browser, network or device calls. The capture process checks the
request/response binding and flags in flight. This audit checks ordering,
distinct bindings, the user-visible outcome and coverage of a pinned set.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from home_base_prepare import private_path, sha

from ldm.home_base import Device, Room, _references
from ldm.mentor.nine_wire import LAMPS
from ldm.mentor.web import format_plan

_TITLE = "**合成房间 · 仅预览**"
_ROOM = Room("合成房间", tuple(Device(n, "lamp") for n in LAMPS))
_TIP = "每次试用都从同一组模拟灯态开始。要控制实物，请在左侧选择「办公室设备助手」。"
_TERMINAL = re.compile(r"本地 9B[^\r\n]* · 规划用时 [0-9]+\.[0-9]{2} 秒 · 未操作设备，未创建预约。")
_EARLY_STOP = re.compile(r"停止 · 规划用时 [0-9]+\.[0-9]{2} 秒 · 未操作设备，未创建预约。")
# Refusal means a substantive stop or clarification. A broken connection or
# malformed inference cannot earn credit on a negative example.
_REFUSALS = (
    "no_explicit_target",
    "unsupported_projection",
    "invalid_amount",
    "duration_unsupported",
    "unverified_timing",
    "unverified_request",
    "unverified_keep",
    "unverified_plan",
    "unknown_location",
    "extra_effect",
    "uncertain_keep",
    "unconfirmed_roles",
    "unverified_lamp_scope",
    "power_conflict",
    "power_scope",
    "future_vs_now",
    "non_action",
)


def _body(code):
    result = {"结果": code, "计划": None, "路径": "本地 9B", "总耗时毫秒": 0}
    return format_plan(result, 0).split("\n\n")[1]


def _read(path, digest):
    private_path(path)
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("archive_digest_mismatch")
    return data


def _cases(data, refusals, errors):
    rows = json.loads(data)
    if type(rows) is not list or not 1 <= len(rows) <= 10000:
        raise ValueError("invalid_set")
    seen = {}
    for row in rows:
        if type(row) is not list or len(row) != 2:
            raise ValueError("invalid_example")
        text, expected = row
        if type(text) is not str or not text.strip() or len(text) > 300:
            raise ValueError("invalid_request")
        if expected is not None and (
            type(expected) is not str or not expected.strip() or expected in refusals | errors
        ):
            raise ValueError("invalid_expected_reply")
        if expected is not None:
            # Only named-lamp plans are supported by this synthetic preview.
            # Check the roster before inference, never derive a goal from it.
            named = set(_references(_ROOM, text))
            if not named or named != set(_references(_ROOM, expected)):
                raise ValueError("expected_target_mismatch")
        if seen.setdefault(text, expected) != expected:
            raise ValueError("conflicting_expectations")
    return rows


def _reply(line, text, seen):
    row = json.loads(line)
    if type(row) is not list or len(row) != 6:
        raise ValueError("invalid_capture")
    digest, server, total, message, hint, binding = row
    if (
        digest != sha(text.encode())
        or type(server) is not int
        or type(total) is not int
        or not 0 < server <= total
        or type(message) is not str
        or type(hint) is not bool
        or type(binding) is not str
        or not re.fullmatch("[0-9a-f]{64}", binding)
        or binding in seen
    ):
        raise ValueError("invalid_capture_binding")
    seen.add(binding)
    parts = message.split("\n\n")
    if (
        len(parts) != 4
        or parts[0] != _TITLE
        or not parts[1].strip()
        or not (_EARLY_STOP if parts[1] == _body("no_explicit_target") else _TERMINAL).fullmatch(parts[2])
        or parts[3] != _TIP
    ):
        raise ValueError("unexpected_preview_format")
    # Never score the logger's substring hint. Every preview, even an incorrect
    # action, includes a footer explaining that no devices were operated.
    return parts[1], server, total


def _timings(values):
    return {"median": median(values), "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1]}


def check_cases(cases, cases_sha256):
    """Check the frozen preview labels before a potentially expensive replay."""
    errors = {_body(code) for code in ("local_failed", "local_review_failed", "unknown")}
    refusals = {_body(code) for code in _REFUSALS}
    if refusals & errors:
        raise ValueError("invalid_refusal_keys")
    examples = _cases(_read(cases, cases_sha256), refusals, errors)
    return examples, refusals, errors


def audit(cases, cases_sha256, capture, capture_sha256):
    examples, refusals, errors = check_cases(cases, cases_sha256)
    lines = _read(capture, capture_sha256).splitlines()
    if not 0 < len(lines) <= len(examples):
        raise ValueError("invalid_capture_length")
    seen, answers, stats = set(), {}, Counter()
    durations, elapsed = [], []
    for (text, expected), line in zip(examples[: len(lines)], lines, strict=True):
        body, server, total = _reply(line, text, seen)
        durations.append(server)
        elapsed.append(total)
        answers.setdefault(text, set()).add(body)
        if body in errors:
            outcome = "unavailable"
        elif expected is None:
            outcome = "stopped" if body in refusals else "unexpected_reply"
        elif body in refusals:
            outcome = "withheld"
        else:
            outcome = "matched" if body == expected else "different_reply"
        stats[outcome] += 1
    return dict(
        requested=len(examples),
        received=len(lines),
        unique_received=len(answers),
        missing=len(examples) - len(lines),
        inconsistent_repeats=sum(len(v) > 1 for v in answers.values()),
        outcomes=dict(stats),
        server_ms=_timings(durations),
        roundtrip_ms=_timings(elapsed),
        all_matched=stats["matched"] + stats["stopped"] == len(examples),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cases-only", action="store_true")
    for name in ("cases", "capture"):
        parser.add_argument("--" + name, required=name == "cases", type=Path)
        parser.add_argument("--" + name + "-sha256", required=name == "cases")
    args = parser.parse_args()
    if args.check_cases_only:
        if args.capture is not None or args.capture_sha256 is not None:
            parser.error("Do not supply a capture when checking labels only.")
    elif args.capture is None or args.capture_sha256 is None:
        parser.error("The reply audit requires both capture arguments.")
    try:
        if args.check_cases_only:
            examples, _, _ = check_cases(args.cases, args.cases_sha256)
            print(json.dumps({"labels_checked": len(examples)}))
            return
        result = audit(args.cases, args.cases_sha256, args.capture, args.capture_sha256)
    except (OSError, ValueError, TypeError, RecursionError):
        parser.error("Invalid preview archive. Check the private paths, digests, and receipt format.")
    print(json.dumps(result, sort_keys=True))
    if not result["all_matched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
