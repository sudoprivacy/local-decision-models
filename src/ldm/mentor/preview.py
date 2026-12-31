"""Read-only terminal lab. All inference stays on the configured DGX."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from time import perf_counter

from .nine_wire import LAMPS
from .privacy import Context, Exchange, Plan, Rejected, Step, _project
from .routing import advise
from .session import Session

NAMES = {v: k for k, v in LAMPS.items()}
_AMOUNTS = re.compile(r"(?<![.\d+-])([1-9][0-9]{0,4})(%|％|秒|分钟)")
_HAN_TIME = re.compile(r"([零〇一二两三四五六七八九十百千万半几多点负]+)(秒|分钟)")
_DIGITS = "一二三四五六七八九"
_SMALL = {n: i for i, n in enumerate(_DIGITS, 1)} | {"两": 2}
_SMALL.update(
    {
        ("" if tens == 1 else _DIGITS[tens - 1]) + "十" + ones: tens * 10 + i
        for tens in range(1, 10)
        for i, ones in enumerate(("", *_DIGITS))
    }
)


def _local_amount_text(text, lamps=LAMPS):
    """Bind one unambiguous Han duration to the same local value as its digit form.

    Never rewrite the original model request or expand the outbound vocabulary.
    The model still decides whether this is a request, a cancellation or a delay.
    """
    numbered = tuple(name for name in lamps if name and name[-1].isdecimal())
    # A continuous digit run has no reliable device/value boundary. Do not
    # turn an unknown lamp number into a known lamp plus a smaller duration.
    if any(re.search(re.escape(name) + r"\d", text) for name in numbered):
        raise Rejected("invalid_amount")
    match = _HAN_TIME.search(text)
    if not match:
        return text
    before, after = text[: match.start()], text[match.end() :]
    number, unit = match.groups()
    # A final 时 can belong to a duration introducer. Bare 时, 小时 and
    # numeric clock prefixes still indicate a potentially compound time.
    boundary = before.rstrip()
    if (
        (
            not boundary.endswith(numbered)
            and not boundary.endswith(("延时", "倒计时", "定时"))
            and re.search(r"[\d.+\-−分时第约]$", boundary)
        )
        or re.match(r"\s*钟?(?:半|多|余|左右)", after)
        or re.search(r"秒|分钟|小时", before + after)
    ):
        raise Rejected("invalid_amount")
    # Keep the original script boundary after conversion, including when
    # normalization would otherwise create a device name absent from the text.
    before += " "
    if number == "半" and unit == "分钟":
        return before + "30秒" + after
    if number not in _SMALL:
        raise Rejected("invalid_amount")
    return before + str(_SMALL[number]) + unit + after


class _LocalReview(Exchange):
    """The local Unix socket accepts language that the outbound gate cannot export."""

    @staticmethod
    def _prepare(text, ctx):
        if re.search(r"爸妈|父母|家人|孩子|妈妈|爸爸|睡觉|回家|指纹|住户", text):
            raise Rejected("local_only")
        return _project(_local_amount_text(text, ctx.lamps), ctx, local=True)


def _bound_values(text, plan):
    """Check complete numeric literals. Never let a timed request become immediate."""
    try:
        residual = _local_amount_text(text)
    except Rejected:
        return False
    for name in LAMPS:
        residual = residual.replace(name, " ")
    if re.search(r"[\d%％]|秒|分钟", _AMOUNTS.sub("", residual)):
        return False
    requested = set()
    for digits, unit in _AMOUNTS.findall(residual):
        value = int(digits) * (60 if unit == "分钟" else 1)
        kind = "bright" if unit in ("%", "％") else "delay"
        if value > (100 if kind == "bright" else 86400):
            return False
        requested.add((kind, value))
    used = set()
    for step in plan.steps:
        if step.action in ("bright", "delay_on", "delay_off"):
            if type(step.value) is not int:
                return False
            used.add(("bright" if step.action == "bright" else "delay", step.value))
        elif step.action not in ("on", "off", "read", "keep") or step.value is not None:
            return False
    return not plan.steps or used == requested


def local_candidate(raw):
    r = raw["result"]
    if raw.get("model") != "home-decision-9b" or raw.get("executed") is not False:
        raise ValueError("invalid_receipt")
    op = {"turn_on": "on", "turn_off": "off", "read": "read", "keep": "keep"}.get(r["action"])
    value = None
    if r["action"] in {"dim", "brighten"} and r.get("room_brightness", {}).get("mode") == "set":
        op = "bright"
        value = r["room_brightness"]["goal"]
    if op is None:
        return None
    devices = r.get("members") if r.get("target") == "group" else [r.get("target")]
    if not devices or not all(name in NAMES for name in devices):
        return None
    return Plan(tuple(Step(device, op, value) for device in devices))


def display(plan):
    if plan is None:
        return None
    return {
        "步骤": [{"设备": NAMES[s.target], "动作": s.action, "值": s.value} for s in plan.steps],
        "保持原状": sorted(NAMES[t] for t in plan.preserve),
    }


def preview(text, *, probe, private=False, use_local_teacher=True):
    """Show coverage and structural validity only. These checks cannot authorize execution."""
    ctx = Context("synthetic", "offline", "v1", LAMPS, True, private)
    trace = {"实物写入": False, "云端调用": False}
    targets = {label for name, label in LAMPS.items() if name in text}
    paired = None
    answer = None

    def infer(raw):
        nonlocal answer
        if paired is None:
            response = probe("nine", raw)
        else:
            response, answer = probe.paired(raw, paired.payload(ctx))
        plan = local_candidate(response)
        trace["9B"] = {
            "动作": response["result"]["action"],
            "候选": display(plan),
            "DGX耗时毫秒": response["elapsed_ms"],
        }
        if trace["9B"]["动作"] == "clarify" and response["result"].get("target") not in (None, "clarify"):
            trace["9B"]["待确认目标"] = NAMES.get(response["result"]["target"])
            if response.get("named_review"):
                trace["9B"]["逐灯复核"] = response["named_review"]
            if "unchanged_power" in response:
                trace["9B"]["保持时灯态"] = response["unchanged_power"]
        # A group prediction can cover two lamps while silently extending an
        # action to a target the user asked to leave alone. Check each role.
        return plan if len(targets) == 1 else None

    def covers(plan):
        # Presence checks, independent of the reference answers and the generated intent.
        ids = [s.target for s in plan.steps] + list(plan.preserve)
        if not targets or len(ids) != len(targets) or set(ids) != targets:
            return False
        action = trace["9B"]["动作"]
        if action in {"help_request", "text_request"} and plan.steps:
            trace["冲突"] = "non_action"
            return False
        if action == "future_rule" and any(
            s.action not in {"delay_on", "delay_off", "read"} for s in plan.steps
        ):
            trace["冲突"] = "future_vs_now"
            return False
        return _bound_values(text, plan)

    start = perf_counter()
    if len(targets) > 1 and not private and use_local_teacher and callable(getattr(probe, "paired", None)):
        try:
            paired = _LocalReview(text, ctx, ttl=60)
        except Rejected:
            # The raw instruction still goes to 9B. The ordinary policy checks
            # below must precede any attempt to ask a second model.
            pass
    result = advise(text, context=lambda: ctx, nine=infer, verify=covers)
    route, reason, proposal = result.route, result.reason, result.proposal
    if paired is not None and reason != "teacher_unavailable":
        paired.close()
    if use_local_teacher and reason == "teacher_unavailable":
        try:
            review = paired or _LocalReview(text, ctx, ttl=60)
            try:
                payload = review.payload(ctx)
                # The display and application logs must not echo residual local text.
                trace["本地30B代号"] = {k: payload[k] for k in ("targets", "values")}
                if paired is not None:
                    raw = answer
                    if not isinstance(raw, str):
                        raise ValueError("missing_review")
                else:
                    raw = probe("teacher", dict(payload, local_review=True))
                proposal = review.consume(raw, ctx, covers)
                route = "teacher"
            finally:
                review.close()
        except Rejected as exc:
            reason = str(exc)
            if reason == "unverified_plan" and "冲突" in trace:
                reason = trace["冲突"]
        except ValueError as exc:
            reason = (
                str(exc)
                if str(exc) in ("duration_unsupported", "unverified_timing")
                else "local_review_failed"
            )
        except (OSError, KeyError, TypeError, subprocess.SubprocessError):
            reason = "local_review_failed"
    return trace | {
        "路径": {"stop": "停止", "local": "本地 9B", "teacher": "本地 9B → 本地 30B 对照"}[route],
        "结果": "仅检查范围与格式，语义待核对" if proposal else reason,
        "计划": display(proposal),
        "总耗时毫秒": round((perf_counter() - start) * 1000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", nargs="?")
    parser.add_argument("--private", action="store_true", help="Keep this request on the primary local model")
    parser.add_argument("--nine-only", action="store_true")
    args = parser.parse_args()
    print("合成房间试用 · 不控制设备，不调用云端。筒灯、射灯已开，灯带1、灯带2已关，亮度均为85%。")
    try:
        with Session() as session:
            print(f"已连接 DGX，首次建连 {session.setup_ms} 毫秒。下方总耗时从每次提交开始计算。")
            interact(args, session)
    except (KeyboardInterrupt, EOFError):
        return
    except OSError:
        raise SystemExit("无法建立会话，请检查 dgx-office 连接。") from None


def interact(args, session):
    while True:
        try:
            text = args.instruction or input("指令（回车退出）> ")
            if not text.strip():
                return
            if len(text) > 300:
                raise ValueError("too_long")
            session.samples.clear()
            result = preview(text, probe=session, private=args.private, use_local_teacher=not args.nine_only)
            result["分段"] = session.samples
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except (KeyboardInterrupt, EOFError):
            return
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            print("未取得有效的模型回执。请检查 dgx-office 连接及本地模型服务。")
            if args.instruction:
                raise SystemExit(1) from None
        if args.instruction:
            return


if __name__ == "__main__":
    main()
