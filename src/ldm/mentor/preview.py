"""Read-only terminal lab. All inference stays on the configured DGX."""

from __future__ import annotations

import argparse
import json
import subprocess

from .nine_wire import LAMPS
from .privacy import Context, Plan, Step
from .routing import advise
from .session import Session

NAMES = {v: k for k, v in LAMPS.items()}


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

    def infer(raw):
        response = probe("nine", raw)
        plan = local_candidate(response)
        trace["9B"] = {
            "动作": response["result"]["action"],
            "候选": display(plan),
            "DGX耗时毫秒": response["elapsed_ms"],
        }
        return plan

    def compare(payload):
        trace["本地30B输入"] = {k: v for k, v in payload.items() if k != "request_id"}
        return probe("teacher", payload)

    def covers(plan):
        # Presence checks, independent of the reference answers and the generated intent.
        ids = [s.target for s in plan.steps] + list(plan.preserve)
        if not targets or len(ids) != len(targets) or set(ids) != targets:
            return False
        for step in plan.steps:
            if step.action == "bright":
                if type(step.value) is not int or not 1 <= step.value <= 100:
                    return False
                if f"{step.value}%" not in text.replace("％", "%"):
                    return False
            elif step.action in ("delay_on", "delay_off"):
                if type(step.value) is not int or not 1 <= step.value <= 86400:
                    return False
            elif step.action not in ("on", "off", "read", "keep") or step.value is not None:
                return False
        return True

    result = advise(
        text,
        context=lambda: ctx,
        nine=infer,
        verify=covers,
        teacher=compare if use_local_teacher else None,
        # Simulation is hard-wired to the DGX local Unix socket. No network egress mount.
        outbound_ready=lambda: True,
        ttl=60,
    )
    return trace | {
        "路径": {"stop": "停止", "local": "本地 9B", "teacher": "本地 9B → 本地 30B 对照"}[result.route],
        "结果": "仅检查范围与格式，语义待核对" if result.proposal else result.reason,
        "计划": display(result.proposal),
        "总耗时毫秒": round(result.elapsed_ms["total"]),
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
