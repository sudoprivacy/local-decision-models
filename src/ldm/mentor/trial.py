"""Fixed synthetic comparison. Explicit opt-in required to forward projected fixtures."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from .nine_wire import LAMPS
from .preview import display, local_candidate
from .privacy import Context, Exchange, Rejected
from .protected import ProtectedLab
from .routing import advise
from .session import Session

EXAMPLES = (
    "帮我打开灯带1",
    "把射灯亮度调到35%，同时关闭筒灯",
    "10秒后打开筒灯",
    "教我怎么打开射灯",
    "等女儿睡觉后把卧室筒灯关掉",
)


def compare(index, probe, bridge):
    """Use an independent local plan as a veto, never to fill in a model's missing actions."""
    if type(index) is not int or not 1 <= index <= len(EXAMPLES):
        raise ValueError("unknown_example")
    text = EXAMPLES[index - 1]
    ctx = Context("synthetic", "trial", "fixed-room-v1", LAMPS, True, False)
    trace = {"合成指令": text, "实物写入": False, "已创建预约": False, "老师回执": None}
    review = None
    checked = False

    def nine(raw):
        answer = probe("nine", raw)
        candidate = local_candidate(answer)
        trace["9B"] = {"动作": answer["result"]["action"], "候选": display(candidate)}
        return candidate

    def verify(candidate):
        nonlocal review, checked
        if not checked:
            checked = True
            try:
                local = Exchange(text, ctx, ttl=28)
            except Rejected:
                return False
            try:
                raw = probe("teacher", local.payload(ctx))
                # Only a reference for disagreement detection. No execution authority.
                review = local.consume(raw, ctx, lambda _: True)
            finally:
                local.close()
            trace["本地30B独立判断"] = display(review)
        return review is not None and candidate == review

    def project_only(payload):
        trace["交给老师的内容"] = {k: v for k, v in payload.items() if k != "request_id"}
        raw = bridge()(payload)
        trace["老师回执"] = bridge().receipt
        return raw

    out = advise(
        text,
        context=lambda: ctx,
        nine=nine,
        verify=verify,
        teacher=project_only,
        outbound_ready=lambda: bridge().ready(),
        ttl=105,
    )
    trace["路径"] = {"local": "本地候选通过复核", "teacher": "代号提案通过本地复核", "stop": "未采纳"}[
        out.route
    ]
    trace["原因"] = out.reason
    trace["计划"] = display(out.proposal)
    trace["耗时毫秒"] = {k: round(v) for k, v in out.elapsed_ms.items()}
    return trace


def _connect(stack, factory=Session):
    # Retry only the initial handshake. Neither a user turn nor a provider call
    # may be repeated after a timeout.
    try:
        return stack.enter_context(factory())
    except OSError:
        print("DGX 首次连接未成功，正在重新连接。尚未提交指令。", flush=True)
        return stack.enter_context(factory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-projected-synthetic", action="store_true", required=True)
    parser.add_argument("--all", action="store_true", help="Run each of the fixed examples once")
    args = parser.parse_args()
    print("合成房间对照 · 仅发送已审核的合成代号，可能产生模型费用。不会控制设备或创建预约。")
    try:
        with ExitStack() as stack:
            # The explicit synthetic trial can prepare an empty gate concurrently
            # with SSH. No user text or provider request is needed for startup.
            gate = ProtectedLab(args.manifest)
            stack.callback(gate.close)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            pending = pool.submit(gate.__enter__)
            try:
                probe = _connect(stack)
            except OSError:
                raise SystemExit("无法连接 dgx-office，未提交指令。请检查维护网络。") from None
            print(f"DGX 已连接，本次建连 {probe.setup_ms} 毫秒。", flush=True)

            def bridge():
                return pending.result()

            if args.all:
                for n in range(1, len(EXAMPLES) + 1):
                    print(json.dumps(compare(n, probe, bridge), ensure_ascii=False), flush=True)
                return
            for n, label in enumerate(EXAMPLES, 1):
                print(f"{n}. {label}")
            while True:
                choice = input("输入示例编号，回车退出 > ").strip()
                if not choice:
                    return
                if choice in map(str, range(1, len(EXAMPLES) + 1)):
                    print(json.dumps(compare(int(choice), probe, bridge), ensure_ascii=False, indent=2))
    except (EOFError, KeyboardInterrupt):
        return
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        raise SystemExit("未取得有效的对照回执，已停止。") from None


if __name__ == "__main__":
    main()
