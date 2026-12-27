"""Presentation of validated, non-executing lab proposals for MossWork."""

from .preview import NAMES


def render(result, *, handshake_ms=0):
    if result["实物写入"] is not False or result["云端调用"] is not False:
        raise ValueError("invalid_lab_receipt")
    return format_plan(result, handshake_ms)


def format_plan(result, handshake_ms):
    plan = result["计划"]
    if plan is None:
        body = {
            "local_only": "这条请求需要留在本地，未交给其他模型。",
            "unsupported_projection": "暂时无法可靠区分目标和参数。",
            "no_explicit_target": "请明确指定合成房间里的灯。",
            "unverified_plan": "动作、时间或目标未通过复核，已停止。",
            "future_vs_now": "9B 判断为以后执行，本地复核却给出了立即操作的步骤。时间要求不一致，已停止。",
            "non_action": "9B 判断为咨询或文字请求，本地复核却给出了操作步骤。意图不一致，已停止。",
            "local_failed": "暂时无法取得本地 9B 的回复。",
            "local_review_failed": "本地复核没有返回有效结果。",
        }.get(result["结果"], "未取得完整且可核对的计划。")
    else:
        parts = []
        for step in plan["步骤"]:
            label, action, value = step["设备"], step["动作"], step["值"]
            if label not in NAMES.values():
                raise ValueError("unregistered_target")
            parts.append(
                {
                    "on": f"打开{label}",
                    "off": f"关闭{label}",
                    "keep": f"{label}维持现状",
                    "read": f"查看{label}的开关状态",
                    "bright": f"把{label}亮度调到 {value}%",
                    "delay_on": f"{value} 秒后打开{label}",
                    "delay_off": f"{value} 秒后关闭{label}",
                }[action]
            )
        for lamp in plan["保持原状"]:
            if lamp not in NAMES.values():
                raise ValueError("unregistered_target")
            parts.append(f"{lamp}保持不变")
        body = "，".join(parts) + "。"
    elapsed = result["总耗时毫秒"] / 1000
    setup = f"建连 {handshake_ms / 1000:.2f} 秒 · " if handshake_ms else ""
    return f"**合成房间 · 仅预览**\n\n{body}\n\n{result['路径']} · {setup}规划用时 {elapsed:.2f} 秒 · 未操作设备，未创建预约。"
