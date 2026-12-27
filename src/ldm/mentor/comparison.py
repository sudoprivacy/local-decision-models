"""Proposal-only comparison on the explicitly enabled synthetic employee profile."""

from __future__ import annotations

from time import perf_counter

from .preview import display, preview
from .privacy import Exchange, Rejected
from .web import format_plan


def compare_turn(text, *, probe, context, adapter, start_gate, plan_local=preview):
    """Local opinions precede egress. Never include either opinion in the external prompt."""
    started = perf_counter()
    ctx = context()
    if not ctx.actor or not ctx.session or not ctx.room_version or not ctx.permit_teacher or ctx.private:
        raise ValueError("unbound")
    result = plan_local(text, probe=probe)
    if context() != ctx:
        raise ValueError("stale_context")
    plan = result["计划"]

    def finish(state, note, *, accepted=False, receipt=None):
        # Keep neither the temporary alias map nor the source instruction in the receipt.
        out = {
            "state": state,
            "note": note,
            "route": result["路径"],
            "power_review": result.get("单灯复核", False),
            "named_review": "逐灯复核" in result.get("9B", {}),
            "plan": plan if accepted else None,
            "reason": result["结果"],
            "elapsed_ms": round(1000 * (perf_counter() - started)),
            "receipt": receipt,
        }
        if context() != ctx:
            raise ValueError("stale_context")
        return out

    if plan is None:
        return finish("stopped", "未向外部老师发送请求。")
    if result["路径"] == "本地 9B" or not any(s["动作"] not in ("read", "keep") for s in plan["步骤"]):
        return finish("local", "本地已处理，未调用外部老师。", accepted=True)

    # Use a new, strict projection. The DGX-only review may contain residual
    # Chinese words. That representation must never be used on this route.
    try:
        exchange = Exchange(text, ctx, ttl=105)
    except Rejected:
        return finish("local_only", "本句仅在本地规划，未调用外部老师。", accepted=True)
    sent = False
    try:
        payload = exchange.payload(context())
        supported = adapter.supports(payload)
        if supported is False:
            return finish(
                "outside_suite", "超出已审核的合成句型，仅显示本地计划，未调用外部老师。", accepted=True
            )
        if supported is not True or context() != ctx:
            raise ValueError("invalid_preflight")
        gate = start_gate()
        if gate is not adapter or gate.ready() is not True:
            raise ValueError("not_ready")
        payload = exchange.payload(context())
        sent = True
        raw = gate(payload)
        if gate.ready() is not True:
            raise ValueError("gate_changed")
        receipt = gate.receipt
        if type(receipt) is not dict or receipt.get("model") != "claude-opus-5-5":
            raise ValueError("missing_receipt")
        # Strict equality includes requested order, every target, value and keep.
        try:
            exchange.consume(raw, context(), lambda proposal: display(proposal) == plan)
        except Rejected:
            return finish("disagree", "外部提案与本地复核不一致，或未通过校验。已停止。", receipt=receipt)
        return finish(
            "verified",
            "外部老师收到带临时代号的合成指令，完整计划通过本地复核。",
            accepted=True,
            receipt=receipt,
        )
    except Exception:
        note = "未能核实外部回执，已停止。未自动重发。" if sent else "保护通道未就绪，未向外部老师提交。"
        return finish("failed", note)
    finally:
        exchange.close()


def render_comparison(out, *, handshake_ms=0):
    receipt = out["receipt"]
    route = out["route"]
    if receipt:
        route += f" → {receipt['model']} · 外部模型 {receipt['provider_ms'] / 1000:.2f} 秒"
    body = format_plan(
        {
            "计划": out["plan"],
            "结果": out["reason"],
            "路径": route,
            "单灯复核": out.get("power_review", False),
            "逐灯复核": out.get("named_review", False),
            "总耗时毫秒": out["elapsed_ms"],
        },
        handshake_ms,
    )
    lines = body.split("\n\n")
    if out["state"] in ("failed", "disagree"):
        lines[1] = out["note"]
    else:
        lines[1] += "\n\n" + out["note"]
    return "\n\n".join(lines)
