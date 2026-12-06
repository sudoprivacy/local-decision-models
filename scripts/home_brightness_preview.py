"""Relative brightness on a synthetic lamp, with one isolated demo home per run."""

import re
import secrets
import sqlite3
import unicodedata

CHOICES = {
    "brighten_relative": "把目标灯的亮度在当前数值上调高一些",
    "dim_relative": "把目标灯的亮度在当前数值上调低一些",
    "keep": "保持当前亮度，不做调整",
    "clarify": "所需的操作不清楚，询问屋主",
}
AMOUNT = r"(?P<n>[0-9]{1,3}|[一二两三四五六七八九十]{1,3})(?:个百分点|个点|点)?"
LAMP = r"(?:(?:帮我)?把)?(?:办公室的)?(?:演示)?(?:灯光|灯)?"
DEFAULT = re.compile(
    r"(?:以后|今后)(?:我说(?:调亮)?一点(?:时)?|调亮一点|默认)?(?:就|都)?(?:只)?(?:加|调高|增加)" + AMOUNT
)
ONCE = re.compile(r"(?:这次|这一次|本次)" + LAMP + r"(?:只|就)?(?:加|调亮|调高|增加)" + AMOUNT)
RELATIVE = re.compile(LAMP + r"(?:调亮|调高亮度|亮)(?:一?点(?:儿)?|一些)")


def number(value):
    if value.isascii() and value.isdigit():
        return int(value)
    digits = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if value in digits:
        return digits[value]
    if re.fullmatch("[一二三四五六七八九]?十[一二三四五六七八九]?", value):
        tens, units = value.split("十")
        return digits.get(tens, 1) * 10 + digits.get(units, 0)
    return 0


def intent(text):
    normalized = unicodedata.normalize("NFKC", text).strip().rstrip("。.!！")
    normalized = re.sub(r"[\s,，、]", "", normalized).removeprefix("请")
    if normalized in ("开始亮度测试", "重新开始亮度测试"):
        return "start", None
    if normalized in ("确认保存", "确认保存偏好"):
        return "confirm", None
    if normalized in ("取消保存", "取消修改"):
        return "cancel", None
    if normalized in ("查看亮度偏好", "当前默认步长是多少", "查看默认步长"):
        return "inspect", None
    for pattern, kind in ((DEFAULT, "propose"), (ONCE, "once")):
        match = pattern.fullmatch(normalized)
        if match:
            n = number(match["n"])
            return (kind, n) if 1 <= n <= 100 else ("clarify", None)
    if RELATIVE.fullmatch(normalized):
        return "relative", None
    if any(s in normalized for s in ("亮", "暗", "步长", "默认", "加", "确认", "保存", "取消")):
        return "clarify", None
    return None, None


class BrightnessPreview:
    def __init__(self, database):
        self.db = sqlite3.connect(database)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS demo_home ("
            "id TEXT PRIMARY KEY, step INTEGER NOT NULL, pending INTEGER, revision INTEGER NOT NULL)"
        )

    def run(self, text, reference, score):
        kind, amount = intent(text)
        if not kind:
            return None
        result = {
            "mode": "preview",
            "model": None,
            "user_request": text,
            "target": "mock-light-101",
            "executed": False,
            "proposed_call": None,
            "decision_source": "local_demo_workflow",
            "model_action": None,
        }
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if kind == "start" or (reference is None and kind in ("relative", "once", "propose", "inspect")):
                home = secrets.token_hex(16)
                self.db.execute("INSERT INTO demo_home VALUES (?, 10, NULL, 0)", (home,))
                revision = 0
            elif reference is None:
                return {**result, "status": "no_active_demo", "message": "请先输入「开始亮度测试」。"}
            else:
                home, revision = reference
            row = self.db.execute("SELECT * FROM demo_home WHERE id=?", (home,)).fetchone()
            if row is None:
                return {**result, "status": "unknown_demo", "message": "请重新开始亮度测试。"}
            step, pending = row["step"], row["pending"]
            if kind in ("propose", "confirm", "cancel") and revision != row["revision"]:
                status = "stale_preference"
            elif kind == "propose":
                pending, status = amount, "awaiting_confirmation"
            elif kind == "confirm" and pending is not None:
                step, pending, status = pending, None, "preference_saved"
            elif kind == "cancel" and pending is not None:
                pending, status = None, "preference_cancelled"
            elif kind in ("confirm", "cancel"):
                status = "no_pending_change"
            else:
                status = {
                    "start": "demo_ready",
                    "inspect": "current_preference",
                    "clarify": "clarify",
                    "once": "brightness_preview",
                    "relative": "brightness_preview",
                }[kind]
            if (step, pending) != (row["step"], row["pending"]):
                self.db.execute(
                    "UPDATE demo_home SET step=?, pending=?, revision=revision+1 WHERE id=?",
                    (step, pending, home),
                )
            current = self.db.execute("SELECT revision FROM demo_home WHERE id=?", (home,)).fetchone()[0]
        result.update(
            status=status,
            brightness_before_pct=40,
            default_step_pp=step,
            pending_step_pp=pending,
            preview_home=home,
            preference_revision=current,
        )
        if status == "awaiting_confirmation":
            result["message"] = f"当前默认步长仍为 {step} 个百分点。要保存为 {pending}，请回复「确认保存」。"
        elif status == "stale_preference":
            result["message"] = "此预览家庭的偏好有更新，请先核对最新值，再提出修改。"
        elif status == "clarify":
            result["message"] = "请说明要现在调亮、只改这次的步长，还是修改以后的默认步长。"
        if status != "brightness_preview":
            return result
        action, elapsed = score(text, step, amount)
        agrees = action == "brighten_relative"
        result.update(
            model="home-decision-9b",
            model_action=action,
            inference_ms=elapsed,
            decision_source="local_9b_and_demo_workflow",
            model_agrees=agrees,
        )
        delta = step if amount is None else amount
        target = min(100, 40 + delta)
        result.update(
            step_source="household_default" if amount is None else "this_request",
            requested_step_pp=delta,
            target_brightness_pct=target,
            target_source="demo_workflow",
        )
        if agrees:
            result["proposed_call"] = {
                "id": 1,
                "method": "gateway_set.prop",
                "nodes": [{"id": 101, "nt": 2, "set": {"l": target}}],
            }
        else:
            result["message"] = (
                "此数值仅为预览程序按步长计算的结果。9B 选择了其他动作，本轮没有生成网关调用。"
            )
        return result
