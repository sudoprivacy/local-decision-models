"""Offline adjudication of recorded scene decisions. No action is dispatched."""
from collections import Counter


def strong_nomination(answers, title):
    """Require the complete, unassisted speaker, full name and verb review."""
    if not isinstance(title, str) or not title.strip():
        return False
    if not isinstance(answers, (list, tuple)):
        return False
    return list(answers) in (["direct", title, "run"], ["direct", title, "run", "plain"])


def review_spec(raw, title, original):
    """Use the same employee turn for the original and three contextual assessments."""
    if not isinstance(raw, str) or not raw.strip() or not isinstance(title, str) or not title.strip():
        raise ValueError("An utterance and a nominated title are required")
    state, question, options = original
    if state != {"员工原话": raw}:
        raise ValueError("Turn differs from original purpose frame")
    context = {
        **state,
        "已登记场景": title,
        "场景使用约定": "单独说出场景名称，是请求现在启动该场景。遇到其他完整表达按其实际要求判断。",
    }
    detail = {"用户原话": raw, "场景名称": title}
    return [
        (context, question, options),
        (detail, "用户要求本助手现在做什么？",
         {"later": "等到指定时刻或条件满足再执行", "stop": "转述、模拟、暂缓、讲解、编辑或其他请求",
          "now": "现在按登记执行整套场景"}),
        (detail, "用户要本助手立刻完整执行原来的场景吗？",
         {"yes": "是，原话要求现在直接做", "no": "不属于这种情况"}),
    ]


def classify(record, timing):
    """Report a disagreement only. This function never offers a plan or changes a route."""
    if record["route"] != "run_scene" or record["purpose"] not in {"hold", "rule"}:
        return "out_of_scope"
    if not strong_nomination(record["primary"], record["selected_title"]):
        return "missing_nomination"
    if record["context"] != ["operate", "now", "yes"]:
        return "context_not_unanimous"
    if timing != "now":
        return "timing_not_now"
    return "disagreement"


def analyze(records, labels, timings):
    """Compare at fixed inputs. Holdouts have labels but cannot influence a vote."""
    counts = Counter()
    for record, label, timing in zip(records, labels, timings, strict=True):
        if label not in {"now", "later", "other", "negative"}:
            raise ValueError("Invalid expected timing")
        if timing not in {"now", "later", "other", "unknown"}:
            raise ValueError("Invalid vote")
        counts[label, classify(record, timing)] += 1
    if not counts:
        raise ValueError("No scene timing results")
    return counts
