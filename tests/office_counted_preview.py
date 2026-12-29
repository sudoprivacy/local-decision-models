"""Opt-in MossWork middleware replay with pinned local scores and a simulated transport."""

import io
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ldm.mentor import office_preview

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_counted_messages():
    import home_base_counted_preview as adapter
    import home_base_lamp_rehearsal as lab
    from home_base_lamp_bridge import compare
    from home_base_pair_verdict import digest

    method = os.environ["LDM_COUNTED_REVIEW"]
    sources = [
        (os.environ["LDM_REPLAY_" + key], os.environ["LDM_REPLAY_" + key + "_SHA256"])
        for key in ("INPUTS", "PROPOSALS", "REVIEWS")
    ]
    batch = list(lab.paired_rows(*sources, counted_review=method))
    inputs, trials = (lab._rows(*s) for s in sources[:2])
    assert all(row == adapter.record(row["text"]) for row in inputs)
    client = Path(__file__).with_name("office_counted_preview_client.py")
    counts = Counter()
    cmd = [os.environ["LDM_WEB_PYTHON"], "-I", "-B", str(client)]
    with ThreadPoolExecutor(max_workers=1) as worker:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:

            def send(value):
                proc.stdin.write(json.dumps(value).encode() + b"\n")
                proc.stdin.flush()
                return json.loads(worker.submit(proc.stdout.readline).result(timeout=20))

            try:
                assert "原来的" in send([inputs[0]["text"], "other"])["text"]
                assert "一条简短文字" in send([inputs[0]["text"], "cron"])["text"]
                seen = set()
                for i, (room, text, plan, req, reply, names) in enumerate(batch):
                    answer = compare(
                        room, text, plan, req, reply, registered_rooms=names, counted_review=method
                    )
                    calls = []

                    def submit(row):
                        assert row == inputs[i]
                        calls.append("student")
                        return trials[i]

                    def complete(*q):
                        assert digest(q) == req["question_sha256"]
                        calls.append("review")
                        return reply["raw"]

                    packet = send([text, "turn"])["payload"]
                    assert packet["text"] == text and packet["synthetic_preview"] is True
                    assert packet["request_id"] not in seen
                    seen.add(packet["request_id"])
                    source, target = io.BytesIO(json.dumps(packet).encode() + b"\n"), io.BytesIO()
                    planner = adapter.planner(submit, complete, version=method)
                    office_preview.serve(source, target, pair_planner=planner)
                    response = json.loads(target.getvalue())
                    assert all(response[k] is False for k in ("executed", "scheduled", "cloud"))
                    rendered = send(response)["text"]
                    assert rendered.startswith("**合成房间 · 仅预览**")
                    assert "未操作设备，未创建预约" in rendered and rendered.count("办公室设备助手") == 1
                    assert "本地 9B 基模" in rendered
                    assert calls == (["student", "review"] if plan["route"] == "write" else ["student"])
                    body = rendered.split("\n\n")[1]
                    if answer.agreement == "equal":
                        phrases = []
                        for s in plan["steps"]:
                            name = s["device"]
                            phrases.append(
                                {
                                    "on": f"打开{name}",
                                    "off": f"关闭{name}",
                                    "brightness": f"把{name}亮度调到 {s.get('value')}%",
                                }[s["operation"]]
                            )
                        phrases.extend(n + "保持不变" for n in plan["preserve"])
                        expected = "，".join(phrases) + "。"
                        if answer.dark_level_target:
                            dark = next(s["device"] for s in plan["steps"] if s["operation"] == "brightness")
                            expected += f"\n模拟房间里的{dark}初始为关闭状态，无法直接调光。这组操作不能按原计划执行。"
                            counts["requires_power"] += 1
                        assert body == expected
                        counts["previewed"] += 1
                    else:
                        assert "未取得" in body or "未生成" in body or "没有生成" in body or "已停止" in body
                        counts["withheld"] += 1
            finally:
                proc.stdin.close()
                try:
                    assert proc.wait(timeout=10) == 0
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
    print(json.dumps(dict(middleware_replays=len(batch), **counts, device_commands=0)))
