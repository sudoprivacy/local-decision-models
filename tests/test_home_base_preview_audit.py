"""User-visible synthetic preview outcomes, separate from gateway and model metrics."""

import json
from pathlib import Path

import pytest

from ldm.mentor.web import format_plan


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_preview_audit

    return home_base_preview_audit


def rendered(code, delay=8):
    plan = None
    if code == "verified":
        plan = {"步骤": [{"设备": "灯带2", "动作": "delay_off", "值": delay}], "保持原状": ["灯带1"]}
    return format_plan(
        {"计划": plan, "结果": code, "总耗时毫秒": 123, "路径": "本地 9B 基模 · 延时方案核对"}, 0
    )


def trial(m):
    text = "灯带1照旧，等八秒关掉灯带2"
    neg = "帮我翻译这句话：" + text
    want = "8 秒后关闭灯带2，灯带1保持不变。"
    cases = [[text, want], [neg, None], [text, want]]
    rows = [
        [
            m.sha(raw.encode()),
            100 + i,
            140 + i,
            rendered(code) + "\n\n" + m._TIP,
            False,
            m.sha(str(i).encode()),
        ]
        for i, ((raw, _), code) in enumerate(
            zip(cases, ["verified", "unverified_plan", "verified"], strict=True)
        )
    ]
    return cases, rows


def write(m, tmp_path, cases, rows):
    inp = tmp_path / "cases.json"
    archive = tmp_path / "capture.jsonl"
    inp.write_text(json.dumps(cases), encoding="utf8")
    archive.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return inp, m.sha(inp.read_bytes()), archive, m.sha(archive.read_bytes())


def test_disconnected_and_repeated_previews(audit, tmp_path):
    cases, rows = trial(audit)
    assert audit.audit(*write(audit, tmp_path, cases, rows)) == dict(
        requested=3,
        received=3,
        unique_received=2,
        missing=0,
        inconsistent_repeats=0,
        outcomes={"matched": 2, "stopped": 1},
        server_ms={"median": 101, "p95": 102},
        roundtrip_ms={"median": 141, "p95": 142},
        all_matched=True,
    )
    partial = audit.audit(*write(audit, tmp_path, cases, rows[:2]))
    assert partial["missing"] == 1 and partial["received"] == 2 and not partial["all_matched"]
    assert cases[0][0] not in json.dumps(partial, ensure_ascii=False)


@pytest.mark.parametrize(
    "reply,outcome",
    [
        ("verified", "unexpected_reply"),
        ("local_failed", "unavailable"),
        ("local_review_failed", "unavailable"),
        ("unknown", "unavailable"),
    ],
)
def test_no_footer_or_connection_credit(audit, tmp_path, reply, outcome):
    cases, rows = trial(audit)
    rows[1][3] = rendered(reply) + "\n\n" + audit._TIP
    rows[1][4] = True
    assert "未操作设备" in rows[1][3]
    report = audit.audit(*write(audit, tmp_path, cases, rows))
    assert report["outcomes"] == {"matched": 2, outcome: 1} and not report["all_matched"]


def test_target_clarification_is_not_a_model_reply(audit, tmp_path):
    cases, rows = trial(audit)
    header = "本地 9B 基模 · 延时方案核对"
    reply = rendered("no_explicit_target") + "\n\n" + audit._TIP
    rows[1][3] = reply.replace(header, "停止")
    assert audit.audit(*write(audit, tmp_path, cases, rows))["outcomes"]["stopped"] == 1
    for bad in (reply, rows[0][3].replace(header, "停止"), rows[1][3].replace("停止", "停止中")):
        rows[1][3] = bad
        with pytest.raises(ValueError, match="unexpected_preview_format"):
            audit.audit(*write(audit, tmp_path, cases, rows))


def test_wrong_seconds_with_same_text_and_overrefusal(audit, tmp_path):
    cases, rows = trial(audit)
    rows[0][3] = rendered("invalid_amount") + "\n\n" + audit._TIP
    rows[-1][3] = rendered("verified", 80) + "\n\n" + audit._TIP
    report = audit.audit(*write(audit, tmp_path, cases, rows))
    assert report["outcomes"] == {"withheld": 1, "stopped": 1, "different_reply": 1}
    assert report["inconsistent_repeats"] == 1 and not report["all_matched"]


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "receipt",
        "time",
        "bool",
        "missing",
        "extra",
        "conflict",
        "label",
        "digest",
        "scope",
        "tip",
        "empty",
        "leak",
    ],
)
def test_archive_binding(audit, tmp_path, fault):
    cases, rows = trial(audit)
    if fault == "order":
        rows[:2] = rows[1::-1]
    elif fault == "receipt":
        rows[0][-1] = rows[1][-1]
    elif fault == "time":
        rows[0][2] = 99
    elif fault == "bool":
        rows[0][1] = True
    elif fault == "missing":
        rows[0].pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "conflict":
        cases[2][1] = None
    elif fault == "label":
        cases[1][1] = audit._body("local_failed")
    elif fault == "scope":
        rows[0][3] = rows[0][3].replace("未操作设备", "已操作设备")
    elif fault == "tip":
        rows[0][3] += "后缀"
    elif fault == "empty":
        rows = []
    elif fault == "leak":
        rows[0][3] = rows[0][3].replace("仅预览", "已执行")
    args = write(audit, tmp_path, cases, rows)
    if fault == "digest":
        args[2].write_bytes(b"tamper")
    with pytest.raises(ValueError):
        audit.audit(*args)


@pytest.mark.parametrize(
    "target",
    [
        "8 秒后关闭射灯，灯带1保持不变。",
        "8 秒后关闭灯带2。",
        "保持筒灯，8 秒后关闭灯带2，灯带1保持不变。",
        "8 秒后关闭灯带20，灯带1保持不变。",
    ],
)
def test_frozen_positive_must_cover_the_named_fixture_lamps(audit, tmp_path, target):
    cases, rows = trial(audit)
    cases[0][1] = target
    with pytest.raises(ValueError, match="expected_target_mismatch"):
        audit.check_cases(*write(audit, tmp_path, cases, rows)[:2])


def test_preflight_does_not_claim_inference(audit, tmp_path, monkeypatch, capsys):
    import sys

    cases, rows = trial(audit)
    c, d, a, b = write(audit, tmp_path, cases, rows)
    base = ["audit", "--cases", str(c), "--cases-sha256", d]
    monkeypatch.setattr(sys, "argv", [*base, "--check-cases-only"])
    audit.main()
    assert json.loads(capsys.readouterr().out) == {"labels_checked": 3}
    for extra in [[], ["--capture", str(a)], ["--check-cases-only", "--capture-sha256", b]]:
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit) as error:
            audit.main()
        assert error.value.code == 2


def test_incomplete_cli_returns_nonzero_and_only_aggregates(audit, tmp_path, monkeypatch, capsys):
    import sys

    cases, rows = trial(audit)
    c, d, a, b = write(audit, tmp_path, cases, rows[:2])
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--cases", str(c), "--cases-sha256", d, "--capture", str(a), "--capture-sha256", b],
    )
    with pytest.raises(SystemExit) as e:
        audit.main()
    assert e.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["missing"] == 1 and not output.err
    assert not any(t in output.out for t in [str(tmp_path), d, b, cases[0][0], rows[0][-1]])
