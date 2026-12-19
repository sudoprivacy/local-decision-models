"""Synthetic DOM checks for the optional local Edge timing probe."""

import os
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
if not any((Path(os.environ.get(root, "")) / "Microsoft/Edge/Application/msedge.exe").is_file()
           for root in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")):
    pytest.skip("requires the office Edge runtime", allow_module_level=True)
PROBE = (Path(__file__).parents[1] / "scripts/observe_office_query.js").read_text("utf-8")


@pytest.mark.parametrize(("raw", "answer"), [
    ("帮我看下筒灯开了没", "brightness_percent 100"),
    ("办公室都有哪些设备？", "读到 13 台设备"),
])
def test_old_reply_and_live_progress_cannot_finish_a_repeated_query(raw, answer):
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.set_content(f"""
                <div data-role="user" data-message-id="q1">{raw}</div>
                <div data-role="assistant" data-message-id="a1">{answer}</div>
                <textarea></textarea><div id="extra"></div>
            """)
            box = page.locator("textarea")
            box.fill(raw)
            assert page.evaluate(PROBE, raw)
            box.press("Enter")
            page.evaluate('''() => {
                document.querySelector('[data-message-id="a1"]').append(" updated");
                document.querySelector("#extra").innerHTML =
                    '<div role="status">已读取设备状态</div>';
            }''')
            page.wait_for_function("window.__officeProgress1228.painted !== undefined", timeout=3000)
            assert "finalPaint" not in page.evaluate("window.__officeProgress1228")
            page.evaluate("""([raw, text]) => {
                document.querySelector("#extra").insertAdjacentHTML("beforeend",
                  '<div data-role="user" data-message-id="q2">' + raw + '</div>' +
                  '<div data-role="assistant" data-message-id="a2">' + text + '</div>');
            }""", [raw, answer])
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1))))")
            assert "finalPaint" not in page.evaluate("window.__officeProgress1228")
            page.evaluate("document.querySelector('[role=status]').remove()")
            page.wait_for_function("window.__officeProgress1228.finalPaint !== undefined", timeout=3000)
            timing = page.evaluate("window.__officeProgress1228")
            assert timing["cleared"] and not timing["failed"]
            assert timing["painted"] <= timing["answer"] <= timing["finalPaint"]
            assert all(isinstance(v, (bool, int)) or v == "visible" for v in timing.values())
        finally:
            browser.close()
