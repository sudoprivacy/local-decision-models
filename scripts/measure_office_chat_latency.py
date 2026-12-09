"""Time three read-only curtain queries in an office employee's local Edge.

Run with the site's Playwright installation and a dedicated employee browser
profile. Headed mode waits for normal interactive login in the same window.
Headless mode reports login_required and exits if the profile needs a login.
The receipt contains stages and elapsed times. Each run needs a new receipt.
"""
import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

QUESTION = "只查办公室窗帘的当前位置，现在是多少？"

# Use the same browser clock for keyboard input, the outgoing frame and rendered data.
WATCH = r"""({question, thread}) => {
  const input = document.querySelector("textarea");
  if (!input || input.disabled || input.value || window.officeTimingProbe
      || document.visibilityState !== "visible")
    throw Error("composer unavailable");
  const bubbles = () => Array.from(document.querySelectorAll("[data-message-id]"));
  const old = new Set(bubbles().map(e => e.dataset.messageId));
  const timings = {enter: null, sent: null, complete: null, sends: 0, conflict: false};
  function key(event) {
    if (event.target === input && event.key === "Enter" && input.value === question)
      timings.enter ??= performance.now();
  }
  const nativeSend = WebSocket.prototype.send;
  function send(data) {
    if (typeof data === "string" && new URL(this.url).pathname.endsWith("/chat/ws")) {
      let frame;
      try { frame = JSON.parse(data); } catch {}
      if (frame?.type === "user_turn" && frame.thread_id === thread && frame.text === question) {
        timings.sends++;
        timings.sent ??= performance.now();
      }
    }
    return nativeSend.call(this, data);
  }
  const observer = new MutationObserver(() => {
    if (timings.sent === null || timings.complete !== null) return;
    let seen = 0;
    for (const bubble of bubbles()) {
      if (old.has(bubble.dataset.messageId)) continue;
      const answer = bubble.querySelector('[class*="assistantText"]');
      if (bubble.dataset.role === "user") {
        const text = bubble.innerText.trim();
        if (text.startsWith(question)) seen++;
        else timings.conflict = true;
        if (seen > 1) timings.conflict = true;
        continue;
      }
      if (answer && seen === 1 && /\bposition_percent\b/.test(answer.innerText)
          && /\btarget_position_percent\b/.test(answer.innerText)) {
        timings.complete = performance.now();
        break;
      }
    }
  });
  WebSocket.prototype.send = send;
  document.addEventListener("keydown", key, true);
  observer.observe(document.body, {subtree: true, characterData: true, childList: true});
  window.officeTimingProbe = {timings, stop() {
    observer.disconnect();
    document.removeEventListener("keydown", key, true);
    if (WebSocket.prototype.send === send) WebSocket.prototype.send = nativeSend;
    delete window.officeTimingProbe;
  }};
}"""


def measure(page, thread):
    field = page.locator("textarea")
    page.evaluate(WATCH, {"question": QUESTION, "thread": thread})
    try:
        field.fill(QUESTION)
        field.press("Enter")
        page.wait_for_function(
            "window.officeTimingProbe.timings.complete !== null || window.officeTimingProbe.timings.conflict",
            timeout=45_000,
        )
        result = page.evaluate("window.officeTimingProbe.timings")
        if result["conflict"] or result["sends"] != 1 or result["enter"] is None:
            raise ValueError("Could not match one employee turn and reply")
        return {
            "enter_to_send_ms": round(result["sent"] - result["enter"]),
            "enter_to_full_answer_ms": round(result["complete"] - result["enter"]),
        }
    finally:
        page.evaluate("window.officeTimingProbe?.stop()")


def run(args, record):
    from playwright.sync_api import sync_playwright

    url = urlsplit(args.chat_url)
    match = re.fullmatch(r"/chat/[^/]+/(thr_[A-Za-z0-9]+)", url.path)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password
            or url.query or url.fragment or not match):
        raise ValueError("Expected the office loopback employee chat URL")
    with sync_playwright() as pw:
        browser = pw.chromium.launch_persistent_context(
            args.profile, executable_path=str(args.edge), headless=args.headless, chromium_sandbox=True
        )
        try:
            page = browser.new_page()
            identity = {}
            def check_user(response):
                if response.url == f"{url.scheme}://{url.netloc}/api/auth/me" and response.status == 200:
                    me = response.json()
                    role = me.get("role")
                    identity["matches"] = me.get("username") == args.employee and bool(role) and role != "admin"
            page.on("response", check_user)
            page.goto(args.chat_url, wait_until="domcontentloaded")
            page.wait_for_function("document.querySelector('input[type=password], textarea:not(:disabled)')")
            if page.locator('input[type="password"]').count():
                record("login_required")
                if args.headless:
                    return False
                page.wait_for_function("!document.querySelector('input[type=password]') && !location.pathname.startsWith('/login')",
                                       timeout=args.login_wait_seconds * 1000)
                page.goto(args.chat_url, wait_until="domcontentloaded")
            field = page.locator("textarea:not(:disabled)")
            field.wait_for(state="visible")
            if page.url != args.chat_url or identity.get("matches") is not True:
                raise ValueError("Unverified employee or conversation")
            record("employee_verified")
            for number in range(1, 4):
                field.wait_for(state="visible")
                result = measure(page, match[1])
                record("query", sample=number, **result)
                page.wait_for_timeout(1000)
            return True
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--employee", required=True)
    parser.add_argument("--edge", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path, help="Dedicated employee test browser profile")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--login-wait-seconds", type=int, default=300)
    args = parser.parse_args()
    with args.receipt.open("x", encoding="utf8") as out:
        def record(stage, **metrics):
            print(json.dumps({"stage": stage, "utc_epoch": time.time(), **metrics}), file=out, flush=True)
        try:
            ok = run(args, record)
        except Exception as exc:
            record("error", kind=type(exc).__name__)
            raise
        return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
