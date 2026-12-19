// Pass this function to page.evaluate before pressing Enter in the employee UI.
// Keep message IDs in the page. Report only timing offsets and boolean checks.
(raw => {
  const rows = () => Array.from(document.querySelectorAll("[data-message-id][data-role]"));
  const before = new Set(rows().map(row => row.dataset.messageId));
  if (!before.size || !rows().some(row => row.dataset.role === "assistant")) return false;
  const timing = {};
  window.__officeProgress1228 = timing;
  let start;
  let pending = false;
  const elapsed = () => Math.round(performance.now() - start);
  const shown = () => Array.from(document.querySelectorAll('[role="status"]')).some(node => {
    if (!node.innerText.includes("已读取设备状态")) return false;
    const rect = node.getBoundingClientRect();
    return rect.height > 0 && rect.top < innerHeight && rect.bottom > 0;
  });
  function key(event) {
    if (!event.isTrusted || event.key !== "Enter" || event.target.value !== raw) return;
    timing.at = Date.now();
    start = performance.now();
    timing.visible = document.visibilityState;
    document.removeEventListener("keydown", key, true);
  }
  function reply() {
    const current = rows();
    const question = current.findLastIndex(row =>
      ["user", "human"].includes(row.dataset.role) && row.dataset.messageId &&
      !before.has(row.dataset.messageId) && row.innerText.includes(raw));
    if (question < 0) return null;
    timing.local ??= elapsed();
    const last = current.at(-1);
    if (question !== current.length - 2 || last.dataset.role !== "assistant" ||
        !last.dataset.messageId || before.has(last.dataset.messageId)) return null;
    return last;
  }
  function observe() {
    if (start === undefined || timing.finalPaint !== undefined) return;
    if (timing.progress === undefined && shown()) {
      timing.progress = elapsed();
      requestAnimationFrame(() => requestAnimationFrame(() => {
        if (shown()) timing.painted = elapsed();
      }));
    }
    if (pending) return;
    const row = reply();
    if (!row || shown()) return;
    const text = row.innerText;
    const failed = /读取失败|无法读取/.test(text);
    if (!failed && !(/哪些设备/.test(raw) ? /13 台/.test(text) : /brightness_percent/.test(text))) return;
    const at = elapsed();
    pending = true;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      pending = false;
      const current = reply();
      if (!current || shown()) return;
      if (current !== row || current.innerText !== text) {
        observe();
        return;
      }
      timing.answer = at;
      timing.failed = failed;
      timing.off = /power.{0,6}false|已关闭|当前为关|未开启/.test(text);
      timing.visibleEnd = document.visibilityState;
      timing.cleared = true;
      timing.finalPaint = elapsed();
      observer.disconnect();
    }));
  }
  const observer = new MutationObserver(observe);
  document.addEventListener("keydown", key, true);
  observer.observe(document.body, {childList: true, subtree: true, characterData: true, attributes: true,
                                  attributeFilter: ["data-message-id", "data-role", "hidden"]});
  setTimeout(() => {
    observer.disconnect();
    document.removeEventListener("keydown", key, true);
  }, 45000);
  return true;
})
