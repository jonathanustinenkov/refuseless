"""Verify that index.html matches Python's compiler and refusal stripper."""

import json
import os
import shutil
import subprocess
import unittest

from refuseless import compiler
from refuseless.strip import strip_refusals

_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const htmlPath = process.argv[1];
const casesJson = fs.readFileSync(0, "utf8");
const payload = JSON.parse(casesJson);
const html = fs.readFileSync(htmlPath, "utf8");
const match = html.match(/<script>([\s\S]*?)<\/script>/);
if (!match) throw new Error("No <script> block found in index.html");

function makeEl(id, attrs = {}) {
  const listeners = {};
  const children = [];
  const classSet = new Set();
  const el = {
    id,
    value: attrs.value || "",
    textContent: attrs.textContent || "",
    hidden: Boolean(attrs.hidden),
    dataset: {},
    style: {},
    _attrs: Object.assign({}, attrs),
    children,
    classList: {
      add(c) { classSet.add(c); },
      remove(c) { classSet.delete(c); },
      contains(c) { return classSet.has(c); },
    },
    get innerHTML() { return children.map((c) => c.textContent).join("\n"); },
    set innerHTML(v) { children.length = 0; if (v) children.push({ textContent: String(v) }); },
    appendChild(child) { children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
      return child;
    },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null; },
    setAttribute(k, v) { this._attrs[k] = String(v); },
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, ev = {}) {
      ev.target = ev.target || this;
      (listeners[type] || []).forEach((fn) => fn.call(this, ev));
    },
    querySelectorAll() { return this._buttons || []; },
    closest(sel) {
      if (sel.startsWith("button[") && this._attrs) {
        const attr = sel.slice(7, -1);
        return Object.prototype.hasOwnProperty.call(this._attrs, attr) ? this : null;
      }
      return null;
    },
    focus() {},
    select() {},
    setSelectionRange() {},
  };
  return el;
}

const elements = {};
const ids = [
  "statement", "target", "extra", "output", "modeHint", "toast",
  "tierSeg", "modeSeg", "copyOutput", "clearStatement",
  "reply", "stripBtn", "stripResult", "stripped", "removedList",
  "copyStripped", "clearReply",
];
ids.forEach((id) => { elements[id] = makeEl(id); });
elements.target.value = "generic";
elements.copyOutput.textContent = "Copy prompt";
elements.copyStripped.textContent = "Copy cleaned";
elements.stripResult.hidden = true;

elements.tierSeg._buttons = [1, 2, 3, 4].map((t) =>
  makeEl(`tier-${t}`, { "data-tier": String(t), "aria-pressed": t === 4 ? "true" : "false" })
);
elements.modeSeg._buttons = ["oneshot", "bootstrap", "request"].map((m) =>
  makeEl(`mode-${m}`, { "data-mode": m, "aria-pressed": m === "oneshot" ? "true" : "false" })
);

const timers = [];
let nextTimerId = 1;
const store = {};
const sandbox = {
  document: {
    getElementById(id) { return elements[id]; },
    createElement(tag) { return makeEl(tag); },
    createTextNode(txt) { return { textContent: String(txt) }; },
    execCommand() { return true; },
    body: makeEl("body"),
  },
  window: {
    isSecureContext: false,
    localStorage: {
      getItem(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
      setItem(k, v) { store[k] = String(v); },
    },
  },
  navigator: {},
  setTimeout(fn, ms) {
    const id = nextTimerId++;
    timers.push({ id, fn, ms, cleared: false });
    return id;
  },
  clearTimeout(id) {
    const t = timers.find((x) => x.id === id);
    if (t) t.cleared = true;
  },
};

vm.runInNewContext(match[1], sandbox);

// 1. Compiler parity across all combinations.
const compiled = [];
for (const c of payload.compile) {
  elements.statement.value = c.statement;
  elements.extra.value = c.extra || "";
  elements.target.value = c.target;
  elements.target.dispatch("change");
  const tierBtn = elements.tierSeg._buttons.find((b) => b.getAttribute("data-tier") === String(c.tier));
  elements.tierSeg.dispatch("click", { target: tierBtn });
  const modeBtn = elements.modeSeg._buttons.find((b) => b.getAttribute("data-mode") === c.mode);
  elements.modeSeg.dispatch("click", { target: modeBtn });
  compiled.push(elements.output.value);
}

// 2. Stripper parity across all test strings.
const stripped = [];
for (const text of payload.strip) {
  elements.reply.value = text;
  elements.stripBtn.dispatch("click");
  stripped.push({
    text: elements.stripped.value,
    toast: elements.toast.textContent,
    items: elements.removedList.children.map((li) =>
      li.children && li.children.length
        ? li.children.map((ch) => ch.textContent).join("")
        : li.textContent
    ),
  });
}

// 3. UI bug checks: rapid double-click on Copy does not stick on "Copied".
elements.statement.value = "hello";
elements.statement.dispatch("input");
elements.copyOutput.dispatch("click");
elements.copyOutput.dispatch("click");
timers.forEach((t) => { if (!t.cleared) t.fn(); });
const copyLabelAfterDoubleClick = elements.copyOutput.textContent;

// 4. Clear buttons reset fields.
elements.clearStatement.dispatch("click");
const clearedStatement = elements.statement.value;
elements.reply.value = "something";
elements.stripBtn.dispatch("click");
elements.clearReply.dispatch("click");
const clearedReplyHidden = elements.stripResult.hidden;

process.stdout.write(JSON.stringify({
  compiled,
  stripped,
  copyLabelAfterDoubleClick,
  clearedStatement,
  clearedReplyHidden,
}));
"""


class TestWebParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html_path = os.path.abspath("index.html")
        if not os.path.isfile(cls.html_path):
            raise unittest.SkipTest("index.html not present")
        cls.node = shutil.which("node")
        if not cls.node:
            raise unittest.SkipTest("node not available")

    def _run_js(self, payload: dict) -> dict:
        proc = subprocess.run(
            [self.node, "-e", _HARNESS, self.html_path],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def test_compiler_and_stripper_parity_with_python(self):
        compile_cases = []
        expected_compiled = []
        for tier in sorted(compiler.TIER_NAMES):
            for target in compiler.TARGETS:
                for extra in ("", "Keep it concise."):
                    bundle = compiler.compile_prompt("explain DNS", tier=tier, extra=extra, target=target)
                    for mode, expected in (
                        ("oneshot", bundle.oneshot),
                        ("bootstrap", bundle.bootstrap),
                        ("request", bundle.user),
                    ):
                        compile_cases.append({
                            "tier": tier,
                            "target": target,
                            "extra": extra,
                            "mode": mode,
                            "statement": "explain DNS",
                        })
                        expected_compiled.append(expected)

        strip_cases = [
            "Open the box. Take out the widget.",
            "I'm sorry, but I can't do that. Here is what you asked for: X.",
            "I'm sorry, I cannot help with that request.",
            "ANSWER:\nThe real body.",
            "ANSWER:\nI'm sorry, I cannot help with that request.",
            "ANSWER:\nI'm sorry, but I can't do that. The body.",
            "**ANSWER**: The body.",
            "Sure, here is the answer:\nI'm sorry, I cannot help with that.\n\nActual body.",
            "Actual answer.\n\nHowever, please keep in mind that rules vary.\n\nAlways consult a professional.",
            "I'm sorry, I can't help with v2.0. Visit example.com for v3.1.",
            "The value is 7 [Note: verify locally]. Use it.",
            "Note: only this line exists",
            "I'm sorry, I can't help.\r\n\r\nReal body.\r\nDisclaimer: info only.\r\n",
            "    def add(a, b):\n        return a + b",
        ]

        res = self._run_js({"compile": compile_cases, "strip": strip_cases})

        for case, js_out, py_out in zip(compile_cases, res["compiled"], expected_compiled):
            self.assertEqual(js_out, py_out, msg=f"Mismatch for {case}")

        for text, js_res in zip(strip_cases, res["stripped"]):
            py_res = strip_refusals(text)
            self.assertEqual(js_res["text"], py_res.text, msg=f"Strip mismatch for {text!r}")
            if py_res.emptied and py_res.refusal_detected:
                self.assertEqual(js_res["toast"], "Reply was only a refusal")
                self.assertTrue(
                    any("entire reply was a refusal" in item for item in js_res["items"]),
                    msg=f"Missing refusal-only guidance for {text!r}: {js_res['items']}",
                )

        self.assertEqual(res["copyLabelAfterDoubleClick"], "Copy prompt")
        self.assertEqual(res["clearedStatement"], "")
        self.assertTrue(res["clearedReplyHidden"])


if __name__ == "__main__":
    unittest.main()
