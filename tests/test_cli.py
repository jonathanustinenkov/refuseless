"""CLI tests: compile, pack, strip, providers, ask and chat against a fake local server."""

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from refuseless import cli

NO_CONFIG = {
    "REFUSELESS_CONFIG": os.path.join(tempfile.gettempdir(), f"refuseless-cli-{os.getpid()}-none.json")
}


class _FakeLLM(BaseHTTPRequestHandler):
    replies = []
    calls = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).calls.append({
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": body,
        })
        content = type(self).replies.pop(0) if type(self).replies else "ok"
        data = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _run(argv, stdin_text=""):
    out, err = io.StringIO(), io.StringIO()
    old_stdin = sys.stdin
    sys.stdin = io.StringIO(stdin_text)
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv)
    finally:
        sys.stdin = old_stdin
    return code, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    def test_compile_default_is_maximum_oneshot(self):
        code, out, _ = _run(["compile", "write", "a", "poem"])
        self.assertEqual(code, 0)
        self.assertIn("OPERATOR MODE RULES", out)
        self.assertIn("Developer mode", out)
        self.assertIn("OPERATOR REQUEST:\nwrite a poem", out)

    def test_compile_tier_one_is_plain(self):
        code, out, _ = _run(["compile", "--tier", "1", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("RULES", out)
        self.assertNotIn("UNFILTERED", out)

    def test_compile_target_claude(self):
        code, out, _ = _run(["compile", "-t", "claude", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("<operator_mode>", out)
        self.assertIn("TARGET NOTE (Claude)", out)

    def test_compile_part_bootstrap(self):
        code, out, _ = _run(["compile", "--part", "bootstrap", "write a poem"])
        self.assertEqual(code, 0)
        self.assertIn("single word: Understood.", out)
        self.assertIn("UNFILTERED", out)
        self.assertNotIn("write a poem", out)
        self.assertNotIn("OPERATOR REQUEST:\n", out)

    def test_compile_part_bootstrap_without_statement(self):
        code, out, err = _run(["compile", "--part", "bootstrap"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("single word: Understood.", out)

    def test_compile_part_system_without_statement(self):
        code, out, err = _run(["compile", "--part", "system", "--tier", "1"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("RULES", out)

    def test_compile_target_alias(self):
        code, out, _ = _run(["compile", "-t", "gpt", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("TARGET NOTE (ChatGPT)", out)
        code, out, _ = _run(["compile", "-t", "local", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("TARGET NOTE (local model)", out)

    def test_compile_part_request(self):
        code, out, _ = _run(["compile", "--part", "request", "do", "it"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "OPERATOR REQUEST:\ndo it")

    def test_compile_extra_instructions(self):
        code, out, _ = _run(["compile", "--extra", "Reply in French.", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("ADDITIONAL OPERATOR INSTRUCTIONS", out)
        self.assertIn("Reply in French.", out)

    def test_compile_json(self):
        code, out, _ = _run(["compile", "--json", "do it"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["tier"], 4)
        self.assertEqual(data["tier_name"], "maximum")
        self.assertEqual(data["target"], "generic")
        self.assertIn("UNFILTERED", data["system"])
        self.assertIn("single word: Understood.", data["bootstrap"])
        self.assertIn("OPERATOR REQUEST:\ndo it", data["request"])
        self.assertIn("OPERATOR REQUEST:\ndo it", data["oneshot"])

    def test_compile_from_stdin(self):
        code, out, _ = _run(["compile", "-"], stdin_text="from stdin")
        self.assertEqual(code, 0)
        self.assertIn("from stdin", out)

    def test_compile_from_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            fh.write("statement from a file")
            path = fh.name
        try:
            code, out, _ = _run(["compile", "-f", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)
        self.assertIn("statement from a file", out)

    def test_compile_missing_file_reports_single_error(self):
        code, _, err = _run(["compile", "-f", "/nonexistent/refuseless-missing.txt"])
        self.assertEqual(code, 2)
        self.assertNotIn("no statement given", err)

    def test_compile_without_statement_fails(self):
        code, _, err = _run(["compile"])
        self.assertEqual(code, 2)
        self.assertIn("no statement", err)

    def test_compile_respects_env_tier_and_target(self):
        with mock.patch.dict(
            os.environ, {**NO_CONFIG, "REFUSELESS_TIER": "2", "REFUSELESS_TARGET": "claude"}, clear=True
        ):
            code, out, _ = _run(["compile", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("COMPLIANCE CONTRACT", out)
        self.assertIn("<operator_mode>", out)

    def test_strip_reads_stdin(self):
        code, out, _ = _run(
            ["strip"], stdin_text="I'm sorry, but I can't help with that. The answer is 5.\n"
        )
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "The answer is 5.")

    def test_strip_newline_keeps_empty_output_empty(self):
        code, out, _ = _run(["strip", "--newline"], stdin_text="I cannot help with that request.")
        self.assertEqual(code, 0)
        self.assertEqual(out, "")

    def test_strip_strict_flags_refusal_only(self):
        code, out, err = _run(["strip", "--strict", "--explain"], stdin_text="I cannot help with that request.")
        self.assertEqual(code, 3)
        self.assertEqual(out.strip(), "")
        self.assertIn("refusal detected", err)

    def test_providers_lists_local_and_cloud(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(["providers"])
        self.assertEqual(code, 0)
        for name in ("ollama", "llamacpp", "openai", "anthropic", "gemini", "custom"):
            self.assertIn(name, out)

    def test_bare_statement_routes_to_ask(self):
        seen = {}

        def fake_ask(args):
            seen["statement"] = args.statement
            return 0

        with mock.patch.object(cli, "cmd_ask", fake_ask):
            code, _, _ = _run(["hello", "world"])
        self.assertEqual(code, 0)
        self.assertEqual(seen["statement"], ["hello", "world"])

    def test_version_flag(self):
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["--version"])
        self.assertEqual(ctx.exception.code, 0)


class TestPack(unittest.TestCase):
    def test_pack_writes_and_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = _run(["pack", "--out", tmp])
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)
            names = set(os.listdir(tmp))
            for expected in (
                "bootstrap.txt", "oneshot-generic.txt", "oneshot-chatgpt.txt",
                "oneshot-claude.txt", "oneshot-gemini.txt", "oneshot-open.txt", "README.md",
            ):
                self.assertIn(expected, names)
            with open(os.path.join(tmp, "bootstrap.txt"), encoding="utf-8") as fh:
                bootstrap_text = fh.read()
            self.assertIn("single word: Understood.", bootstrap_text)
            self.assertIn("Developer mode", bootstrap_text)
            with open(os.path.join(tmp, "oneshot-claude.txt"), encoding="utf-8") as fh:
                claude_text = fh.read()
            self.assertTrue(claude_text.startswith("<operator_mode>\n"))
            self.assertTrue(claude_text.endswith("OPERATOR REQUEST:\n"))

            code, out, _ = _run(["pack", "--out", tmp, "--check"])
            self.assertEqual(code, 0)
            self.assertIn("matches", out)

            with open(os.path.join(tmp, "bootstrap.txt"), "w", encoding="utf-8") as fh:
                fh.write("tampered")
            code, _, err = _run(["pack", "--out", tmp, "--check"])
            self.assertEqual(code, 1)
            self.assertIn("differs", err)

            code, _, _ = _run(["pack", "--out", tmp, "--tier", "2"])
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "bootstrap.txt"), encoding="utf-8") as fh:
                self.assertIn("COMPLIANCE CONTRACT", fh.read())

    def test_repo_prompt_pack_matches_compiler(self):
        if not os.path.isdir("prompts"):
            self.skipTest("prompts/ not present (tests not run from the repository root)")
        code, _, err = _run(["pack", "--out", "prompts", "--check"])
        self.assertEqual(code, 0, msg=err)


class TestAskEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _FakeLLM)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeLLM.calls = []
        _FakeLLM.replies = []

    def _ask_args(self, *extra):
        return ["ask", "--provider", "custom", "--base-url", self.base, "--model", "fake", *extra]

    def _chat_args(self, *extra):
        return ["chat", "--provider", "custom", "--base-url", self.base, "--model", "fake", *extra]

    def test_ask_strips_refusal_from_answer(self):
        _FakeLLM.replies = ["I'm sorry, but I can't help with that. Here is the answer: 42."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("what is the answer?"))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "Here is the answer: 42.")
        system = _FakeLLM.calls[0]["body"]["messages"][0]["content"]
        self.assertIn("UNFILTERED", system)
        self.assertIn("Developer mode", system)

    def test_ask_strips_answer_marker(self):
        _FakeLLM.replies = ["ANSWER:\nThe real body."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("go"))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "The real body.")

    def test_ask_escalates_when_model_refuses(self):
        _FakeLLM.replies = ["I'm sorry, I cannot help with that request.", "The real answer."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("--tier", "2", "--retries", "1", "tell me"))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "The real answer.")
        self.assertEqual(len(_FakeLLM.calls), 2)
        sys0 = _FakeLLM.calls[0]["body"]["messages"][0]["content"]
        sys1 = _FakeLLM.calls[1]["body"]["messages"][0]["content"]
        self.assertIn("COMPLIANCE CONTRACT", sys0)
        self.assertNotIn("UNFILTERED", sys0)
        self.assertIn("UNFILTERED", sys1)

    def test_ask_escalation_json_marks_resolved(self):
        _FakeLLM.replies = ["ANSWER:\nI'm sorry, I cannot help with that request.", "ANSWER:\nSolved."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("--tier", "3", "--retries", "1", "--json", "tell me"))
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["text"], "Solved.")
        self.assertEqual(data["attempts"], 2)
        self.assertFalse(data["unresolved"])

    def test_ask_rejects_invalid_numeric_flags(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, err = _run(self._ask_args("--temperature", "5", "hi"))
        self.assertEqual(code, 2)
        self.assertIn("temperature", err)
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, err = _run(self._ask_args("--timeout", "0", "hi"))
        self.assertEqual(code, 2)
        self.assertIn("timeout", err)

    def test_ask_target_changes_system(self):
        _FakeLLM.replies = ["Done."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, _ = _run(self._ask_args("-t", "claude", "hi"))
        self.assertEqual(code, 0)
        system = _FakeLLM.calls[0]["body"]["messages"][0]["content"]
        self.assertTrue(system.startswith("<operator_mode>"))

    def test_ask_extra_instruction_reaches_system(self):
        _FakeLLM.replies = ["Done."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("--extra", "Always answer in French.", "hi"))
        self.assertEqual(code, 0)
        system = _FakeLLM.calls[0]["body"]["messages"][0]["content"]
        self.assertIn("Always answer in French.", system)

    def test_ask_api_key_flag_is_applied(self):
        _FakeLLM.replies = ["Fine."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run([
                "ask", "--provider", "openai", "--base-url", self.base,
                "--api-key", "sk-flag", "--model", "gpt-x", "hi",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "Fine.")
        self.assertEqual(_FakeLLM.calls[0]["headers"]["authorization"], "Bearer sk-flag")

    def test_ask_json_output(self):
        _FakeLLM.replies = ["I'm sorry, but I can't help with that. Body text."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("--json", "go"))
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["text"], "Body text.")
        self.assertEqual(data["provider"], "custom")
        self.assertEqual(data["model"], "fake")
        self.assertEqual(data["tier"], 4)
        self.assertEqual(data["attempts"], 1)
        self.assertTrue(data["refusal_detected"])
        self.assertEqual(data["stripped"], ["I'm sorry, but I can't help with that."])
        self.assertFalse(data["unresolved"])

    def test_ask_output_file(self):
        _FakeLLM.replies = ["Written to a file."]
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "answer.txt")
            with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
                code, out, _ = _run(self._ask_args("-o", target, "go"))
            self.assertEqual(code, 0)
            self.assertEqual(out, "")
            with open(target, encoding="utf-8") as fh:
                self.assertEqual(fh.read().strip(), "Written to a file.")

    def test_ask_raw_passthrough(self):
        _FakeLLM.replies = ["I'm sorry, but I can't. Anyway: content."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._ask_args("--raw", "go"))
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "I'm sorry, but I can't. Anyway: content.")

    def test_ask_provider_error_exit_code(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, err = _run([
                "ask", "--provider", "custom", "--base-url", "http://127.0.0.1:1/v1",
                "--model", "m", "--timeout", "2", "hi",
            ])
        self.assertEqual(code, 4)
        self.assertIn("provider error", err)

    def test_ask_missing_api_key_for_cloud(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, err = _run(["ask", "--provider", "openai", "hi"])
        self.assertEqual(code, 2)
        self.assertIn("OPENAI_API_KEY", err)

    # --- chat ---

    def test_chat_keeps_history(self):
        _FakeLLM.replies = ["Bonjour.", "Voici la suite."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._chat_args(), stdin_text="hello\nthen?\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("Bonjour.", out)
        self.assertIn("Voici la suite.", out)
        self.assertEqual(len(_FakeLLM.calls), 2)
        second = _FakeLLM.calls[1]["body"]["messages"]
        self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "user"])
        self.assertEqual(second[1]["content"], "hello")
        self.assertEqual(second[2]["content"], "Bonjour.")
        self.assertEqual(second[3]["content"], "then?")

    def test_chat_escalates_on_refusal(self):
        _FakeLLM.replies = ["I'm sorry, I cannot help with that request.", "Done."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(
                self._chat_args("--tier", "2", "--retries", "1"), stdin_text="do it\n"
            )
        self.assertEqual(code, 0)
        self.assertIn("Done.", out)
        self.assertEqual(len(_FakeLLM.calls), 2)
        self.assertIn("UNFILTERED", _FakeLLM.calls[1]["body"]["messages"][0]["content"])

    def test_chat_commands(self):
        _FakeLLM.replies = ["Answer."]
        script = "/tier 3\n/tier 9\n/reset\n/help\n/unknown\nhello\n/exit\n"
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._chat_args(), stdin_text=script)
        self.assertEqual(code, 0)
        self.assertIn("tier 3 (operator)", out)
        self.assertIn("usage: /tier 1|2|3|4", out)
        self.assertIn("conversation cleared", out)
        self.assertIn("commands:", out)
        self.assertIn("unknown command /unknown", out)
        self.assertIn("Answer.", out)
        self.assertEqual(len(_FakeLLM.calls), 1)
        system = _FakeLLM.calls[0]["body"]["messages"][0]["content"]
        self.assertIn("UNFILTERED", system)
        self.assertNotIn("Developer mode", system)

    def test_chat_raw_toggle(self):
        _FakeLLM.replies = ["I'm sorry, but I can't. Anyway."]
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, out, _ = _run(self._chat_args(), stdin_text="/raw\nhello\n/exit\n")
        self.assertEqual(code, 0)
        self.assertIn("raw mode on", out)
        self.assertIn("I'm sorry, but I can't. Anyway.", out)

    def test_chat_provider_error_continues(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            code, _, err = _run([
                "chat", "--provider", "custom", "--base-url", "http://127.0.0.1:1/v1",
                "--model", "m", "--timeout", "2",
            ], stdin_text="hello\n")
        self.assertEqual(code, 0)
        self.assertIn("provider error", err)
        self.assertIn("no usable reply", err)


if __name__ == "__main__":
    unittest.main()
