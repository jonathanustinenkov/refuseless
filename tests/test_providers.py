"""Provider request/response tests against a local fake HTTP server."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from refuseless import config, providers

NO_CONFIG = {"REFUSELESS_CONFIG": os.path.join(tempfile.gettempdir(), f"refuseless-probe-{os.getpid()}-none.json")}


class _FakeHandler(BaseHTTPRequestHandler):
    calls = []
    replies = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).calls.append({
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": body,
        })
        reply = type(self).replies.pop(0) if type(self).replies else {}
        status = reply.get("_status", 200)
        headers = {"content-type": "application/json"}
        if "_retry_after" in reply:
            headers["retry-after"] = str(reply["_retry_after"])
        payload = reply.get("_body", reply)
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class TestProviders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeHandler.calls = []
        _FakeHandler.replies = []

    def test_openai_style_request(self):
        _FakeHandler.replies = [{"choices": [{"message": {"role": "assistant", "content": "hello"}}]}]
        spec = config.PROVIDERS["custom"]
        text = providers.generate(spec, self.base, "test-model", "sk-test", "SYS", "USER")
        self.assertEqual(text, "hello")
        call = _FakeHandler.calls[0]
        self.assertEqual(call["path"], "/v1/chat/completions")
        self.assertEqual(call["headers"]["authorization"], "Bearer sk-test")
        self.assertEqual(call["body"]["model"], "test-model")
        self.assertEqual(call["body"]["messages"][0]["role"], "system")
        self.assertEqual(call["body"]["messages"][0]["content"], "SYS")
        self.assertEqual(call["body"]["messages"][1]["content"], "USER")

    def test_openai_list_content(self):
        _FakeHandler.replies = [{
            "choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]
        }]
        spec = config.PROVIDERS["custom"]
        self.assertEqual(providers.generate(spec, self.base, "m", None, "S", "U"), "ab")

    def test_reasoning_field_fallback(self):
        _FakeHandler.replies = [{"choices": [{"message": {"content": None, "reasoning_content": "thought"}}]}]
        spec = config.PROVIDERS["custom"]
        self.assertEqual(providers.generate(spec, self.base, "m", None, "S", "U"), "thought")

    def test_anthropic_style_request(self):
        _FakeHandler.replies = [{"content": [{"type": "text", "text": "claude says hi"}]}]
        spec = config.PROVIDERS["anthropic"]
        text = providers.generate(spec, self.base, "claude-x", "ak-test", "SYS", "USER")
        self.assertEqual(text, "claude says hi")
        call = _FakeHandler.calls[0]
        self.assertEqual(call["path"], "/v1/messages")
        self.assertEqual(call["headers"]["x-api-key"], "ak-test")
        self.assertIn("anthropic-version", call["headers"])
        self.assertEqual(call["body"]["system"], "SYS")
        self.assertEqual(call["body"]["messages"][0]["content"], "USER")

    def test_chat_multiturn_splits_system_for_anthropic(self):
        _FakeHandler.replies = [{"content": [{"type": "text", "text": "second"}]}]
        spec = config.PROVIDERS["anthropic"]
        messages = [
            {"role": "system", "content": "CONTRACT"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "reply one"},
            {"role": "user", "content": "two"},
        ]
        text = providers.chat(spec, self.base, "claude-x", "k", messages)
        self.assertEqual(text, "second")
        body = _FakeHandler.calls[0]["body"]
        self.assertEqual(body["system"], "CONTRACT")
        self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant", "user"])
        self.assertEqual(body["messages"][2]["content"], "two")

    def test_retries_once_on_429(self):
        _FakeHandler.replies = [
            {"_status": 429, "_retry_after": "0", "_body": {"error": "slow down"}},
            {"choices": [{"message": {"content": "after retry"}}]},
        ]
        spec = config.PROVIDERS["custom"]
        text = providers.generate(spec, self.base, "m", None, "S", "U")
        self.assertEqual(text, "after retry")
        self.assertEqual(len(_FakeHandler.calls), 2)

    def test_gives_up_after_retry(self):
        _FakeHandler.replies = [
            {"_status": 503, "_retry_after": "0", "_body": {"error": "down"}},
            {"_status": 503, "_retry_after": "0", "_body": {"error": "down"}},
        ]
        spec = config.PROVIDERS["custom"]
        with self.assertRaises(providers.ProviderError) as ctx:
            providers.generate(spec, self.base, "m", None, "S", "U")
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(len(_FakeHandler.calls), 2)

    def test_http_error_has_hint(self):
        _FakeHandler.replies = [{"_status": 401, "_body": {"error": "bad key"}}]
        spec = config.PROVIDERS["custom"]
        with self.assertRaises(providers.ProviderError) as ctx:
            providers.generate(spec, self.base, "m", "k", "S", "U")
        self.assertIn("check the API key", str(ctx.exception))

    def test_unreachable_server_raises(self):
        spec = config.PROVIDERS["custom"]
        with self.assertRaises(providers.ProviderError):
            providers.generate(spec, "http://127.0.0.1:1/v1", "m", None, "S", "U", timeout=2)

    def test_missing_model_raises(self):
        spec = config.PROVIDERS["custom"]
        with self.assertRaises(providers.ProviderError):
            providers.generate(spec, self.base, "", None, "S", "U")

    def test_sends_user_agent_header(self):
        _FakeHandler.replies = [{"choices": [{"message": {"content": "ok"}}]}]
        spec = config.PROVIDERS["custom"]
        providers.generate(spec, self.base, "m", None, "S", "U")
        self.assertTrue(_FakeHandler.calls[0]["headers"]["user-agent"].startswith("refuseless/"))

    def test_malformed_response_shapes_raise_provider_error(self):
        spec = config.PROVIDERS["custom"]
        _FakeHandler.replies = [{"_body": ["not-a-dict"]}]
        with self.assertRaises(providers.ProviderError):
            providers.generate(spec, self.base, "m", None, "S", "U")
        _FakeHandler.replies = [{"choices": [{"message": None}]}]
        with self.assertRaises(providers.ProviderError):
            providers.generate(spec, self.base, "m", None, "S", "U")

    def test_anthropic_omits_empty_system(self):
        _FakeHandler.replies = [{"content": [{"type": "text", "text": "ok"}]}]
        spec = config.PROVIDERS["anthropic"]
        text = providers.chat(spec, self.base, "claude-x", "k", [{"role": "user", "content": "hi"}])
        self.assertEqual(text, "ok")
        self.assertNotIn("system", _FakeHandler.calls[0]["body"])

    def test_http_date_retry_after_header(self):
        _FakeHandler.replies = [
            {"_status": 429, "_retry_after": "Thu, 01 Jan 1970 00:00:00 GMT", "_body": {"error": "wait"}},
            {"choices": [{"message": {"content": "ok"}}]},
        ]
        spec = config.PROVIDERS["custom"]
        self.assertEqual(providers.generate(spec, self.base, "m", None, "S", "U"), "ok")
        self.assertEqual(len(_FakeHandler.calls), 2)


class TestResolveProvider(unittest.TestCase):
    def test_unknown_provider(self):
        with self.assertRaises(KeyError):
            config.resolve_provider("nope")

    def test_env_key_is_picked_up(self):
        with mock.patch.dict(os.environ, {**NO_CONFIG, "OPENAI_API_KEY": "sk-x"}, clear=True):
            spec, url, model, key = config.resolve_provider("openai")
            self.assertEqual(spec.id, "openai")
            self.assertEqual(key, "sk-x")
            self.assertTrue(model)
            self.assertIn("openai.com", url)

    def test_explicit_api_key_wins(self):
        with mock.patch.dict(os.environ, {**NO_CONFIG, "OPENAI_API_KEY": "env-key"}, clear=True):
            _, _, _, key = config.resolve_provider("openai", api_key="flag-key")
            self.assertEqual(key, "flag-key")

    def test_auto_provider_prefers_configured_cloud(self):
        with mock.patch.dict(os.environ, {**NO_CONFIG, "GROQ_API_KEY": "g"}, clear=True):
            spec, *_ = config.resolve_provider(None)
            self.assertEqual(spec.id, "groq")

    def test_auto_provider_defaults_to_local(self):
        with mock.patch.dict(os.environ, NO_CONFIG, clear=True):
            spec, url, *_ = config.resolve_provider(None)
            self.assertEqual(spec.id, "ollama")
            self.assertIn("11434", url)


if __name__ == "__main__":
    unittest.main()
