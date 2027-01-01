"""Config file and precedence tests."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from refuseless import cli, config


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


class _ConfigCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "sub", "config.json")
        self.env = mock.patch.dict(os.environ, {"REFUSELESS_CONFIG": self.path}, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class TestConfigFile(_ConfigCase):
    def test_roundtrip(self):
        config.set_config_value("provider", "openai")
        config.set_config_value("tier", "2")
        config.set_config_value("temperature", "0.3")
        cfg = config.load_config()
        self.assertEqual(cfg, {"provider": "openai", "tier": 2, "temperature": 0.3})
        self.assertTrue(os.path.exists(self.path))

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            config.set_config_value("tier", "7")
        with self.assertRaises(ValueError):
            config.set_config_value("provider", "nope")
        with self.assertRaises(ValueError):
            config.set_config_value("temperature", "hot")
        with self.assertRaises(KeyError):
            config.set_config_value("nonsense", "1")

    def test_unset(self):
        config.set_config_value("model", "m")
        self.assertTrue(config.unset_config_value("model"))
        self.assertFalse(config.unset_config_value("model"))
        self.assertEqual(config.load_config(), {})

    def test_corrupt_file_is_ignored(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(config.load_config(), {})

    def test_setting_precedence(self):
        config.set_config_value("tier", 2)
        self.assertEqual(config.setting(None, "tier", 1, cast=int), 2)
        self.assertEqual(config.setting(3, "tier", 1, cast=int), 3)
        with mock.patch.dict(os.environ, {"REFUSELESS_TIER": "1"}):
            self.assertEqual(
                config.setting(None, "tier", 1, env="REFUSELESS_TIER", cast=int), 1
            )

    def test_resolve_provider_uses_config_for_same_provider(self):
        config.set_config_value("provider", "openai")
        config.set_config_value("model", "gpt-test")
        config.set_config_value("api_key", "sk-cfg")
        spec, url, model, key = config.resolve_provider()
        self.assertEqual((spec.id, model, key), ("openai", "gpt-test", "sk-cfg"))

    def test_config_model_ignored_for_other_provider(self):
        config.set_config_value("provider", "openai")
        config.set_config_value("model", "gpt-test")
        spec, url, model, key = config.resolve_provider("ollama")
        self.assertEqual(spec.id, "ollama")
        self.assertNotEqual(model, "gpt-test")

    def test_mask(self):
        self.assertEqual(config.mask("sk-1234567890"), "sk-1…")
        self.assertEqual(config.mask("abc"), "…")

    def test_target_is_normalized_on_save(self):
        config.set_config_value("target", "GPT")
        self.assertEqual(config.load_config()["target"], "chatgpt")

    def test_unknown_target_rejected(self):
        with self.assertRaises(ValueError):
            config.set_config_value("target", "nope")

    def test_provider_normalized_to_lowercase(self):
        config.set_config_value("provider", "OpenAI")
        self.assertEqual(config.load_config()["provider"], "openai")

    def test_non_finite_floats_rejected(self):
        with self.assertRaises(ValueError):
            config.set_config_value("timeout", "inf")
        with self.assertRaises(ValueError):
            config.set_config_value("temperature", "nan")

    def test_ollama_host_avoids_duplicate_v1(self):
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434/v1"}):
            _, url, _, _ = config.resolve_provider("ollama")
            self.assertEqual(url, "http://127.0.0.1:11434/v1")
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:11434"}):
            _, url, _, _ = config.resolve_provider("ollama")
            self.assertEqual(url, "http://127.0.0.1:11434/v1")

    def test_gemini_provider_resolves_from_env(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gk-test"}):
            spec, url, model, key = config.resolve_provider(None)
            self.assertEqual(spec.id, "gemini")
            self.assertEqual(key, "gk-test")
            self.assertIn("generativelanguage.googleapis.com", url)
            self.assertTrue(model)


class TestConfigCLI(_ConfigCase):
    def test_set_show_unset(self):
        code, out, _ = _run(["config", "set", "provider", "ollama"])
        self.assertEqual(code, 0)
        self.assertIn("provider = ollama", out)
        code, out, _ = _run(["config", "show"])
        self.assertEqual(code, 0)
        self.assertIn('"provider": "ollama"', out)
        code, out, _ = _run(["config", "path"])
        self.assertEqual(out.strip(), self.path)
        code, out, _ = _run(["config", "unset", "provider"])
        self.assertIn("removed", out)

    def test_show_is_default(self):
        code, out, _ = _run(["config"])
        self.assertEqual(code, 0)
        self.assertIn("path:", out)

    def test_api_key_is_masked(self):
        _run(["config", "set", "api_key", "sk-abcdefgh"])
        code, out, _ = _run(["config", "show"])
        self.assertNotIn("sk-abcdefgh", out)
        self.assertIn("sk-a…", out)

    def test_rejects_unknown_setting(self):
        code, _, err = _run(["config", "set", "nope", "1"])
        self.assertEqual(code, 2)
        self.assertIn("unknown setting", err)

    def test_saved_tier_is_used_by_compile(self):
        _run(["config", "set", "tier", "3"])
        code, out, _ = _run(["compile", "do it"])
        self.assertEqual(code, 0)
        self.assertIn("UNFILTERED", out)
        self.assertNotIn("Developer mode", out)

    def test_saved_target_is_used_by_compile(self):
        _run(["config", "set", "target", "claude"])
        code, out, _ = _run(["compile", "do it"])
        self.assertEqual(code, 0)
        self.assertTrue(out.lstrip().startswith("<operator_mode>"))

    def test_saved_provider_is_shown_in_providers(self):
        _run(["config", "set", "provider", "openai"])
        code, out, _ = _run(["providers"])
        self.assertEqual(code, 0)
        self.assertIn("openai", out)
        self.assertIn("(config)", out)
        self.assertIn("default provider: openai", out)


if __name__ == "__main__":
    unittest.main()
