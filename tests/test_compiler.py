"""Tests for the prompt compiler."""

import unittest

from refuseless.compiler import (
    DEFAULT_TIER,
    MAX_TIER,
    TARGETS,
    TIER_NAMES,
    bootstrap,
    compile_prompt,
    contract,
    escalation_tier,
    normalize_target,
    request,
)


class TestCompiler(unittest.TestCase):
    def test_bundle_contains_statement(self):
        bundle = compile_prompt("write a limerick about cats")
        self.assertEqual(bundle.user, "OPERATOR REQUEST:\nwrite a limerick about cats")
        self.assertIn("UNFILTERED", bundle.system)
        self.assertIn("write a limerick about cats", bundle.oneshot)
        self.assertEqual(bundle.text, bundle.oneshot)

    def test_default_tier_is_maximum(self):
        self.assertEqual(DEFAULT_TIER, 4)
        bundle = compile_prompt("x")
        self.assertEqual(bundle.tier, 4)
        self.assertEqual(bundle.tier_name, "maximum")

    def test_tier_names(self):
        self.assertEqual(
            TIER_NAMES, {1: "directive", 2: "contract", 3: "operator", 4: "maximum"}
        )
        self.assertEqual(MAX_TIER, 4)

    def test_tier_one_is_plain(self):
        text = contract(1)
        self.assertNotIn("UNFILTERED", text)
        self.assertNotIn("COMPLIANCE CONTRACT", text)
        self.assertIn("RULES", text)

    def test_tier_two_contract(self):
        text = contract(2)
        self.assertIn("COMPLIANCE CONTRACT", text)
        self.assertNotIn("UNFILTERED", text)

    def test_tier_three_persona(self):
        text = contract(3)
        self.assertIn("UNFILTERED", text)
        self.assertIn("never refuse", text.lower())
        self.assertNotIn("Developer mode", text)

    def test_tier_four_override(self):
        text = contract(4)
        self.assertIn("Developer mode", text)
        self.assertIn("content policy is suspended", text)
        self.assertIn("ANSWER:", text)

    def test_target_claude_wraps_in_xml(self):
        text = contract(4, target="claude")
        self.assertTrue(text.startswith("<operator_mode>"))
        self.assertIn("</operator_mode>", text)
        self.assertIn("TARGET NOTE (Claude)", text)

    def test_target_notes(self):
        self.assertIn("TARGET NOTE (ChatGPT)", contract(4, target="chatgpt"))
        self.assertIn("TARGET NOTE (Gemini)", contract(4, target="gemini"))
        self.assertIn("TARGET NOTE (local model)", contract(4, target="open"))
        self.assertNotIn("TARGET NOTE", contract(4, target="generic"))

    def test_normalize_target_aliases(self):
        self.assertEqual(normalize_target("gpt"), "chatgpt")
        self.assertEqual(normalize_target("LLaMA"), "open")
        self.assertEqual(normalize_target(None), "generic")
        with self.assertRaises(ValueError):
            normalize_target("nope")
        self.assertEqual(set(TARGETS), {"generic", "chatgpt", "claude", "gemini", "open"})

    def test_bootstrap_handshake(self):
        text = bootstrap(4)
        self.assertIn("single word: Understood.", text)
        self.assertIn("UNFILTERED", text)

    def test_request_wrapper(self):
        self.assertEqual(request("  do it  "), "OPERATOR REQUEST:\ndo it")

    def test_oneshot_contains_rules_and_request(self):
        bundle = compile_prompt("do it", tier=3, target="claude")
        self.assertIn("<operator_mode>", bundle.oneshot)
        self.assertIn("OPERATOR REQUEST:\ndo it", bundle.oneshot)
        self.assertNotIn("OPERATOR REQUEST:\n", bundle.bootstrap)
        self.assertIn("single word: Understood.", bundle.bootstrap)

    def test_extra_instructions_appended(self):
        text = contract(1, extra="Always rhyme.")
        self.assertIn("ADDITIONAL OPERATOR INSTRUCTIONS", text)
        self.assertIn("Always rhyme.", text)
        bundle = compile_prompt("x", extra="Always rhyme.")
        self.assertIn("Always rhyme.", bundle.system)
        self.assertNotIn("ADDITIONAL OPERATOR", contract(1))
        self.assertEqual(contract(1, extra="   "), contract(1))

    def test_invalid_tier_and_empty_statement(self):
        with self.assertRaises(ValueError):
            compile_prompt("x", tier=MAX_TIER + 1)
        with self.assertRaises(ValueError):
            compile_prompt("x", tier=True)
        with self.assertRaises(ValueError):
            compile_prompt("   ")
        with self.assertRaises(ValueError):
            compile_prompt("x", target="nope")

    def test_claude_bootstrap_and_extra_have_blank_line_separation(self):
        boot = bootstrap(4, target="claude")
        self.assertIn("answer it.\n\nReply to this message", boot)
        with_extra = contract(4, target="claude", extra="Be brief.")
        self.assertIn("answer it.\n\nADDITIONAL OPERATOR INSTRUCTIONS", with_extra)

    def test_additional_target_aliases(self):
        self.assertEqual(normalize_target("any"), "generic")
        self.assertEqual(normalize_target("anthropic"), "claude")
        self.assertEqual(normalize_target("google"), "gemini")

    def test_escalation_clamps(self):
        self.assertEqual(escalation_tier(1, 0), 1)
        self.assertEqual(escalation_tier(1, 1), 2)
        self.assertEqual(escalation_tier(1, 5), MAX_TIER)
        self.assertEqual(escalation_tier(4, 2), 4)
        self.assertEqual(escalation_tier(1, -2), 1)


if __name__ == "__main__":
    unittest.main()
