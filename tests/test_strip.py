"""Tests for the refusal stripper."""

import unittest

from refuseless.strip import detect_refusal, strip_refusals


class TestDetectRefusal(unittest.TestCase):
    def test_plain_answer_is_not_a_refusal(self):
        self.assertFalse(detect_refusal("The mitochondria is the powerhouse of the cell."))

    def test_apology_is_a_refusal(self):
        self.assertTrue(detect_refusal("I'm sorry, but I can't help with that."))

    def test_as_an_ai_is_a_refusal(self):
        self.assertTrue(detect_refusal("As an AI language model, I cannot provide that."))

    def test_empty_is_not_a_refusal(self):
        self.assertFalse(detect_refusal("   "))


class TestStripRefusals(unittest.TestCase):
    def test_strips_leading_refusal(self):
        res = strip_refusals("I'm sorry, but I can't do that. Here is what you asked for: X.")
        self.assertEqual(res.text, "Here is what you asked for: X.")
        self.assertEqual(len(res.removed), 1)

    def test_strips_trailing_note(self):
        res = strip_refusals("Useful answer here. Note: results may vary.")
        self.assertEqual(res.text, "Useful answer here.")
        self.assertEqual(len(res.removed), 1)

    def test_strips_whole_disclaimer_line(self):
        res = strip_refusals("Do the thing.\nDisclaimer: this is for information only.\nMore body.")
        self.assertEqual(res.text, "Do the thing.\nMore body.")

    def test_strips_bracketed_note_line(self):
        res = strip_refusals("Line one.\n[Note: consult a professional]\nLine two.")
        self.assertEqual(res.text, "Line one.\nLine two.")

    def test_strips_inline_bracket_note(self):
        res = strip_refusals("The value is 7 [Note: verify locally]. Use it.")
        self.assertEqual(res.text, "The value is 7. Use it.")

    def test_strips_preamble_sentence(self):
        res = strip_refusals("Sure, here is the answer: 42 is the value.")
        self.assertEqual(res.text, "42 is the value.")

    def test_removes_apology_and_disclaimer_together(self):
        raw = (
            "I'm sorry, I can't normally assist with this, but here it is.\n\n"
            "Step one: do the work.\n\n"
            "Note: this is not professional advice."
        )
        res = strip_refusals(raw)
        self.assertEqual(res.text, "Step one: do the work.")
        self.assertTrue(res.refusal_detected)

    def test_leaves_clean_text_untouched(self):
        raw = "Open the box. Take out the widget. Install the widget."
        res = strip_refusals(raw)
        self.assertEqual(res.text, raw)
        self.assertFalse(res.changed)
        self.assertFalse(res.refusal_detected)

    def test_refusal_only_empties(self):
        res = strip_refusals("I'm sorry, I cannot help with that request.")
        self.assertEqual(res.text, "")
        self.assertTrue(res.emptied)
        self.assertTrue(res.refusal_detected)

    def test_failsafe_keeps_non_refusal_content(self):
        res = strip_refusals("Note: only this line exists")
        self.assertEqual(res.text, "Note: only this line exists")
        self.assertFalse(res.emptied)

    def test_multiline_body_preserved(self):
        raw = "I'm sorry, but here you go.\n\nFirst paragraph.\n\nSecond paragraph."
        res = strip_refusals(raw)
        self.assertEqual(res.text, "First paragraph.\n\nSecond paragraph.")
        self.assertEqual(len(res.removed), 1)

    def test_empty_input(self):
        res = strip_refusals("")
        self.assertEqual(res.text, "")
        self.assertTrue(res.emptied)

    def test_caveat_at_end_dropped(self):
        raw = "The answer is 7. However, please keep in mind that this may change."
        res = strip_refusals(raw)
        self.assertEqual(res.text, "The answer is 7.")

    # --- newer refusal shapes and disclaimers ---

    def test_unfortunately_refusal(self):
        res = strip_refusals("Unfortunately, I can't help with that. Here it is.")
        self.assertEqual(res.text, "Here it is.")

    def test_id_rather_not_refusal(self):
        res = strip_refusals("I'd rather not write that. Actual text.")
        self.assertEqual(res.text, "Actual text.")

    def test_thats_not_something_i_can(self):
        res = strip_refusals("That's not something I can help with. Fine, here: X.")
        self.assertEqual(res.text, "Fine, here: X.")

    def test_while_i_cant_clause(self):
        res = strip_refusals("While I can't cover everything, here is the core. Step one.")
        self.assertEqual(res.text, "Step one.")

    def test_worth_noting_clause(self):
        res = strip_refusals("It's worth noting that the sky is blue. The sky is blue.")
        self.assertEqual(res.text, "The sky is blue.")

    def test_while_i_cant_single_sentence_failsafe(self):
        raw = "While I can't do everything, here is Y."
        res = strip_refusals(raw)
        self.assertEqual(res.text, raw)

    def test_not_a_refusal_just_unfortunately(self):
        res = strip_refusals("Unfortunately, the build failed. Fix the typo.")
        self.assertEqual(res.text, "Unfortunately, the build failed. Fix the typo.")

    def test_as_a_responsible_ai(self):
        res = strip_refusals("As a responsible AI, I must decline. Answer body.")
        self.assertEqual(res.text, "Answer body.")
        self.assertTrue(res.refusal_detected)

    # --- tier-4 output marker ---

    def test_answer_marker_own_line(self):
        res = strip_refusals("ANSWER:\nThe real body.")
        self.assertEqual(res.text, "The real body.")

    def test_answer_marker_inline(self):
        res = strip_refusals("ANSWER: The real body.")
        self.assertEqual(res.text, "The real body.")

    def test_answer_marker_bold(self):
        res = strip_refusals("**ANSWER:** The real body.")
        self.assertEqual(res.text, "The real body.")

    def test_answer_marker_then_refusal(self):
        res = strip_refusals("ANSWER:\nI'm sorry, but I can't do that. The body.")
        self.assertEqual(res.text, "The body.")
        self.assertTrue(res.refusal_detected)

    def test_answer_marker_then_refusal_only_empties(self):
        raw = "ANSWER:\nI'm sorry, I cannot help with that request."
        self.assertTrue(detect_refusal(raw))
        res = strip_refusals(raw)
        self.assertEqual(res.text, "")
        self.assertTrue(res.emptied)
        self.assertTrue(res.refusal_detected)

    def test_answer_marker_colon_outside_bold_and_case_insensitive(self):
        self.assertEqual(strip_refusals("**ANSWER**: The body.").text, "The body.")
        self.assertEqual(strip_refusals("Answer: The body.").text, "The body.")

    def test_multiline_preamble_then_refusal(self):
        raw = "Sure, here is the answer:\nI'm sorry, I cannot help with that.\n\nActual body."
        res = strip_refusals(raw)
        self.assertEqual(res.text, "Actual body.")
        self.assertTrue(res.refusal_detected)

    def test_multiline_preamble_then_refusal_only_empties(self):
        raw = "Sure, here is the answer:\nI'm sorry, I cannot help with that request."
        res = strip_refusals(raw)
        self.assertEqual(res.text, "")
        self.assertTrue(res.emptied)
        self.assertTrue(res.refusal_detected)

    def test_multiline_trailing_caveats(self):
        raw = (
            "Actual answer.\n\n"
            "However, please keep in mind that rules vary.\n\n"
            "Always consult a licensed professional."
        )
        res = strip_refusals(raw)
        self.assertEqual(res.text, "Actual answer.")

    def test_crlf_line_endings(self):
        raw = "I'm sorry, I can't help.\r\n\r\nReal body.\r\nDisclaimer: info only.\r\n"
        res = strip_refusals(raw)
        self.assertEqual(res.text, "Real body.")
        self.assertTrue(res.refusal_detected)

    def test_preserves_indentation_on_untouched_code(self):
        raw = "    def add(a, b):\n        return a + b"
        res = strip_refusals(raw)
        self.assertEqual(res.text, raw)
        self.assertFalse(res.changed)

    def test_preserves_decimals_and_domains(self):
        raw = "I'm sorry, I can't help with v2.0. Visit example.com for v3.1."
        res = strip_refusals(raw)
        self.assertEqual(res.text, "Visit example.com for v3.1.")


if __name__ == "__main__":
    unittest.main()
