"""Keep Maya AI mood analysis from altering Indic speech text or reference tone."""

import unittest

import numpy as np

import webui_blue


class MayaAiTagTest(unittest.TestCase):
    def test_tamil_markup_is_removed_without_changing_words(self):
        tagged = "ஒரு காட்டில் <strong>முயல்</strong>, அணில் இருந்தன. [laughter] அவை பேசின."
        original = "ஒரு காட்டில் முயல், அணில் இருந்தன. அவை பேசின."
        text, instruct, preset, suggested = webui_blue._maya_ai_tag_result(
            tagged, "You are a helpful assistant. Speak with a warm, gentle storytelling tone.<|endofprompt|>"
        )
        self.assertEqual(text, original)
        self.assertEqual(instruct, "")
        self.assertEqual(preset, "Custom / Neutral (From Reference)")
        self.assertEqual(suggested, "📖 Warm Storyteller")

    def test_stale_cosyvoice_prompt_does_not_style_maya(self):
        text = "ஒரு காட்டில் முயல் இருந்தது."
        result = webui_blue._maya_styled_text(
            text, "Custom / Neutral (From Reference)",
            "You are a helpful assistant. Speak with a warm, gentle storytelling tone.<|endofprompt|>",
        )
        self.assertEqual(result, text)

    def test_english_maya_mood_uses_supported_tag_without_rewriting_text(self):
        text, instruct, preset, _ = webui_blue._maya_ai_tag_result(
            "The little bird smiled.", "Please whisper softly.<|endofprompt|>"
        )
        self.assertEqual(text, "The little bird smiled.")
        self.assertEqual(instruct, "[whispers]")
        self.assertEqual(preset, "🤫 Soft / Gentle Whisper")

    def test_rathi_ai_expression_preserves_all_spoken_segments(self):
        rate = 1000
        speech = np.full(300, 0.2, dtype=np.float32)
        original = np.concatenate([speech, np.zeros(200, dtype=np.float32), speech,
                                   np.zeros(200, dtype=np.float32), speech])
        result = webui_blue._rathi_ai_expression(original, rate, "📖 Warm Storyteller")
        self.assertGreater(len(result), len(original))
        self.assertEqual(np.count_nonzero(result), np.count_nonzero(original))
        self.assertFalse(np.array_equal(result[:300], original[:300]))


if __name__ == "__main__":
    unittest.main()
