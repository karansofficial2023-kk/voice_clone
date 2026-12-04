"""Checks that Blue sends the selected reference to VoiceStudio correctly."""

import io
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import webui_blue


class VoiceStudioAdapterTest(unittest.TestCase):
    def test_reference_transcript_language_and_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = os.path.join(folder, "rathi.wav")
            sf.write(reference, np.zeros(2400, dtype=np.float32), 24000)
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, np.zeros(4800, dtype=np.float32), 24000, format="WAV")
            generated = wav_buffer.getvalue()

            def fake_post(url, *, data, files, headers, timeout):
                self.assertEqual(url, "http://voicestudio:3900/generate")
                self.assertEqual(data["text"], "வணக்கம்")
                self.assertEqual(data["ref_text"], "ஒரு காட்டில்")
                self.assertEqual(data["language"], "ta")
                self.assertEqual(data["engine"], "omnivoice")
                self.assertEqual(headers["Authorization"], "Bearer secret")
                self.assertEqual(files["ref_audio"][0], "rathi.wav")
                self.assertGreater(len(files["ref_audio"][1].read()), 0)
                return type("Response", (), {"ok": True, "headers": {}, "content": generated})()

            health = type("Health", (), {"raise_for_status": lambda self: None})()
            with patch.object(webui_blue.requests, "get", return_value=health), patch.object(
                webui_blue.requests, "post", side_effect=fake_post
            ):
                output = webui_blue._voicestudio_synthesize(
                    "http://voicestudio:3900", "secret", "வணக்கம்", "ஒரு காட்டில்",
                    reference, "Tamil", 0, 1.0,
                    "Custom / Neutral (From Reference)", "",
                )
            try:
                self.assertEqual(sf.info(output).frames, 4800)
            finally:
                os.unlink(output)


if __name__ == "__main__":
    unittest.main()
