# Copyright (c) 2026 Voice Clone Studio — Single-Page Light-Blue UI
# Lightweight clean frontend running on its own port (default 50001).
# Delegates synthesis to the primary backend on port 50000 when running (0 MB extra VRAM),
# or loads the engines directly when launched with --standalone.

import os
import sys
import argparse
import logging
import hashlib
import tempfile
import mimetypes
import html
import re
import time
import io
import requests
import gradio as gr
import numpy as np
import soundfile as sf
from gradio_client import Client, handle_file

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import webui
from cosyvoice.cli.cosyvoice import AutoModel


def _match_preset_label(instruction_text):
    """Maps an auto-tagged instruction prompt to the matching Emotion Preset option."""
    low = (instruction_text or "").lower()
    if "开心" in low or "happy" in low or "joy" in low:
        return "😊 Happy / Joyful"
    if "伤心" in low or "sad" in low or "melanchol" in low:
        return "😢 Sad / Melancholic"
    if "生气" in low or "angry" in low or "furious" in low:
        return "😡 Angry / Furious"
    if "soft" in low or "whisper" in low:
        return "🤫 Soft / Gentle Whisper"
    if "loud" in low or "energetic" in low:
        return "📢 Loud / Energetic"
    if "amusement" in low or "sarcastic" in low or "laughter" in low:
        return "🎭 Sarcastic / Amused"
    if "storytell" in low or "warm" in low:
        return "📖 Warm Storyteller"
    return "Custom / Neutral (From Reference)"


def _maya_ai_tag_result(text, instruction):
    """Keep Maya's speakable text exact; suggest styles without forcing Indic drift."""
    clean_text = _maya_clean_text(text)
    suggested = _match_preset_label(instruction)
    if _detect_language(clean_text) != "en":
        return clean_text, "", "Custom / Neutral (From Reference)", suggested
    return clean_text, MAYA_PRESET_TAGS.get(suggested, ""), suggested, suggested


def _backend_is_up(backend_url):
    base = backend_url.rstrip('/')
    for path in ("/config", "/"):
        try:
            r = requests.get(f"{base}{path}", timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
    return False


MAYA_LANGUAGES = {"English": "en", "Tamil": "ta", "Telugu": "te", "Hindi": "hi",
                  "Malayalam": "ml", "Kannada": "kn", "Bengali": "bn", "Marathi": "mr",
                  "Gujarati": "gu", "Punjabi": "pa", "Odia": "or", "Assamese": "as"}

MAYA_PRESET_TAGS = {
    "Custom / Neutral (From Reference)": "",
    "✨ AI Expression (Rathi)": "",
    "😊 Happy / Joyful": "[excited]",
    "😢 Sad / Melancholic": "[sad]",
    "😡 Angry / Furious": "[angry]",
    "🤫 Soft / Gentle Whisper": "[whispers]",
    "📢 Loud / Energetic": "[loudly]",
    "📖 Warm Storyteller": "[softly]",
    "🎭 Sarcastic / Amused": "[sarcastic]",
}
MAYA_CUSTOM_TAGS = {"[laughs]", "[sighs]", "[whispers]", "[sad]", "[excited]",
                    "[angry]", "[happy]", "[softly]", "[loudly]", "[sarcastic]",
                    "[curious]", "[calm]", "[shouting]"}

# Checked against two different Tamil texts with Tripti's original reference.
# Seed 0 in the UI means use this tested default; nonzero seeds stay user-controlled.
MAYA_TAMIL_VOICE_SEEDS = {
    "English - Tripti (Kids Moral & Folk Tale Voice)": 123,
}


def _maya_seed(voice_choice, language, seed):
    chosen = webui._normalize_seed(seed)
    if chosen == 0 and language == "ta":
        return MAYA_TAMIL_VOICE_SEEDS.get(voice_choice, 0)
    return chosen


def _maya_styled_text(text, emotion, instruction):
    if emotion not in MAYA_PRESET_TAGS:
        raise gr.Error("Choose a listed Maya emotion preset.")
    tag = MAYA_PRESET_TAGS[emotion]
    if instruction and ("<|endofprompt|>" in instruction or "You are a helpful assistant." in instruction):
        instruction = ""  # Stale CosyVoice instructions are not Maya style tags.
    if not tag and instruction and instruction.strip():
        value = instruction.strip().lower()
        if value in MAYA_CUSTOM_TAGS:
            tag = value
        else:
            for keyword, candidate in (("whisper", "[whispers]"), ("sad", "[sad]"),
                                       ("angry", "[angry]"), ("happy", "[excited]"),
                                       ("joy", "[excited]"), ("excited", "[excited]"),
                                       ("loud", "[loudly]"), ("warm", "[softly]"),
                                       ("gentle", "[softly]"), ("sarcastic", "[sarcastic]"),
                                       ("curious", "[curious]"), ("calm", "[calm]")):
                if keyword in value:
                    tag = candidate
                    break
            if not tag:
                raise gr.Error("Maya style text needs a supported tag such as [whispers], [sad], or [excited].")
    if tag and not text.lstrip().lower().startswith(tag):
        return f"{tag} {text}"
    return text


def _maya_clean_text(text):
    """Convert familiar studio tags and remove markup Maya cannot speak."""
    cleaned = html.unescape(text or "")
    cleaned = re.sub(r"<\s*/?\s*strong\s*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\s*/?\s*laughter\s*>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[(?:laughter|laugh|sigh|breath|breathing|cough)\]", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;!?।॥])", r"\1", cleaned)
    return cleaned.strip()


def _rathi_ai_expression(audio, rate, mood):
    """Add phrase dynamics and pauses without regenerating or removing spoken words."""
    signal = np.asarray(audio, dtype=np.float32).copy()
    if signal.ndim != 1 or len(signal) < rate:
        return signal
    frame = max(1, rate // 100)
    level = np.array([np.sqrt(np.mean(chunk * chunk)) for chunk in
                      (signal[i:i + frame] for i in range(0, len(signal), frame))])
    quiet = level < max(0.004, float(np.max(level)) * 0.045)
    gaps = []
    start = None
    for index, is_quiet in enumerate(np.r_[quiet, False]):
        if is_quiet and start is None:
            start = index
        elif not is_quiet and start is not None:
            if 16 <= index - start and start > 20 and index < len(level) - 20:
                gaps.append((start * frame, min(index * frame, len(signal))))
            start = None

    # Gentle dynamics affect loudness, not the reference voice's pitch or phonemes.
    if "Happy" in mood or "Joyful" in mood:
        gains = (0.94, 1.12, 1.04, 1.18, 1.02)
    elif "Sad" in mood or "Melancholic" in mood:
        gains = (0.88, 0.96, 0.83, 1.02, 0.90)
    elif "Angry" in mood or "Loud" in mood:
        gains = (1.02, 1.16, 1.04, 1.20, 1.08)
    else:
        gains = (0.92, 1.08, 0.95, 1.13, 0.98)
    boundaries = [0] + [int((a + b) / 2) for a, b in gaps[:4]] + [len(signal)]
    for index, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        if b > a:
            contour = 0.94 + 0.16 * np.sin(np.linspace(0, np.pi, b - a, dtype=np.float32))
            signal[a:b] *= gains[min(index, len(gains) - 1)] * contour
    peak = float(np.max(np.abs(signal)))
    if peak > 0.96:
        signal *= 0.96 / peak

    # Extend existing quiet gaps only, so pauses cannot split a spoken word.
    if gaps:
        insertions = [int((a + b) / 2) for a, b in gaps[:4]]
        pause = np.zeros(int(rate * 0.09), dtype=np.float32)
        pieces = []
        previous = 0
        for position in insertions:
            pieces.extend((signal[previous:position], pause))
            previous = position
        pieces.append(signal[previous:])
        signal = np.concatenate(pieces)
    return signal


def _maya_segments(text):
    """Isolate styled sentences so an early stop cannot drop the rest of a story."""
    match = re.match(r"^(\[[a-z ]+\])\s+", text)
    style = match.group(1) if match and match.group(1) in MAYA_CUSTOM_TAGS else ""
    body = text[match.end():] if style else text
    if not style and len(body) <= 400:
        return [text]
    sentences = [part.strip() for part in re.split(r"(?<=[.!?।॥])\s+|[\r\n]+", body) if part.strip()]
    if len(sentences) <= 1:
        return [text]
    return [f"{style} {part}" if style else part for part in sentences]


def _detect_language(text):
    for start, end, code in ((0x0B80, 0x0BFF, "ta"), (0x0C00, 0x0C7F, "te"),
                             (0x0D00, 0x0D7F, "ml"), (0x0900, 0x097F, "hi"),
                             (0x0C80, 0x0CFF, "kn"), (0x0980, 0x09FF, "bn"),
                             (0x0A80, 0x0AFF, "gu"), (0x0A00, 0x0A7F, "pa"),
                             (0x0B00, 0x0B7F, "or")):
        if any(start <= ord(char) <= end for char in text or ""):
            return code
    return "en"


def _selected_reference(choice, prompt_text, prompt_wav):
    if choice and not choice.startswith("(Custom"):
        voice = webui.get_saved_voices().get(choice)
        if voice is None:
            raise gr.Error(f"The selected voice {choice!r} is no longer available. Refresh the page.")
        return voice["transcript"], voice["audio_path"]
    return prompt_text, prompt_wav


def _maya_is_ready(maya_url):
    if not maya_url:
        return False
    try:
        response = requests.get(f"{maya_url.rstrip('/')}/health", timeout=3)
        return response.ok and response.json().get("ready") is True
    except (requests.RequestException, ValueError):
        return False


def _maya_synthesize(maya_url, text, prompt_text, prompt_wav, language, seed, speed, emotion,
                     instruction, voice_choice):
    base = maya_url.rstrip('/')
    if not _maya_is_ready(base):
        raise gr.Error("Maya is not ready. Start the Maya engine and wait for its model to load.")
    if not prompt_wav or not prompt_text or not prompt_text.strip():
        raise gr.Error("Maya cloning needs reference audio and its exact spoken transcript.")
    if float(speed or 1.0) != 1.0:
        raise gr.Error("Maya currently supports speaking speed 1.0 only.")
    text = _maya_clean_text(text)
    if not text:
        raise gr.Error("Enter words to synthesize after removing formatting tags.")
    if emotion == "✨ AI Expression (Rathi)" and voice_choice != "Tamil - Rathi":
        raise gr.Error("AI Expression (Rathi) requires the Tamil - Rathi voice.")
    ai_rathi = emotion == "✨ AI Expression (Rathi)"
    ai_mood = instruction if ai_rathi else ""
    if ai_rathi:
        emotion, instruction = "Custom / Neutral (From Reference)", ""
    text = _maya_styled_text(text, emotion, instruction)
    lang = MAYA_LANGUAGES.get(language) or _detect_language(text)
    reference_label = (voice_choice or "").split(" - ", 1)[0]
    ref_lang = MAYA_LANGUAGES.get(reference_label) or _detect_language(prompt_text)
    with open(prompt_wav, "rb") as source:
        audio_bytes = source.read()
    voice_id = "blue_" + hashlib.sha256(audio_bytes + prompt_text.encode("utf-8") + ref_lang.encode("ascii")).hexdigest()[:20]
    voice_response = requests.get(f"{base}/v1/voices", timeout=15)
    voice_response.raise_for_status()
    known = {item["id"] for item in voice_response.json()["voices"]}
    if voice_id not in known:
        registration = requests.post(
            f"{base}/v1/voices",
            data={"voice_id": voice_id, "ref_text": prompt_text.strip(), "lang": ref_lang, "mode": "icl_spk"},
            files={"ref_audio": (os.path.basename(prompt_wav), audio_bytes,
                                 mimetypes.guess_type(prompt_wav)[0] or "application/octet-stream")},
            timeout=120,
        )
        if registration.status_code != 409:
            registration.raise_for_status()
    parts = _maya_segments(text)
    clips = []
    for part in parts:
        payload = {"model": "maya3", "input": part, "language": lang, "voice": voice_id,
                   "response_format": "wav", "normalize": True,
                   "seed": _maya_seed(voice_choice, lang, seed)}
        for attempt in range(3):
            response = requests.post(f"{base}/v1/audio/speech", json=payload, timeout=600)
            try:
                overloaded = response.status_code == 503 and response.json().get("error", {}).get("code") == "overloaded"
            except ValueError:
                overloaded = False
            if not overloaded or attempt == 2:
                break
            time.sleep(2 * (attempt + 1))
        if not response.ok:
            if response.status_code == 503:
                raise gr.Error("Maya is busy generating other audio. Please try again shortly.")
            raise gr.Error(f"Maya synthesis failed: {response.text[:300]}")
        if len(parts) > 1:
            clip, rate = sf.read(io.BytesIO(response.content), dtype="float32")
            if rate != 24000 or clip.ndim != 1:
                raise gr.Error("Maya returned audio in an unexpected format.")
            clips.append(clip)
    output_dir = os.path.join(ROOT_DIR, "evaluation", "maya2", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    fd, output_path = tempfile.mkstemp(suffix=".wav", prefix="maya_", dir=output_dir)
    with os.fdopen(fd, "wb") as out:
        if len(parts) == 1:
            out.write(response.content)
    if len(parts) > 1:
        gap = np.zeros(2400, dtype=np.float32)
        combined = np.concatenate([piece for clip in clips for piece in (clip, gap)])[:-len(gap)]
        sf.write(output_path, combined, 24000, subtype="PCM_16")
    if ai_rathi:
        original, rate = sf.read(output_path, dtype="float32")
        sf.write(output_path, _rathi_ai_expression(original, rate, ai_mood), rate, subtype="PCM_16")
    return output_path


def _voicestudio_synthesize(url, api_key, text, prompt_text, prompt_wav, language,
                            seed, speed, emotion, instruction):
    """Clone the selected reference through VoiceStudio's form-based API."""
    base = url.rstrip('/')
    if not prompt_wav or not prompt_text or not prompt_text.strip():
        raise gr.Error("VoiceStudio cloning needs reference audio and its exact transcript.")
    try:
        status = requests.get(f"{base}/health", timeout=5)
        status.raise_for_status()
    except requests.RequestException as exc:
        raise gr.Error(f"VoiceStudio is not reachable at {base}: {exc}") from exc
    clean_text = _maya_clean_text(text)
    if not clean_text:
        raise gr.Error("Enter words to synthesize.")
    target_language = MAYA_LANGUAGES.get(language) or _detect_language(clean_text)
    data = {
        "text": clean_text,
        "language": target_language,
        "ref_text": prompt_text.strip(),
        "engine": "omnivoice",
        "speed": str(min(max(float(speed or 1.0), 0.5), 2.0)),
        "num_step": "16",
    }
    normalized_seed = webui._normalize_seed(seed)
    if normalized_seed:
        data["seed"] = str(normalized_seed)
    # CosyVoice prompts and Maya tags are not VoiceStudio instructions.
    # OmniVoice accepts a constrained attribute vocabulary; keep voice identity
    # neutral unless the user explicitly asks for its supported whisper style.
    if emotion == "🤫 Soft / Gentle Whisper" or (instruction or "").strip().lower() in ("whisper", "[whispers]"):
        data["instruct"] = "whisper"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with open(prompt_wav, "rb") as reference:
            response = requests.post(
                f"{base}/generate", data=data,
                files={"ref_audio": (os.path.basename(prompt_wav), reference,
                                      mimetypes.guess_type(prompt_wav)[0] or "application/octet-stream")},
                headers=headers, timeout=600,
            )
        if not response.ok:
            raise gr.Error(f"VoiceStudio synthesis failed ({response.status_code}): {response.text[:300]}")
        if int(response.headers.get("X-OmniVoice-Dropped-Chunks", "0") or 0) > 0:
            raise gr.Error("VoiceStudio skipped part of the text. Shorten the input or retry; incomplete audio was discarded.")
        try:
            info = sf.info(io.BytesIO(response.content))
            if info.frames <= 0:
                raise ValueError("empty audio")
        except Exception as exc:
            raise gr.Error("VoiceStudio returned no playable audio.") from exc
        fd, output_path = tempfile.mkstemp(suffix=".wav", prefix="voicestudio_")
        with os.fdopen(fd, "wb") as output:
            output.write(response.content)
        return output_path
    except requests.RequestException as exc:
        raise gr.Error(f"VoiceStudio connection failed: {exc}") from exc


def build_and_launch(port=50001, backend_url="http://localhost:50000", standalone=False,
                     model_dir="pretrained_models/CosyVoice2-0.5B",
                     indic_model_dir="pretrained_models/dhee-pravega-tts", maya_url=None,
                     voicestudio_url=None, voicestudio_api_key=None, no_fallback=False):
    use_remote_backend = (not standalone) and _backend_is_up(backend_url)

    if use_remote_backend:
        logging.info(f"Connected to primary engine backend at {backend_url} (0 MB extra VRAM).")
    elif maya_url or voicestudio_url or no_fallback:
        logging.info("Remote speech engine mode; CosyVoice will use the primary backend when available.")
    else:
        logging.info(f"Loading standalone engines from {model_dir} & {indic_model_dir}...")
        webui.cosyvoice_en = AutoModel(model_dir=model_dir)
        try:
            webui.cosyvoice_indic = AutoModel(model_dir=indic_model_dir)
        except Exception as e:
            logging.warning(f"Could not load Indic model: {e}")
            webui.cosyvoice_indic = None

    light_blue_theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="sky",
        neutral_hue="slate",
        radius_size="md",
        spacing_size="sm",
    ).set(
        body_background_fill="#e2f1ff",
        body_background_fill_dark="#e2f1ff",
        background_fill_primary="#f4f9ff",
        background_fill_primary_dark="#f4f9ff",
        background_fill_secondary="#e6f2ff",
        background_fill_secondary_dark="#e6f2ff",
        block_background_fill="#f5faff",
        block_background_fill_dark="#f5faff",
        block_border_color="#b3d4f7",
        block_border_color_dark="#b3d4f7",
        block_label_background_fill="#dceeff",
        block_label_background_fill_dark="#dceeff",
        block_label_text_color="#0f3b68",
        block_label_text_color_dark="#0f3b68",
        block_title_text_color="#0f3b68",
        block_title_text_color_dark="#0f3b68",
        panel_background_fill="#ecf5ff",
        panel_background_fill_dark="#ecf5ff",
        panel_border_color="#b3d4f7",
        panel_border_color_dark="#b3d4f7",
        input_background_fill="#fafdff",
        input_background_fill_dark="#fafdff",
        input_border_color="#a9cef5",
        input_border_color_dark="#a9cef5",
        input_border_color_focus="#2563eb",
        input_border_color_focus_dark="#2563eb",
        body_text_color="#0d2847",
        body_text_color_dark="#0d2847",
        body_text_color_subdued="#35587c",
        body_text_color_subdued_dark="#35587c",
        button_primary_background_fill="linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#d6ebff",
        button_secondary_background_fill_dark="#d6ebff",
        button_secondary_background_fill_hover="#bfe0ff",
        button_secondary_background_fill_hover_dark="#bfe0ff",
        button_secondary_border_color="#8ec2f5",
        button_secondary_border_color_dark="#8ec2f5",
        button_secondary_text_color="#0e3a6b",
        button_secondary_text_color_dark="#0e3a6b",
        checkbox_label_background_fill="#e8f3ff",
        checkbox_label_background_fill_dark="#e8f3ff",
        checkbox_label_background_fill_selected="#2563eb",
        checkbox_label_background_fill_selected_dark="#2563eb",
        checkbox_label_text_color="#0e3a6b",
        checkbox_label_text_color_dark="#0e3a6b",
        checkbox_label_text_color_selected="#ffffff",
        checkbox_label_text_color_selected_dark="#ffffff",
    )

    # Note: Target only html/body/gradio-app and unique element IDs so internal Gradio classes (like .wrap) keep normal sizing.
    light_blue_css = """
    html, body {
        background: #dcedff !important;
        min-height: 100vh;
        margin: 0;
        padding: 0;
    }
    gradio-app {
        background: linear-gradient(155deg, #d7ebff 0%, #eaf4ff 55%, #cfe6ff 100%) !important;
        min-height: 100vh;
    }
    gradio-app > .gradio-container {
        max-width: 1160px !important;
        margin: 0 auto !important;
        padding: 10px 18px 14px !important;
        background: transparent !important;
    }
    #studio-hero {
        background: linear-gradient(125deg, #c6e3ff 0%, #e5f3ff 65%, #d3eaff 100%) !important;
        border: 1px solid #96c5f4 !important;
        border-radius: 12px !important;
        padding: 10px 18px !important;
        margin-bottom: 6px !important;
        box-shadow: 0 3px 12px rgba(20, 82, 155, 0.08) !important;
    }
    #studio-hero h1 {
        margin: 0 0 2px 0 !important;
        color: #0b2d54 !important;
        font-size: 1.32rem !important;
        font-weight: 700 !important;
    }
    #studio-hero p {
        margin: 0 !important;
        color: #244b74 !important;
        font-size: 0.88rem !important;
    }
    #left-panel, #right-panel {
        background: #eef6ff !important;
        border: 1px solid #b3d4f7 !important;
        border-radius: 12px !important;
        padding: 12px 14px !important;
        box-shadow: 0 3px 12px rgba(25, 86, 158, 0.06) !important;
    }
    #compact-row {
        align-items: flex-end !important;
    }
    #ref-audio, #out-audio {
        min-height: 92px !important;
    }
    footer {
        display: none !important;
    }
    """

    saved_voices = webui.get_saved_voices()
    preferred_default = "English - Neeraj Voice"
    if preferred_default in saved_voices:
        default_voice_name = preferred_default
    elif len(saved_voices) > 0:
        default_voice_name = next(iter(saved_voices))
    else:
        default_voice_name = "(Custom Upload / Recording)"

    saved_voice_names = list(saved_voices.keys()) + ["(Custom Upload / Recording)"]
    if default_voice_name in saved_voices:
        default_audio = saved_voices[default_voice_name]["audio_path"]
        default_prompt_text = saved_voices[default_voice_name]["transcript"]
        default_prompt_interactive = False
        default_prompt_label = f"Reference Transcript (Locked — {default_voice_name})"
    else:
        default_audio = None
        default_prompt_text = ""
        default_prompt_interactive = True
        default_prompt_label = "Reference Transcript"

    preset_map = {
        "Custom / Neutral (From Reference)": "",
        "✨ AI Expression (Rathi)": "",
        "😊 Happy / Joyful": "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
        "😢 Sad / Melancholic": "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>",
        "😡 Angry / Furious": "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>",
        "🤫 Soft / Gentle Whisper": "You are a helpful assistant. Please say a sentence in a very soft voice.<|endofprompt|>",
        "📢 Loud / Energetic": "You are a helpful assistant. Please say a sentence as loudly as possible.<|endofprompt|>",
        "📖 Warm Storyteller": "You are a helpful assistant. Speak with a warm, gentle storytelling tone.<|endofprompt|>",
        "🎭 Sarcastic / Amused": "You are a helpful assistant. Please speak with amusement and laughter.<|endofprompt|>",
    }
    active_modes = ['3s Rapid Voice Clone', 'Cross-Lingual Clone', 'Natural Language Instruction']

    with gr.Blocks(title="Voice Clone Studio — Simple Light Blue UI") as demo:
        gr.HTML("""
        <div id="studio-hero">
            <h1>🎙️ Voice Clone Studio</h1>
            <p>Expressive <strong>English</strong> &amp; Native <strong>Indic</strong> Cloning &nbsp;•&nbsp; தமிழ் (Tamil) &nbsp;|&nbsp; हिन्दी (Hindi) &nbsp;|&nbsp; తెలుగు (Telugu)</p>
        </div>
        """)

        with gr.Row(equal_height=False):
            with gr.Column(scale=3, elem_id="left-panel"):
                tts_text = gr.Textbox(
                    label="1. Text to Synthesize",
                    info="Supports English plus native தமிழ், हिन्दी, and తెలుగు scripts directly.",
                    lines=4,
                    value=("ஒரு காட்டில் முயல், அணில், கரடி மூன்றும் நண்பர்களாக இருந்தன. "
                           "அவை மற்ற விலங்குகளிடம் நன்றாகத்தான் பேசிக்கொண்டு இருந்தன. "
                           "ஆனால், சில நாள்களாக எதையும் நேரிடையாகப் பேசுவதில்லை. "
                           "புதிர் போன்று பேசத் தொடங்கிவிட்டன. "
                           "கடையில் பொருளை வாங்கும்போதும் புதிராகவே பேசின") if maya_url else
                          "Welcome! Once upon a time, in a peaceful green forest, a little bird taught everyone the true value of kindness."
                )

                with gr.Row(elem_id="compact-row"):
                    emotion_preset = gr.Dropdown(
                        choices=list(preset_map.keys()),
                        label="Emotion / Delivery Preset",
                        value="Custom / Neutral (From Reference)",
                        interactive=True,
                        scale=3
                    )
                    auto_tag_btn = gr.Button("✨ AI Auto-Tag", variant="secondary", scale=1)

                instruct_text = gr.Textbox(
                    label="Maya Style Tag (Optional — Best Effort)" if maya_url else "Style / Emotion Instruction (Optional — English Only)",
                    lines=1,
                    placeholder="Choose a preset or enter [whispers], [sad], [excited], etc." if maya_url else
                                "Auto-filled by Emotion Preset or ✨ AI Auto-Tag. Leave empty to match reference audio.",
                    value=''
                )

                with gr.Accordion("⚙️ Advanced Settings (Mode, Speed, Seed)", open=False):
                    engine = gr.Radio(
                        choices=["CosyVoice"] + (["Maya 2 Native"] if maya_url else [])
                                + (["VoiceStudio"] if voicestudio_url else []),
                        value="Maya 2 Native" if maya_url else "CosyVoice",
                        label="Voice Engine",
                    )
                    language = gr.Dropdown(
                        choices=["Auto (from text)"] + list(MAYA_LANGUAGES), value="Auto (from text)",
                        label="Output Language (Maya / VoiceStudio)",
                    )
                    mode_checkbox_group = gr.Radio(
                        choices=active_modes,
                        label='CosyVoice Synthesis Mode (used only with CosyVoice)',
                        value='3s Rapid Voice Clone'
                    )
                    with gr.Row():
                        speed = gr.Slider(
                            value=1.0,
                            label="Speaking Speed (1.0 Recommended for Voice Matching)",
                            minimum=0.5,
                            maximum=2.0,
                            step=0.05,
                            scale=3
                        )
                        seed = gr.Number(value=0, precision=0, minimum=0, maximum=2147483647,
                                         label="Seed (0 = tested voice default)", scale=1)

            with gr.Column(scale=2, elem_id="right-panel"):
                saved_voice_dropdown = gr.Dropdown(
                    choices=saved_voice_names,
                    value=default_voice_name,
                    label="2. Choose Cloned Voice"
                )

                prompt_wav = gr.Audio(
                    sources=['upload', 'microphone'],
                    type='filepath',
                    label='Reference Voice Sample (Upload / Record / Auto-Loaded)',
                    value=default_audio,
                    elem_id="ref-audio"
                )

                prompt_text = gr.Textbox(
                    label=default_prompt_label,
                    lines=1,
                    placeholder="Auto-filled for library voices, or type exact words spoken in your custom audio...",
                    value=default_prompt_text,
                    interactive=default_prompt_interactive
                )

                generate_button = gr.Button("🎙️ Generate Audio", variant="primary", size="lg", elem_id="gen-btn")
                audio_output = gr.Audio(label="Generated Speech", autoplay=True, elem_id="out-audio")

        def on_auto_tag(text, current_mode, current_engine, voice_choice):
            webui.validate_tts_text(text)
            if current_engine == "VoiceStudio":
                raise gr.Error("AI Auto-Tag uses CosyVoice markup. Choose neutral or whisper for VoiceStudio.")
            source_text = _maya_clean_text(text) if current_engine == "Maya 2 Native" else text
            tagged, instr = webui.auto_tag_text_with_llm(source_text, announce=current_engine != "Maya 2 Native")
            new_mode = current_mode if current_mode in active_modes else '3s Rapid Voice Clone'
            if current_engine == "Maya 2 Native":
                safe_text, maya_instr, preset, suggested = _maya_ai_tag_result(source_text, instr)
                if voice_choice == "Tamil - Rathi" and _detect_language(safe_text) == "ta":
                    gr.Info(f"Rathi AI Expression: {suggested}. Using safe phrase emphasis and pauses to keep every spoken word.")
                    return safe_text, suggested, gr.update(value="✨ AI Expression (Rathi)"), new_mode
                if preset == "Custom / Neutral (From Reference)" and suggested != preset:
                    gr.Info(f"AI suggests {suggested}. Kept native-language text neutral for clearer pronunciation; choose the preset manually to try it.")
                return safe_text, maya_instr, gr.update(value=preset), new_mode
            matched = _match_preset_label(instr)
            return tagged, instr, gr.update(value=matched), new_mode

        auto_tag_btn.click(
            fn=on_auto_tag,
            inputs=[tts_text, mode_checkbox_group, engine, saved_voice_dropdown],
            outputs=[tts_text, instruct_text, emotion_preset, mode_checkbox_group]
        )

        def select_voice(choice, current_mode):
            if not choice or choice.startswith("(Custom"):
                return (
                    None,
                    gr.update(value="", interactive=True, label="Reference Transcript"),
                    current_mode
                )
            voices = webui.get_saved_voices()
            if choice in voices:
                v = voices[choice]
                new_mode = current_mode if current_mode in active_modes else '3s Rapid Voice Clone'
                return (
                    v["audio_path"],
                    gr.update(value=v["transcript"], interactive=False, label=f"Reference Transcript (Locked — {choice})"),
                    new_mode
                )
            return None, gr.update(value="", interactive=True, label="Reference Transcript"), current_mode

        saved_voice_dropdown.change(
            fn=select_voice,
            inputs=[saved_voice_dropdown, mode_checkbox_group],
            outputs=[prompt_wav, prompt_text, mode_checkbox_group]
        )

        def on_preset_select(choice, text, current_mode, current_engine):
            new_mode = current_mode if current_mode in active_modes else '3s Rapid Voice Clone'
            if current_engine == "Maya 2 Native":
                instr = "📖 Warm Storyteller" if choice == "✨ AI Expression (Rathi)" else MAYA_PRESET_TAGS.get(choice, "")
            elif current_engine == "VoiceStudio":
                instr = "whisper" if choice == "🤫 Soft / Gentle Whisper" else ""
            else:
                instr = preset_map.get(choice, "")
            return text, instr, gr.update(value=choice), new_mode

        emotion_preset.select(
            fn=on_preset_select,
            inputs=[emotion_preset, tts_text, mode_checkbox_group, engine],
            outputs=[tts_text, instruct_text, emotion_preset, mode_checkbox_group]
        )

        def on_engine_change(chosen):
            if chosen == "Maya 2 Native":
                return gr.update(value="", label="Maya Style Tag (Optional — Best Effort)",
                                 placeholder="Choose a preset or enter [whispers], [sad], [excited], etc."), gr.update(value="✨ AI Mood Check")
            if chosen == "VoiceStudio":
                return gr.update(value="", label="VoiceStudio Style (Optional)",
                                 placeholder="Neutral matches the reference; whisper is supported."), gr.update(value="✨ AI Auto-Tag")
            return gr.update(value="", label="Style / Emotion Instruction (Optional — English Only)",
                             placeholder="Choose a preset or enter a CosyVoice style instruction."), gr.update(value="✨ AI Auto-Tag")

        engine.change(fn=on_engine_change, inputs=[engine], outputs=[instruct_text, auto_tag_btn])

        def refresh_voices_on_load():
            voices = webui.get_saved_voices()
            names = list(voices.keys()) + ["(Custom Upload / Recording)"]
            default = preferred_default if preferred_default in voices else names[0]
            return gr.update(choices=names, value=default)

        demo.load(fn=refresh_voices_on_load, inputs=[], outputs=[saved_voice_dropdown])

        def synthesize(tts_text, mode_checkbox_group, prompt_text, prompt_wav, instruct_text, seed, speed,
                       engine, language, emotion_preset, saved_voice_choice):
            webui.validate_tts_text(tts_text)
            if emotion_preset == "✨ AI Expression (Rathi)" and engine != "Maya 2 Native":
                raise gr.Error("Rathi AI Expression requires the Maya 2 Native engine.")
            prompt_text, prompt_wav = _selected_reference(saved_voice_choice, prompt_text, prompt_wav)
            if engine == "Maya 2 Native":
                try:
                    return _maya_synthesize(maya_url, tts_text, prompt_text, prompt_wav,
                                            language, seed, speed, emotion_preset, instruct_text,
                                            saved_voice_choice)
                except requests.RequestException as exc:
                    raise gr.Error(f"Maya connection failed: {exc}") from exc
            if engine == "VoiceStudio":
                return _voicestudio_synthesize(voicestudio_url, voicestudio_api_key,
                                               tts_text, prompt_text, prompt_wav, language,
                                               seed, speed, emotion_preset, instruct_text)
            if not standalone and _backend_is_up(backend_url):
                client = Client(backend_url)
                wav_arg = handle_file(prompt_wav) if prompt_wav else None
                out_path = client.predict(
                    tts_text=tts_text,
                    mode_checkbox_group=mode_checkbox_group,
                    sft_dropdown="",
                    prompt_text=prompt_text or "",
                    prompt_wav_upload=wav_arg,
                    prompt_wav_record=None,
                    instruct_text=instruct_text or "",
                    seed=webui._normalize_seed(seed),
                    stream=False,
                    speed=min(max(float(speed or 1.0), 0.5), 2.0),
                    api_name="/generate_audio"
                )
                return out_path

            if maya_url or voicestudio_url or no_fallback:
                raise gr.Error("CosyVoice backend is not running on port 50000. Start it before selecting CosyVoice.")

            # Standalone local fallback when primary port 50000 is not running
            if getattr(webui, 'cosyvoice_en', None) is None:
                webui.cosyvoice_en = AutoModel(model_dir=model_dir)
                try:
                    webui.cosyvoice_indic = AutoModel(model_dir=indic_model_dir)
                except Exception:
                    webui.cosyvoice_indic = None

            last_chunk = None
            for chunk in webui.generate_audio(
                tts_text, mode_checkbox_group, "", prompt_text, prompt_wav, None, instruct_text,
                webui._normalize_seed(seed), False, min(max(float(speed or 1.0), 0.5), 2.0)
            ):
                last_chunk = chunk
            return last_chunk

        generate_button.click(
            fn=synthesize,
            inputs=[tts_text, mode_checkbox_group, prompt_text, prompt_wav, instruct_text, seed, speed,
                    engine, language, emotion_preset, saved_voice_dropdown],
            outputs=[audio_output]
        )

    demo.queue(max_size=20, default_concurrency_limit=1)
    demo.launch(
        server_name='0.0.0.0',
        server_port=port,
        allowed_paths=[os.path.join(ROOT_DIR, 'Voices'), os.path.join(ROOT_DIR, 'asset')],
        theme=light_blue_theme,
        css=light_blue_css,
        show_error=True
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=50001)
    parser.add_argument('--backend_url', type=str, default='http://localhost:50000')
    parser.add_argument('--standalone', action='store_true')
    parser.add_argument('--model_dir', type=str, default='pretrained_models/CosyVoice2-0.5B')
    parser.add_argument('--indic_model_dir', type=str, default='pretrained_models/dhee-pravega-tts')
    parser.add_argument('--maya_url', type=str, default=None)
    parser.add_argument('--voicestudio_url', type=str, default=None)
    parser.add_argument('--no_fallback', action='store_true',
                        help='Do not load CosyVoice models inside Blue if the backend is unavailable')
    args = parser.parse_args()

    build_and_launch(
        port=args.port,
        backend_url=args.backend_url,
        standalone=args.standalone,
        model_dir=args.model_dir,
        indic_model_dir=args.indic_model_dir,
        maya_url=args.maya_url,
        voicestudio_url=args.voicestudio_url,
        voicestudio_api_key=os.getenv("VOICESTUDIO_API_KEY", ""),
        no_fallback=args.no_fallback,
    )
