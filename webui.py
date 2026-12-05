# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#               2026 Enhanced with Dhee Pravega-TTS Native Indic Engine
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import re
import difflib
import argparse
import json
import requests
import gradio as gr
import numpy as np
import torch
import torchaudio
import random
from scipy import signal

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.extend([ROOT_DIR, f'{ROOT_DIR}/third_party/Matcha-TTS'])
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import logging
from cosyvoice.utils.common import set_all_random_seed

# Regex matching Indic scripts (Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam)
INDIC_PATTERN = re.compile(r'[\u0900-\u0D7F]')


def is_indic_request(tts_text: str, prompt_text: str = '', prompt_wav: str = '') -> bool:
    """Select the speech engine from the requested text, not the reference clip."""
    return bool(tts_text and INDIC_PATTERN.search(tts_text))


def _split_indic_text(text: str, max_chars: int = 35) -> list[str]:
    """Keep Indic clauses short so one early EOS cannot skip later words."""
    parts = []
    for sentence in re.split(r'(?<=[.!?।॥])\s+|[\r\n]+', text.strip()):
        if not sentence.strip():
            continue
        clauses = re.findall(r'[^,，،]+[,，،]?', sentence)
        current = ""
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            candidate = (current + " " + clause).strip() if current else clause
            if current and len(current) >= 15 and len(candidate) > max_chars:
                parts.append(current)
                current = clause
            else:
                current = candidate
        if current:
            parts.append(current)
    return parts or [text]


inference_mode_list = ['Pretrained Voice', '3s Rapid Voice Clone', 'Cross-Lingual Clone', 'Natural Language Instruction']
instruct_dict = {
    'Pretrained Voice': '1. Select a pretrained speaker from the dropdown.\n2. Click the "Generate Audio" button.',
    '3s Rapid Voice Clone': '1. Upload or select reference audio (<= 30s, >= 16kHz).\n2. Enter or verify prompt text matching the audio.\n3. Click "Generate Audio".',
    'Cross-Lingual Clone': '1. Upload or select prompt audio (<= 30s, >= 16kHz).\n2. Enter synthesis text in any target language.\n3. Click "Generate Audio".',
    'Natural Language Instruction': '1. Select an emotion preset or enter emotion instruction (English voices).\n2. For Indic voices, select emotional reference audio (Nila, Swara, Mouni).\n3. Click "Generate Audio".'
}
stream_mode_list = [('No', False), ('Yes', True)]
prompt_sr = 16000

VOICES_DIR = os.path.join(ROOT_DIR, 'Voices')


def get_saved_voices():
    voices = {}
    if os.path.exists(VOICES_DIR):
        for fname in sorted(os.listdir(VOICES_DIR)):
            if fname.lower().endswith(('.mp3', '.wav', '.flac', '.m4a')):
                base_name = os.path.splitext(fname)[0]
                audio_path = os.path.join(VOICES_DIR, fname)
                txt_path = os.path.join(VOICES_DIR, base_name + '.txt')
                transcript = ""
                if os.path.exists(txt_path):
                    try:
                        with open(txt_path, 'r', encoding='utf-8') as f:
                            transcript = f.read().strip()
                    except Exception as e:
                        logging.warning(f"Failed to read {txt_path}: {e}")
                voices[base_name] = {
                    "audio_path": audio_path,
                    "transcript": transcript
                }
    return voices


def _select_ollama_models(base_url="http://127.0.0.1:11434"):
    """Orders fast local Ollama text models, preferring any suitable model already in VRAM."""
    preferred_order = ["llama3.1:8b", "qwen3:8b"]
    max_model_bytes = 7_500_000_000  # Avoid >7.5GB models (e.g. 14B) on 12GB GPUs sharing VRAM with TTS

    def _is_fast_text_model(name, size_bytes):
        low = name.lower()
        if any(skip in low for skip in ("-vl", "vl:", "embed", "rerank")):
            return False
        if size_bytes and size_bytes > max_model_bytes:
            return False
        return True

    resident = []
    try:
        ps_res = requests.get(f"{base_url}/api/ps", timeout=2)
        if ps_res.status_code == 200:
            for m in ps_res.json().get("models", []):
                name = m.get("name", "")
                if name and _is_fast_text_model(name, m.get("size", 0)):
                    resident.append(name)
    except Exception:
        # Ollama service not reachable; skip straight to heuristic fallback
        return []

    installed = []
    try:
        tags_res = requests.get(f"{base_url}/api/tags", timeout=2)
        if tags_res.status_code == 200:
            installed = [
                m.get("name", "")
                for m in tags_res.json().get("models", [])
                if m.get("name") and _is_fast_text_model(m.get("name", ""), m.get("size", 0))
            ]
    except Exception:
        pass

    ordered = []
    for name in resident + preferred_order + installed:
        if name and name not in ordered and (not installed or name in installed or name in resident):
            ordered.append(name)
    return ordered or preferred_order


def _release_ollama_vram(base_url="http://127.0.0.1:11434"):
    """Unloads resident Ollama models so PyTorch TTS keeps full GPU VRAM speed."""
    try:
        ps_res = requests.get(f"{base_url}/api/ps", timeout=0.5)
        if ps_res.status_code != 200:
            return
        models = ps_res.json().get("models", [])
        for m in models:
            name = m.get("name", "")
            if name:
                requests.post(
                    f"{base_url}/api/generate",
                    json={"model": name, "keep_alive": 0},
                    timeout=1.5,
                )
        if models and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _normalize_speech_event_tags(text):
    """Normalizes LLM/user angle-bracket sound tags to valid CosyVoice 2 tokens."""
    if not text:
        return text
    text = re.sub(r'</(?:breath|quick_breath|sigh|cough|noise)\s*>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<(breath|quick_breath|sigh|cough|noise)\s*/?>', lambda m: f'[{m.group(1).lower()}]', text, flags=re.IGNORECASE)

    # Fix missing slash on closing <laughter> pairs or stray unclosed <laughter>
    open_l = len(re.findall(r'<laughter>', text, flags=re.IGNORECASE))
    close_l = len(re.findall(r'</laughter>', text, flags=re.IGNORECASE))
    if open_l > close_l:
        if close_l == 0 and open_l % 2 == 0:
            toggle = [False]
            def _pair_laughter(_m):
                toggle[0] = not toggle[0]
                return '<laughter>' if toggle[0] else '</laughter>'
            text = re.sub(r'<laughter>', _pair_laughter, text, flags=re.IGNORECASE)
        else:
            text = re.sub(r'</?laughter>', '[laughter]', text, flags=re.IGNORECASE)
    return text


def _normalize_technical_and_letters(text: str) -> str:
    """Normalizes technical acronyms, programming language names, isolated single letters, and ensures proper terminal sentence punctuation for clear articulation."""
    if not text or not str(text).strip():
        return text

    # 1. Specific programming languages and technical terms (before word boundary checks)
    text = re.sub(r'(?i)\bC\s*\+\+', 'See plus plus', text)
    text = re.sub(r'(?i)\bC#', 'See sharp', text)
    text = re.sub(r'(?i)\bF#', 'Ef sharp', text)
    text = re.sub(r'(?i)\b\.NET\b', 'Dot Net', text)

    # 2. Tech-specific single letter combinations before keywords
    tech_letters = {
        'C': 'See', 'c': 'See',
        'R': 'Ar', 'r': 'Ar',
        'K': 'Kay', 'k': 'Kay',
        'X': 'Ex', 'x': 'Ex',
        'B': 'Bee', 'b': 'Bee',
        'D': 'Dee', 'd': 'Dee',
    }
    text = re.sub(
        r'\b([cCrRkKxXbBdD])\s+(programming|language|code|tutorial|script|compiler|syntax|developer|development|standard|pointer|pointers|function|functions|variable|variables|programs?|project)\b',
        lambda m: f"{tech_letters.get(m.group(1), m.group(1))} {m.group(2)}",
        text,
        flags=re.IGNORECASE
    )

    # 3. Isolated single letters (consonants/vowels) that are NOT valid standalone English words ('a', 'A', 'I')
    single_letter_names = {
        'b': 'Bee', 'c': 'See', 'd': 'Dee', 'e': 'Ee', 'f': 'Ef',
        'g': 'Jee', 'h': 'Aitch', 'j': 'Jay', 'k': 'Kay', 'l': 'El',
        'm': 'Em', 'n': 'En', 'p': 'Pee', 'q': 'Cue', 'r': 'Ar',
        's': 'Es', 't': 'Tee', 'u': 'You', 'v': 'Vee', 'w': 'Double-U',
        'x': 'Ex', 'y': 'Why', 'z': 'Zee'
    }
    for letter, name in single_letter_names.items():
        text = re.sub(rf'\b{letter}\b', name, text, flags=re.IGNORECASE)

    # 4. Ensure terminal sentence punctuation if missing
    clean = text.strip()
    if clean and clean[-1] not in '.!?:;,"\'”…)':
        text = clean + '.'

    return text


def validate_tts_text(text):
    """Validates that input text is non-empty before tagging or synthesis."""
    if not text or not str(text).strip():
        raise gr.Error("Empty text is not allowed. Please enter text to synthesize.")


def _strip_all_speech_tags(text):
    """Removes XML and bracket tags and collapses whitespace for length comparison."""
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>|\[[^\]]+\]', '', text)).strip()


def _sanitize_llm_tags(tagged, original_text):
    """Cleans hallucinated tags, trailing noises, and duplicated clauses while preserving original words."""
    orig_clean = re.sub(r'\s+', ' ', (original_text or '').strip())
    tagged = (tagged or '').strip() or original_text
    tagged = _normalize_speech_event_tags(tagged)
    tagged = re.sub(r'(?:\s*\[(?:laughter|sigh|breath|quick_breath)\])+\s*$', '', tagged, flags=re.IGNORECASE).strip()
    plain_tagged = _strip_all_speech_tags(tagged)
    if not plain_tagged or len(plain_tagged) < len(orig_clean) * 0.6:
        return original_text

    # Guard against LLM duplicating a single sentence just to insert a mid-clause event tag
    if len(plain_tagged) > max(len(orig_clean) * 1.25, len(orig_clean) + 12):
        best_prefix = None
        for m in re.finditer(r'(?:\[(?:laughter|sigh|breath|quick_breath)\]|[?!.])', tagged, flags=re.IGNORECASE):
            candidate = re.sub(
                r'(?:\s*\[(?:laughter|sigh|breath|quick_breath)\])+\s*$',
                '',
                tagged[:m.end()].strip(),
                flags=re.IGNORECASE,
            ).strip()
            cand_plain = _strip_all_speech_tags(candidate)
            if cand_plain and 0.8 <= (len(cand_plain) / max(len(orig_clean), 1)) <= 1.15:
                if difflib.SequenceMatcher(None, orig_clean.lower(), cand_plain.lower()).ratio() >= 0.85:
                    if candidate.count('<strong>') > candidate.count('</strong>'):
                        candidate += '</strong>'
                    best_prefix = candidate
                    break
        return best_prefix if best_prefix else original_text
    return tagged


def auto_tag_text_with_llm(text, announce=True):
    validate_tts_text(text)

    emotion_instructions = {
        "Happy": "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
        "Sad": "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>",
        "Angry": "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>",
        "Soft Whisper": "You are a helpful assistant. Please say a sentence in a very soft voice.<|endofprompt|>",
        "Loud": "You are a helpful assistant. Please say a sentence as loudly as possible.<|endofprompt|>",
        "Storyteller": "You are a helpful assistant. Speak with a warm, gentle storytelling tone.<|endofprompt|>",
    }

    ollama_base = "http://127.0.0.1:11434"
    ollama_url = f"{ollama_base}/api/generate"
    prompt = f"""You are an expert TTS audio director for CosyVoice 2.
Analyze the following text for speech synthesis:
Text: "{text}"

Tasks:
1. Detect dominant emotion: "Happy", "Sad", "Angry", "Soft Whisper", "Loud", or "Storyteller".
2. Select instruction prompt for CosyVoice 2:
   - Happy: "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>"
   - Sad: "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>"
   - Angry: "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>"
   - Soft Whisper: "You are a helpful assistant. Please say a sentence in a very soft voice.<|endofprompt|>"
   - Loud: "You are a helpful assistant. Please say a sentence as loudly as possible.<|endofprompt|>"
   - Storyteller: "You are a helpful assistant. Speak with a warm, gentle storytelling tone.<|endofprompt|>"
3. Enhance the text with natural word-level tags for expressive speech:
   - <strong>word</strong> around 1 to 3 key dramatic or emphatic words
   - [laughter] at places where the speaker is amused or smiling
   - [sigh] when expressing sadness, weariness, or relief
   - [breath] for a natural inhalation pause before key clauses
   CRITICAL: Return ONLY ONE copy of the original text with tags inserted inside it. NEVER repeat, duplicate, or rewrite any sentence just to place a tag, and do not append tags at the very end.

Return JSON only:
{{
  "emotion": "...",
  "instruction": "...",
  "tagged_text": "..."
}}
"""
    candidate_models = _select_ollama_models(ollama_base)
    for model_name in candidate_models:
        try:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": "3m",
                "options": {
                    "temperature": 0.3,
                    "num_predict": max(400, len(text) * 2),
                },
            }
            if "qwen3" in model_name.lower():
                payload["think"] = False

            res = requests.post(ollama_url, json=payload, timeout=(3, 45))
            if res.status_code == 200:
                raw_resp = res.json().get('response', '{}')
                try:
                    result = json.loads(raw_resp)
                except json.JSONDecodeError:
                    match = re.search(r'\{.*\}', raw_resp, re.DOTALL)
                    result = json.loads(match.group(0)) if match else {}

                tagged = _sanitize_llm_tags(result.get('tagged_text', ''), text)

                emo = (result.get('emotion') or 'Detected').strip()
                instruction = (result.get('instruction') or '').strip()
                if not instruction:
                    instruction = emotion_instructions.get(emo, emotion_instructions["Storyteller"])
                if instruction != '' and '<|endofprompt|>' not in instruction:
                    instruction += '<|endofprompt|>'

                if announce:
                    gr.Info(f"✨ AI Auto-Tagged as [{emo}] using local Ollama ({model_name})!")
                return tagged, instruction
        except Exception as e:
            logging.warning(f"Ollama auto-tag with {model_name} failed: {e}")

    # Fallback heuristic
    tagged = text
    lower = text.lower()
    if any(w in lower for w in ['happy', 'glee', 'smile', 'joy', 'celebrat', 'won', 'exciting', 'danced']):
        instruction = emotion_instructions["Happy"]
        tagged = tagged.replace('!', '! [laughter] ')
        emo = "Happy"
    elif any(w in lower for w in ['sad', 'crying', 'lost', 'tears', 'alone', 'heartbroken', 'sorrow']):
        instruction = emotion_instructions["Sad"]
        tagged = '[sigh] ' + tagged
        emo = "Sad"
    elif any(w in lower for w in ['angry', 'furious', 'hate', 'shouted', 'stop', 'strict']):
        instruction = emotion_instructions["Angry"]
        emo = "Angry"
    elif any(w in lower for w in ['soft', 'whisper', 'night', 'sleep', 'quiet', 'gentle']):
        instruction = emotion_instructions["Soft Whisper"]
        emo = "Soft Whisper"
    else:
        instruction = emotion_instructions["Storyteller"]
        emo = "Storyteller"
    if announce:
        gr.Info(f"✨ Auto-tagged as [{emo}] using heuristic analyzer.")
    return tagged, instruction


def _normalize_seed(seed) -> int:
    """Clamp user-supplied seed to numpy's valid [0, 2**32 - 1] range."""
    try:
        if seed is None or (isinstance(seed, float) and np.isnan(seed)):
            return 0
        return abs(int(float(seed))) % (2 ** 32)
    except (TypeError, ValueError, OverflowError):
        return 0


def _wsola_stretch(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Pitch-preserving WSOLA time-stretch for clean speech speed adjustment."""
    if abs(speed - 1.0) < 1e-4 or len(audio) < 512:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    win_len = int(round(0.050 * sr))
    if win_len % 2 == 1:
        win_len += 1
    hs = win_len // 2
    ha_float = hs * float(speed)
    delta = int(round(0.015 * sr))

    max_start = len(x) - win_len
    if max_start <= 0:
        return x

    win = np.hanning(win_len).astype(np.float32)
    target_len = max(win_len, int(round(len(x) / float(speed))))
    out = np.zeros(target_len + win_len, dtype=np.float32)
    norm = np.zeros(target_len + win_len, dtype=np.float32)

    out[:win_len] += x[:win_len] * win
    norm[:win_len] += win

    syn_pos = hs
    ana_idx = 1
    prev_ana_pos = 0

    while True:
        if syn_pos + win_len > len(out):
            break
        nominal = int(round(ana_idx * ha_float))
        if nominal >= max_start:
            break

        nat_pos = prev_ana_pos + hs
        if nat_pos + hs > len(x):
            break
        ref_seg = x[nat_pos: nat_pos + hs]
        ref_energy = float(np.dot(ref_seg, ref_seg)) + 1e-8

        lo = max(0, nominal - delta)
        hi = min(max_start, nominal + delta)
        if hi <= lo:
            best_pos = nominal
        else:
            cand_slice = x[lo: hi + hs]
            if len(cand_slice) >= hs and hs > 0:
                corr = np.correlate(cand_slice, ref_seg, mode="valid")
                c_sq = np.cumsum(np.insert(cand_slice ** 2, 0, 0.0))
                cand_energy = c_sq[hs: hs + len(corr)] - c_sq[:len(corr)]
                denom = np.sqrt(np.maximum(cand_energy, 1e-8) * ref_energy)
                best_pos = lo + int(np.argmax(corr / denom))
            else:
                best_pos = nominal

        out[syn_pos: syn_pos + win_len] += x[best_pos: best_pos + win_len] * win
        norm[syn_pos: syn_pos + win_len] += win

        prev_ana_pos = best_pos
        syn_pos += hs
        ana_idx += 1

    valid_len = min(target_len, syn_pos + hs)
    out = out[:valid_len]
    norm = norm[:valid_len]
    mask = norm > 1e-6
    out[mask] /= norm[mask]
    return out


def _crossfade_chunks(audio_list: list, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    """Concatenate synthesized chunks using a smooth equal-power Hann crossfade."""
    chunks = [np.asarray(c, dtype=np.float32).flatten() for c in audio_list if len(c) > 0]
    if not chunks:
        return np.zeros(sr, dtype=np.float32)
    out = chunks[0].copy()
    overlap_max = max(16, int(round((fade_ms / 1000.0) * sr)))
    for nxt in chunks[1:]:
        ov = min(overlap_max, len(out) // 4, len(nxt) // 4)
        if ov >= 16:
            fade_out = np.cos(np.linspace(0.0, np.pi / 2.0, ov, dtype=np.float32))
            fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, ov, dtype=np.float32))
            blended = out[-ov:] * fade_out + nxt[:ov] * fade_in
            out = np.concatenate([out[:-ov], blended, nxt[ov:]])
        else:
            out = np.concatenate([out, nxt])
    return out


def _apply_studio_presence_eq(audio: np.ndarray, sr: int, shelf_db: float = 2.0, shelf_hz: float = 3500.0) -> np.ndarray:
    """Apply high-pass filtering and a gentle high-shelf for studio presence."""
    if len(audio) < 128:
        return audio
    try:
        x = audio.astype(np.float64)
        # 1. 2nd-order Butterworth high-pass at 60 Hz to remove sub-bass rumble
        sos_hp = signal.butter(2, 60.0, btype='highpass', fs=sr, output='sos')
        x = signal.sosfilt(sos_hp, x)

        # 2. Gentle studio high-shelf. Tripti uses a slightly brighter profile
        # because the ElevenLabs reference has more upper-mid/air energy.
        f0 = min(float(shelf_hz), sr * 0.45)
        gain_db = float(shelf_db)
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * f0 / sr
        alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
        cos_w0 = np.cos(w0)

        b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
        b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * cos_w0 + 2 * np.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
        a2 = (A + 1) - (A - 1) * cos_w0 - 2 * np.sqrt(A) * alpha

        b = np.array([b0, b1, b2]) / a0
        a = np.array([a0, a1, a2]) / a0
        x = signal.lfilter(b, a, x)
        return x.astype(np.float32)
    except Exception:
        return audio


def _finalize_audio(audio_list: list, sample_rate: int, speed: float = 1.0, voice_profile: str = "") -> np.ndarray:
    """Finalize speech, with an optional reference-specific studio profile."""
    audio = _crossfade_chunks(audio_list, sample_rate)
    if len(audio) == 0:
        return np.zeros(sample_rate, dtype=np.int16)

    if abs(speed - 1.0) > 1e-4:
        audio = _wsola_stretch(audio, sample_rate, speed)

    # Remove DC offset
    audio = audio - float(np.mean(audio))

    # Tripti's ElevenLabs reference is brighter than the native 24 kHz output.
    # Keep this profile local to Tripti so other cloned voices are unchanged.
    if voice_profile == "tripti":
        audio = _apply_studio_presence_eq(audio, sample_rate, shelf_db=3.5, shelf_hz=3200.0)
    elif voice_profile == "riya":
        # Riya's reference is warmer than the native model output.  A small
        # negative shelf reduces the perceived sharp/high-pitched character
        # without pitch-shifting the voice or damaging speaker identity.
        audio = _apply_studio_presence_eq(audio, sample_rate, shelf_db=-1.0, shelf_hz=3500.0)
    else:
        audio = _apply_studio_presence_eq(audio, sample_rate)

    # 10ms fade-in and fade-out to avoid abrupt start/end boundary clicks
    edge_samples = min(int(round(0.010 * sample_rate)), len(audio) // 6)
    if edge_samples > 4:
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, edge_samples, dtype=np.float32)))
        audio[:edge_samples] *= fade
        audio[-edge_samples:] *= fade[::-1]

    # Soft peak ceiling at 0.95 so HiFT peaks never hit hard +-1.0 digital clipping
    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio = audio * (0.95 / peak)

    return np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)


def _resample_int16(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """High-quality output resampling for delivery-format compatibility."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    try:
        gcd = int(np.gcd(src_rate, dst_rate))
        up, down = dst_rate // gcd, src_rate // gcd
        resampled = signal.resample_poly(audio.astype(np.float32), up, down)
        return np.clip(resampled, -32768, 32767).astype(np.int16)
    except Exception:
        return audio


def generate_audio(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                   seed, stream, speed):
    validate_tts_text(tts_text)
    seed = _normalize_seed(seed)
    try:
        speed = min(max(float(speed or 1.0), 0.5), 2.0)
    except (TypeError, ValueError):
        speed = 1.0
    infer_speed = 1.0 if not stream else speed
    if prompt_wav_upload is not None:
        prompt_wav = prompt_wav_upload
    elif prompt_wav_record is not None:
        prompt_wav = prompt_wav_record
    else:
        prompt_wav = None
    prompt_name = os.path.basename(str(prompt_wav)).lower() if prompt_wav else ""
    if "tripti" in prompt_name:
        voice_profile = "tripti"
    elif "riya" in prompt_name:
        voice_profile = "riya"
    else:
        voice_profile = ""

    # Determine whether this is an Indic request (Tamil, Telugu, Hindi, etc.)
    use_indic = is_indic_request(tts_text, prompt_text or '', prompt_wav or '') and cosyvoice_indic is not None
    active_cosyvoice = cosyvoice_indic if use_indic else cosyvoice_en

    if use_indic:
        logging.info("🇮🇳 Routing to Dhee Pravega-TTS (Native Indic Speech Engine)")
        gr.Info("🇮🇳 Synthesizing with Dhee Pravega-TTS (Direct Native Script Engine)")
    else:
        logging.info("🎙️ Routing to CosyVoice 2 (Expressive English / Multilingual Engine)")

    default_data = np.zeros(active_cosyvoice.sample_rate, dtype=np.int16)

    if prompt_wav is not None:
        audio_info = torchaudio.info(prompt_wav)
        duration = audio_info.num_frames / audio_info.sample_rate
        if duration > 30.0:
            gr.Warning(f'Prompt audio is {duration:.1f} seconds long! Reference audio must be 30 seconds or shorter (5 to 15 seconds is ideal). Please trim your audio file and try again.')
            yield (active_cosyvoice.sample_rate, default_data)
            return
        if audio_info.sample_rate < prompt_sr:
            gr.Warning(f'Prompt audio sample rate {audio_info.sample_rate}Hz is below required {prompt_sr}Hz.')
            yield (active_cosyvoice.sample_rate, default_data)
            return

    # Sanitize formatting tags
    tts_text = re.sub(r'<br\s*/?>', ' ', tts_text, flags=re.IGNORECASE)
    tts_text = re.sub(r'</?(?:b|em)>', lambda m: '<strong>' if '/' not in m.group() else '</strong>', tts_text, flags=re.IGNORECASE)
    tts_text = _normalize_speech_event_tags(tts_text)
    tts_text = re.sub(r'<(?!/?(?:strong|laughter)\b)[^>]+>', ' ', tts_text)
    if '<strong>' in tts_text and '</strong>' not in tts_text:
        tts_text = tts_text + '</strong>'
    tts_text = re.sub(r'[ \t]+', ' ', tts_text).strip()

    if not use_indic:
        tts_text = _normalize_technical_and_letters(tts_text)

    _release_ollama_vram()

    if use_indic:
        # For Native Indic speech engine (Dhee Pravega-TTS), strip special event tokens/tags
        # that disrupt native phonetic sequence and can cause trailing phonetic artifacts
        tts_text = re.sub(r'\[(?:laughter|sigh|breath|whisper|cough)\]', ' ', tts_text, flags=re.IGNORECASE)
        tts_text = re.sub(r'</?(?:strong|b|em|laughter|sigh|breath)>', ' ', tts_text, flags=re.IGNORECASE)
        tts_text = re.sub(r'<[^>]+>', ' ', tts_text)
        tts_text = re.sub(r'[ \t]+', ' ', tts_text).strip()

    # Format instruction if provided
    formatted_instruct = instruct_text.strip() if instruct_text else ""
    if formatted_instruct != "":
        if '<|endofprompt|>' not in formatted_instruct:
            formatted_instruct = formatted_instruct + '<|endofprompt|>'
        if not formatted_instruct.startswith('You are a helpful assistant') and not formatted_instruct.startswith('<|'):
            formatted_instruct = 'You are a helpful assistant. ' + formatted_instruct

    audio_list = []

    if mode_checkbox_group == 'Pretrained Voice':
        if instruct_text != '' or prompt_wav is not None or prompt_text != '':
            gr.Info('In Pretrained Voice mode, prompt audio, prompt text, and instruction text are ignored.')
        if sft_dropdown == '':
            gr.Warning('No pretrained speakers available.')
            yield (active_cosyvoice.sample_rate, default_data)
            return
        logging.info('Processing pretrained voice inference request')
        set_all_random_seed(seed)
        for i in cosyvoice_en.inference_sft(tts_text, sft_dropdown, stream=stream, speed=infer_speed):
            speech = i['tts_speech'].numpy().flatten()
            audio_list.append(speech)
            if stream:
                yield (cosyvoice_en.sample_rate, speech)

    elif mode_checkbox_group == 'Cross-Lingual Clone':
        if instruct_text != '':
            gr.Info('In Cross-Lingual Clone mode, instruction text is ignored.')
        if prompt_wav is None:
            gr.Warning('Please provide prompt audio for Cross-Lingual Clone mode.')
            yield (active_cosyvoice.sample_rate, default_data)
            return
        logging.info('Processing cross-lingual voice clone request')
        set_all_random_seed(seed)
        for text_part in (_split_indic_text(tts_text) if use_indic else [tts_text]):
            for i in active_cosyvoice.inference_cross_lingual(text_part, prompt_wav, stream=stream, speed=infer_speed):
                speech = i['tts_speech'].numpy().flatten()
                audio_list.append(speech)
                if stream:
                    yield (active_cosyvoice.sample_rate, speech)

    elif mode_checkbox_group == '3s Rapid Voice Clone':
        if prompt_wav is None:
            gr.Warning('Prompt audio is missing. Please select a voice from the library or upload audio.')
            yield (active_cosyvoice.sample_rate, default_data)
            return
        set_all_random_seed(seed)
        # Rapid voice cloning must stay on the neutral zero-shot path.  Passing
        # an instruction here switches CosyVoice 2 to frontend_instruct2(),
        # which removes the LLM prompt speech tokens and can make the model
        # speak the style prompt or drift away from the reference speaker.
        if formatted_instruct != "":
            logging.info('Ignoring style instruction in 3s Rapid Voice Clone; preserving reference voice identity')
            gr.Info('Style instruction ignored in 3s Rapid Voice Clone to preserve the reference voice. Use Natural Language Instruction for styled speech.')
        if not prompt_text or prompt_text.strip() == '':
            gr.Warning('Prompt transcript is empty. You can type or edit the words spoken in the prompt audio.')
            yield (active_cosyvoice.sample_rate, default_data)
            return
        logging.info('Processing standard 3s zero-shot voice clone request')
        for text_part in (_split_indic_text(tts_text) if use_indic else [tts_text]):
            for i in active_cosyvoice.inference_zero_shot(text_part, prompt_text, prompt_wav, stream=stream, speed=infer_speed):
                speech = i['tts_speech'].numpy().flatten()
                audio_list.append(speech)
                if stream:
                    yield (active_cosyvoice.sample_rate, speech)

    else:  # Natural Language Instruction
        set_all_random_seed(seed)
        if use_indic:
            if prompt_wav is None:
                gr.Warning('Please select an emotional reference voice from the library (Nila, Swara, Mouni).')
                yield (active_cosyvoice.sample_rate, default_data)
                return
            for text_part in _split_indic_text(tts_text):
                for i in active_cosyvoice.inference_zero_shot(text_part, prompt_text, prompt_wav, stream=stream, speed=infer_speed):
                    speech = i['tts_speech'].numpy().flatten()
                    audio_list.append(speech)
                    if stream:
                        yield (active_cosyvoice.sample_rate, speech)
        else:
            if formatted_instruct == "":
                gr.Warning('Please enter an instruction prompt, select an emotion preset, or click ✨ AI Auto-Tag.')
                yield (active_cosyvoice.sample_rate, default_data)
                return
            if prompt_wav is None:
                default_prompt = os.path.join(ROOT_DIR, 'asset', 'zero_shot_prompt.wav')
                if os.path.exists(default_prompt):
                    prompt_wav = default_prompt
                else:
                    gr.Warning('Please upload prompt audio or select a voice from the library.')
                    yield (active_cosyvoice.sample_rate, default_data)
                    return
            if voice_profile in ("tripti", "riya"):
                # These library voices are being used for identity matching.
                # Instruction mode changes pitch/timbre enough to sound like a
                # different speaker, so preserve the exact reference voice.
                logging.info('Ignoring emotion instruction for strict %s voice matching', voice_profile)
                gr.Info(f'{voice_profile.title()} voice-match mode: emotion instruction ignored to preserve speaker identity.')
                for i in active_cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream, speed=infer_speed):
                    speech = i['tts_speech'].numpy().flatten()
                    audio_list.append(speech)
                    if stream:
                        yield (active_cosyvoice.sample_rate, speech)
            else:
                logging.info('Processing natural language instruction voice clone request')
                for i in active_cosyvoice.inference_instruct2(tts_text, formatted_instruct, prompt_wav, stream=stream, speed=infer_speed):
                    speech = i['tts_speech'].numpy().flatten()
                    audio_list.append(speech)
                    if stream:
                        yield (active_cosyvoice.sample_rate, speech)

    if not stream and len(audio_list) > 0:
        finalized = _finalize_audio(audio_list, active_cosyvoice.sample_rate, speed, voice_profile=voice_profile)
        output_rate = 44100 if voice_profile == "tripti" else active_cosyvoice.sample_rate
        yield (output_rate, _resample_int16(finalized, active_cosyvoice.sample_rate, output_rate))


def generate_seed():
    seed = random.randint(1, 100000000)
    return {
        "__type__": "update",
        "value": seed
    }


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


def main():
    with gr.Blocks(title="CosyVoice 2 & Dhee Pravega-TTS — Native Indic & Expressive Speech") as demo:
        gr.Markdown("### 🎙️ [CosyVoice 2 & Dhee Pravega-TTS](https://github.com/FunAudioLLM/CosyVoice) — Expressive Multilingual & Native Indic TTS")
        gr.Markdown("Supports direct native scripts for **தமிழ் (Tamil)**, **हिन्दी (Hindi)**, **తెలుగు (Telugu)**, Kannada, Malayalam, and Expressive **English** voice cloning.")

        with gr.Row():
            tts_text = gr.Textbox(
                label="Text to Synthesize (Supports English, தமிழ், हिन्दी, తెలుగు, etc. — Native Scripts Supported Directly)",
                lines=3,
                value="Welcome! Once upon a time, in a peaceful green forest, a little bird taught everyone the true value of kindness.",
                scale=4
            )
            with gr.Column(scale=1):
                auto_tag_btn = gr.Button("✨ AI Auto-Tag\n(Ollama)", variant="secondary", size="sm")

        with gr.Row():
            mode_checkbox_group = gr.Radio(choices=inference_mode_list, label='Inference Mode', value=inference_mode_list[0])
            instruction_text = gr.Text(label="Step-by-Step Instructions", value=instruct_dict[inference_mode_list[0]], scale=0.5)
            sft_dropdown = gr.Dropdown(choices=sft_spk, label='Pretrained Speaker (CosyVoice 2)', value=sft_spk[0], scale=0.25)
            stream = gr.Radio(choices=stream_mode_list, label='Streaming Mode', value=stream_mode_list[0][1])
            speed = gr.Number(value=1.0, label="Speaking Speed (Non-streaming only)", minimum=0.5, maximum=2.0, step=0.1)
            with gr.Column(scale=0.25):
                seed_button = gr.Button(value="\U0001F3B2 Randomize")
                seed = gr.Number(value=0, precision=0, minimum=0, maximum=2147483647, label="Inference Seed")

        saved_voices = get_saved_voices()
        saved_voice_names = ["(Custom Upload / Recording)"] + list(saved_voices.keys())

        with gr.Row():
            saved_voice_dropdown = gr.Dropdown(
                choices=saved_voice_names,
                value=saved_voice_names[0],
                label="🎙️ Cloned Voices Library (Select Tamil - Nila, Hindi - Swara, Telugu - Mouni, or English Voices to Auto-Load)",
                scale=0.75
            )
            refresh_voices_btn = gr.Button("🔄 Refresh Voices Library", scale=0.25)

        with gr.Row():
            prompt_wav_upload = gr.Audio(sources='upload', type='filepath', label='Upload Prompt Audio (WAV/MP3, >= 16kHz)')
            prompt_wav_record = gr.Audio(sources='microphone', type='filepath', label='Record Prompt Audio')
        prompt_text = gr.Textbox(
            label="Prompt Audio Transcript (What is spoken in the prompt audio)",
            lines=2,
            placeholder="Select a voice from the library (locked read-only) or choose Custom Upload to type...",
            value='',
            interactive=True
        )
        with gr.Row():
            emotion_preset = gr.Dropdown(
                choices=[
                    "Custom (Type below)",
                    "✨ Auto-Tag with Local Ollama (Word-Level Tags + Emotion)",
                    "✨ AI Auto-Tagged (Preset Frozen)",
                    "😊 Happy / Joyful",
                    "😢 Sad / Melancholic",
                    "😡 Angry / Furious",
                    "🤫 Soft / Gentle Storyteller Whisper",
                    "📢 Loud / Energetic",
                    "🎭 Sarcastic / Amused"
                ],
                label="Emotion Preset (Select to automatically fill instruction)",
                value="Custom (Type below)",
                interactive=True,
                scale=0.35
            )
            unlock_preset_btn = gr.Button("🔓 Unlock Preset", visible=False, scale=0.15, variant="secondary")
            instruct_text = gr.Textbox(
                label="Instruction / Emotion Prompt (or fine-grained tags like [laughter], [sigh], [breath] in text)",
                lines=1,
                placeholder="e.g. Speak with a warm, gentle, maternal storytelling tone, full of wonder and expressive emotion...",
                value='',
                interactive=True,
                scale=0.5
            )

        def on_auto_tag(text, current_mode):
            if not text or not text.strip():
                auto_tag_text_with_llm(text)
                return (
                    text,
                    gr.update(),
                    gr.update(value="Custom (Type below)", interactive=True),
                    gr.update(visible=False),
                    current_mode
                )
            tagged, instr = auto_tag_text_with_llm(text)
            new_mode = current_mode if current_mode != 'Pretrained Voice' else '3s Rapid Voice Clone'
            return (
                tagged,
                instr,
                gr.update(value="✨ AI Auto-Tagged (Preset Frozen)", interactive=False),
                gr.update(visible=True),
                new_mode
            )

        auto_tag_btn.click(
            fn=on_auto_tag,
            inputs=[tts_text, mode_checkbox_group],
            outputs=[tts_text, instruct_text, emotion_preset, unlock_preset_btn, mode_checkbox_group]
        )

        def on_unlock_preset():
            return gr.update(value="Custom (Type below)", interactive=True), gr.update(visible=False)

        unlock_preset_btn.click(
            fn=on_unlock_preset,
            inputs=[],
            outputs=[emotion_preset, unlock_preset_btn]
        )

        def select_voice(choice, current_mode):
            if not choice or choice.startswith("(Custom"):
                return None, None, gr.update(value="", interactive=True, label="Prompt Audio Transcript (What is spoken in the prompt audio)"), current_mode
            voices = get_saved_voices()
            if choice in voices:
                v = voices[choice]
                new_mode = current_mode
                if current_mode == 'Pretrained Voice':
                    new_mode = '3s Rapid Voice Clone'
                return v["audio_path"], None, gr.update(value=v["transcript"], interactive=False, label=f"Prompt Audio Transcript (🔒 Locked / Non-Editable — {choice})"), new_mode
            return None, None, gr.update(value="", interactive=True, label="Prompt Audio Transcript (What is spoken in the prompt audio)"), current_mode

        def refresh_voices_list():
            voices = get_saved_voices()
            names = ["(Custom Upload / Recording)"] + list(voices.keys())
            return gr.update(choices=names, value=names[0])

        saved_voice_dropdown.change(
            fn=select_voice,
            inputs=[saved_voice_dropdown, mode_checkbox_group],
            outputs=[prompt_wav_upload, prompt_wav_record, prompt_text, mode_checkbox_group]
        )
        refresh_voices_btn.click(
            fn=refresh_voices_list,
            inputs=[],
            outputs=[saved_voice_dropdown]
        )

        preset_map = {
            "Custom (Type below)": "",
            "😊 Happy / Joyful": "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
            "😢 Sad / Melancholic": "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>",
            "😡 Angry / Furious": "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>",
            "🤫 Soft / Gentle Storyteller Whisper": "You are a helpful assistant. Please say a sentence in a very soft voice.<|endofprompt|>",
            "📢 Loud / Energetic": "You are a helpful assistant. Please say a sentence as loudly as possible.<|endofprompt|>",
            "🎭 Sarcastic / Amused": "You are a helpful assistant. Please speak with amusement and laughter.<|endofprompt|>"
        }
        def on_preset_change(choice, text, current_mode):
            new_mode = current_mode if current_mode != 'Pretrained Voice' else '3s Rapid Voice Clone'
            if choice == "✨ Auto-Tag with Local Ollama (Word-Level Tags + Emotion)":
                return on_auto_tag(text, current_mode)
            elif choice == "✨ AI Auto-Tagged (Preset Frozen)":
                return text, gr.update(), gr.update(), gr.update(visible=True), current_mode
            elif choice == "Custom (Type below)":
                return text, "", gr.update(value=choice, interactive=True), gr.update(visible=False), current_mode
            else:
                instr = preset_map.get(choice, "")
                return text, instr, gr.update(value=choice, interactive=True), gr.update(visible=False), new_mode

        emotion_preset.change(
            fn=on_preset_change,
            inputs=[emotion_preset, tts_text, mode_checkbox_group],
            outputs=[tts_text, instruct_text, emotion_preset, unlock_preset_btn, mode_checkbox_group]
        )

        generate_button = gr.Button("Generate Audio", variant="primary")
        audio_output = gr.Audio(label="Synthesized Audio Output", autoplay=True)

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        generate_button.click(
            generate_audio,
            inputs=[tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                    seed, stream, speed],
            outputs=[audio_output]
        )
        mode_checkbox_group.change(fn=change_instruction, inputs=[mode_checkbox_group], outputs=[instruction_text])
    demo.queue(max_size=20, default_concurrency_limit=1)
    demo.launch(server_name='0.0.0.0', server_port=args.port, show_error=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=50000)
    parser.add_argument('--model_dir', type=str, default='pretrained_models/CosyVoice2-0.5B')
    parser.add_argument('--indic_model_dir', type=str, default='pretrained_models/dhee-pravega-tts')
    args = parser.parse_args()

    logging.info(f"Loading CosyVoice 2 from {args.model_dir}...")
    cosyvoice_en = AutoModel(model_dir=args.model_dir)

    logging.info(f"Loading Dhee Pravega-TTS from {args.indic_model_dir}...")
    try:
        cosyvoice_indic = AutoModel(model_dir=args.indic_model_dir)
        logging.info("✅ Successfully loaded Dhee Pravega-TTS (Native Indic Speech Engine)")
    except Exception as e:
        logging.warning(f"Could not load Indic model: {e}")
        cosyvoice_indic = None

    sft_spk = cosyvoice_en.list_available_spks()
    if len(sft_spk) == 0:
        sft_spk = ['']

    main()
