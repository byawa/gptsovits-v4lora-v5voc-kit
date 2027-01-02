"""Generic multi-character GPT-SoVITS HTTP API + single-page Web UI.

Automatically discovers character configs from `./characters/*.yaml` (ignoring
`example.yaml`), keeps only one character's GPT/LoRA weights resident in VRAM
at a time while reusing the v4 base config and v5 48 kHz vocoder (safe for 8 GB GPUs).

Endpoints:
  GET  /                        Multi-character single-page web UI
  GET  /health                  Health, active character, VRAM & readiness probe
  GET  /characters              List discovered characters
  GET  /emotions?character=...  List emotion presets for a character
  GET  /translate/defaults      Optional OpenAI-compatible presets & env status
  GET  /translate/models        Proxy GET {base_url}/models
  POST /translate               Optional LLM rewriting/translation using local style card
  POST /tts                     Synthesize speech -> wav/mp3/ogg stream + metadata headers
  POST /v1/audio/speech         OpenAI-compatible TTS endpoint (wav/mp3/ogg, voice=char[:emotion])
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
CHARACTERS_DIR = Path(os.environ.get("TTS_CHARACTERS_DIR", str(REPO_ROOT / "characters")))
OUTPUTS_ROOT = Path(os.environ.get("TTS_OUTPUTS_DIR", str(REPO_ROOT / "outputs")))
GSV_ROOT = Path(os.environ.get("GSV_ROOT", str(REPO_ROOT / "GPT-SoVITS")))
V4_BASE_WEIGHTS = Path(
    os.environ.get(
        "TTS_V4_BASE",
        str(GSV_ROOT / "GPT_SoVITS" / "pretrained_models" / "gsv-v4-pretrained" / "s2Gv4.pth"),
    )
)
V5_VOCODER_WEIGHTS = Path(
    os.environ.get(
        "TTS_V5_VOCODER",
        str(GSV_ROOT / "GPT_SoVITS" / "pretrained_models" / "gsv-v5-pretrained" / "vocoder.pth"),
    )
)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("CUDAGraph", "0")

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import httpx
import numpy as np
import soundfile as sf
import torch
import yaml
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from infer_v4lora_v5voc import V4LoRAV5VocoderTTS

SERVER_HOST = os.environ.get("TTS_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("TTS_PORT", "9880"))
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"

# Generic local OpenAI-compatible presets (no keys, no private endpoints)
TRANSLATE_PRESETS = [
    {
        "id": "lmstudio",
        "label": "LM Studio (Local)",
        "base_url": "http://127.0.0.1:1234/v1",
        "model": "",
        "note": "Default LM Studio OpenAI-compatible endpoint",
    },
    {
        "id": "ollama",
        "label": "Ollama (Local)",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "",
        "note": "Default Ollama OpenAI-compatible endpoint",
    },
]

_characters: Dict[str, Dict[str, Any]] = {}
_default_character_id: Optional[str] = None
_active_character_id: Optional[str] = None
_engine: Optional[V4LoRAV5VocoderTTS] = None
_infer_lock = threading.Lock()
_browser_opened = False
_browser_lock = threading.Lock()


SUPPORTED_AUDIO_FORMATS: Dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
}

OPENAI_BUILTIN_VOICES = frozenset({
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
})

OPENAI_PLACEHOLDER_MODELS = ("tts-1", "tts-1-hd", "gpt-4o-mini-tts")


class TTSRequest(BaseModel):
    character: Optional[str] = Field(None, description="Character ID from GET /characters")
    text: str = Field(..., min_length=1, description="Target text to synthesize")
    emotion: Optional[str] = Field(None, description="Emotion preset name")
    seed: Optional[int] = Field(None, ge=0, le=2147483647, description="Optional random seed")
    response_format: str = Field("wav", description="Output audio format: wav | mp3 | ogg")
    speed: Optional[float] = Field(1.0, ge=0.25, le=4.0, description="Speech speed multiplier")
    save_file: bool = Field(True, description="Whether to persist audio under outputs/{character}_tts/")
    stream: bool = Field(False, description="Whether to stream sentence-by-sentence audio chunks")
    override_ref_audio_b64: Optional[str] = Field(None, description="Optional base64 temporary reference audio")
    override_ref_filename: Optional[str] = Field(None, description="Optional filename hint for temp ref audio")
    override_prompt_text: Optional[str] = Field(None, description="Optional prompt text for temp ref audio")


class OpenAISpeechRequest(BaseModel):
    model: Optional[str] = Field(None, description="Compatibility placeholder")
    input: str = Field(..., min_length=1, description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice spec: 'character' or 'character:emotion'")
    response_format: str = Field("wav", description="Output audio format: wav | mp3 | ogg")
    speed: Optional[float] = Field(1.0, ge=0.25, le=4.0, description="Optional speech speed multiplier")
    stream: bool = Field(False, description="Whether to stream sentence-by-sentence audio chunks")


class TranslateRequest(BaseModel):
    character: Optional[str] = Field(None, description="Target character ID")
    zh_text: str = Field(..., min_length=1, description="Source dialogue line to translate or Japanese draft to polish")
    emotion: Optional[str] = Field(None, description="Target emotion preset")
    do_translate: Optional[bool] = Field(None, description="Whether to translate source text into Japanese")
    do_polish: Optional[bool] = Field(None, description="Whether to polish using character style card & emotion")
    base_url: Optional[str] = Field(None, description="OpenAI-compatible base URL")
    api_key: Optional[str] = Field(None, description="Optional API key (falls back to env var)")
    model: Optional[str] = Field(None, description="Model name (falls back to env var)")


def _resolve_path(raw: str | Path) -> Path:
    p = Path(str(raw))
    return p if p.is_absolute() else (REPO_ROOT / p)


def _load_characters() -> Dict[str, Dict[str, Any]]:
    registry: Dict[str, Dict[str, Any]] = {}
    if not CHARACTERS_DIR.is_dir():
        return registry

    for yaml_path in sorted(CHARACTERS_DIR.glob("*.yaml")):
        if yaml_path.stem.lower() == "example":
            continue
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        cid = str(raw.get("id") or yaml_path.stem).strip()
        if not cid:
            continue

        weights = raw.get("weights") or {}
        gpt_path = _resolve_path(weights.get("gpt", "")) if weights.get("gpt") else None
        lora_path = _resolve_path(weights.get("v4_lora", "")) if weights.get("v4_lora") else None
        style_card_path = _resolve_path(raw["style_card"]) if raw.get("style_card") else None

        emotions: Dict[str, Dict[str, str]] = {}
        for emo_name, emo_cfg in (raw.get("emotions") or {}).items():
            if not isinstance(emo_cfg, dict):
                continue
            ref_path = _resolve_path(emo_cfg.get("ref_wav", "")) if emo_cfg.get("ref_wav") else None
            emotions[str(emo_name)] = {
                "label": str(emo_cfg.get("label") or emo_name),
                "ref_wav": str(ref_path) if ref_path else "",
                "prompt_text": str(emo_cfg.get("prompt_text") or ""),
                "hint": str(emo_cfg.get("hint") or ""),
            }

        default_emotion = str(raw.get("default_emotion") or (next(iter(emotions.keys()), "calm")))
        if default_emotion not in emotions and emotions:
            default_emotion = next(iter(emotions.keys()))

        weights_ok = bool(gpt_path and gpt_path.is_file() and lora_path and lora_path.is_file())
        registry[cid] = {
            "id": cid,
            "display_name": str(raw.get("display_name") or cid),
            "description": str(raw.get("description") or ""),
            "language": str(raw.get("language") or "ja"),
            "default_emotion": default_emotion,
            "default_text": str(raw.get("default_text") or ""),
            "zh_placeholder": str(raw.get("zh_placeholder") or "Enter source text to translate (optional)"),
            "gpt_path": str(gpt_path) if gpt_path else "",
            "lora_path": str(lora_path) if lora_path else "",
            "style_card_path": str(style_card_path) if style_card_path else "",
            "style_fallback": str(raw.get("style_fallback") or ""),
            "emotions": emotions,
            "weights_ok": weights_ok,
            "output_dir": str(OUTPUTS_ROOT / f"{cid}_tts"),
        }
    return registry


def _validate_audio_format(raw_fmt: Optional[str]) -> str:
    fmt = (raw_fmt or "wav").strip().lower()
    if fmt not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{fmt}'. Supported: {list(SUPPORTED_AUDIO_FORMATS.keys())}",
        )
    return fmt


def _parse_voice(voice: Optional[str]) -> tuple[Dict[str, Any], str, Optional[str]]:
    raw = (voice or "").strip()
    if not raw:
        char_cfg = _get_character(None)
        emo = char_cfg["default_emotion"]
        fallback = f"{char_cfg['id']}:{emo}"
        print(f"[TTS API] voice omitted -> fallback to {fallback}", flush=True)
        return char_cfg, emo, fallback
    if ":" not in raw and raw not in _characters and raw.lower() in OPENAI_BUILTIN_VOICES:
        char_cfg = _get_character(None)
        emo = char_cfg["default_emotion"]
        fallback = f"{char_cfg['id']}:{emo}"
        print(f"[TTS API] OpenAI built-in voice '{raw}' -> fallback to {fallback}", flush=True)
        return char_cfg, emo, fallback
    if ":" in raw:
        cid, emo = raw.split(":", 1)
        char_cfg = _get_character(cid.strip())
        emotion = emo.strip() or char_cfg["default_emotion"]
    else:
        char_cfg = _get_character(raw)
        emotion = char_cfg["default_emotion"]
    if emotion not in char_cfg["emotions"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown emotion '{emotion}' for '{char_cfg['id']}'. Available: {list(char_cfg['emotions'].keys())}",
        )
    return char_cfg, emotion, None


def _encode_audio(wav_bytes: bytes, fmt: str) -> bytes:
    if fmt == "wav":
        return wav_bytes

    sf_err: Optional[Exception] = None
    sf_fmt = fmt.upper()
    try:
        if sf.check_format(sf_fmt):
            data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            buf = io.BytesIO()
            sf.write(buf, data, sr, format=sf_fmt)
            return buf.getvalue()
    except Exception as exc:
        sf_err = exc

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        codec_args = ["-c:a", "libmp3lame", "-q:a", "2"] if fmt == "mp3" else ["-c:a", "libvorbis", "-q:a", "5"]
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *codec_args, "-f", fmt, "pipe:1"],
                input=wav_bytes,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
            stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode '{fmt}': {stderr_msg}")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"ffmpeg invocation failed for '{fmt}': {exc}") from exc

    hint = f"soundfile error: {sf_err}" if sf_err else f"soundfile lacks {sf_fmt} support"
    raise RuntimeError(
        f"Missing encoder for audio format '{fmt}' ({hint}, and 'ffmpeg' was not found in PATH). "
        "Install ffmpeg or use response_format='wav'."
    )


def _detect_source_mode(text: str) -> str:
    """Detect whether input is Japanese (polish mode) or Chinese/other (translation mode)."""
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text):
        return "polish_ja"
    return "translate_zh"


def _has_style_card(char_cfg: Dict[str, Any]) -> bool:
    sc_path = char_cfg.get("style_card_path") or ""
    return bool(sc_path and Path(sc_path).is_file())


def _resolve_translate_flags(
    char_cfg: Dict[str, Any],
    source_text: str,
    do_translate: Optional[bool],
    do_polish: Optional[bool],
) -> tuple[bool, bool, str]:
    has_card = _has_style_card(char_cfg)
    if do_translate is None and do_polish is None:
        auto = _detect_source_mode(source_text)
        if auto == "polish_ja":
            t_flag, p_flag = False, has_card
        else:
            t_flag, p_flag = True, has_card
    else:
        t_flag = bool(do_translate) if do_translate is not None else False
        p_flag = bool(do_polish) if do_polish is not None else False

    if not t_flag and not p_flag:
        raise HTTPException(status_code=400, detail="Enable at least one of do_translate or do_polish.")
    if p_flag and not has_card:
        raise HTTPException(
            status_code=400,
            detail=f"Character '{char_cfg['id']}' has no style_card.md mounted; do_polish requires a style card.",
        )

    if t_flag and p_flag:
        mode = "translate_and_polish"
    elif t_flag:
        mode = "translate_only"
    else:
        mode = "polish_only"
    return t_flag, p_flag, mode


def _build_translate_prompt(
    char_cfg: Dict[str, Any],
    source_text: str,
    emotion: str,
    mode: Optional[str] = None,
) -> tuple[str, str, str]:
    if mode is None:
        _, _, mode = _resolve_translate_flags(char_cfg, source_text, None, None)

    emo_info = char_cfg["emotions"].get(emotion) or {}
    emotion_hint = emo_info.get("hint") or f"Target emotion: {emotion}. Preserve natural spoken delivery."

    if mode == "translate_only":
        system_prompt = (
            "You are a spoken Japanese voice-acting translator.\n"
            "Translate the user's line into natural spoken Japanese suitable for **TTS voice synthesis**.\n\n"
            "## Translation Constraints (translate only, no character style card applied)\n"
            "1. Keep the original meaning accurate and break overly long written clauses into breathable phrases.\n"
            "2. Do NOT output stage directions or action cues (e.g. `(laughs)`, `*sigh*`, `[whisper]`).\n"
            "3. Output ONLY the final Japanese dialogue line with no explanations, romaji, or Markdown fences."
        )
        user_prompt = f"Translate naturally into spoken Japanese:\n{source_text}"
        return mode, system_prompt, user_prompt

    style_card = _load_style_card(char_cfg)
    if mode == "polish_only":
        task_desc = (
            "The user provided a **Japanese draft**. Perform **voice-acting Japanese polishing**:\n"
            "- Keep the original meaning intact.\n"
            "- Align catchphrases, sentence endings, and register with the style card and target emotion.\n"
            "- Naturally insert `、`, `……`, `っ`, or `ー` for spoken breath and pacing."
        )
        user_prompt = f"Polish this Japanese draft for '{char_cfg['display_name']}' voice acting (emotion: {emotion}):\n{source_text}"
    else:
        task_desc = (
            "Perform **translation + character voice-acting polishing** in one step:\n"
            "- Preserve meaning and subtext using natural spoken Japanese matching the style card and emotion.\n"
            "- Naturally insert `、`, `……`, `っ`, or `ー` for spoken breath and pacing."
        )
        user_prompt = f"Translate and polish for '{char_cfg['display_name']}' voice acting in Japanese (emotion: {emotion}):\n{source_text}"

    system_prompt = (
        f"You are a voice-acting dialogue director for '{char_cfg['display_name']}'.\n"
        "The output is for **Japanese spoken TTS**, NOT silent literary reading. Follow the style card strictly:\n\n"
        f"{style_card}\n\n"
        "## Mode & Emotion\n"
        f"{task_desc}\n"
        f"- Target emotion preset: `{emotion}`\n"
        f"- Delivery hint: {emotion_hint}\n\n"
        "## Voice-Acting Constraints\n"
        "1. Break overly long written clauses into breathable spoken phrases using `、` and `……`.\n"
        "2. Do NOT output stage directions or action cues (e.g. `(laughs)`, `*sigh*`, `[whisper]`).\n"
        "3. Output ONLY the final Japanese dialogue line with no explanations, romaji, or Markdown fences."
    )
    return mode, system_prompt, user_prompt


def normalize_tts_text(text: str) -> str:
    """Normalize half-width punctuation, stray whitespace, and accidental stage directions before TTS."""
    src = text.replace("\r\n", "\n").replace("\r", "\n")
    src = re.sub(r"[*＊][^*＊\n]{1,30}[*＊]", "", src)
    src = re.sub(
        r"[（(](?:[^（）()\n]{0,12}(?:笑|微笑|轻笑|苦笑|叹气|叹息|喘气|小声|低声|大喊|吸气|停顿|沉默|哭|怒|脸红|sigh|laugh|chuckle|gasp|whisper|pause|smile|cry|cough)[^（）()\n]{0,12})[）)]",
        "",
        src,
        flags=re.IGNORECASE,
    )
    src = re.sub(r"【[^】\n]{1,16}】", "", src)
    src = re.sub(r"\.{3,}", "……", src)
    src = re.sub(r"…{3,}", "……", src)
    src = re.sub(r"(?<!…)…(?!…)", "……", src)
    src = re.sub(r"。{2,}", "。", src)
    src = src.replace("?!", "？！").replace("!?", "！？")
    src = src.replace("?", "？").replace("!", "！")
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in src.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def _effective_char_count(text: str) -> int:
    cleaned = re.sub(r"[\s。、．，！？!?「」『』（）()…―—ー・\.,:;\"'~〜～]+", "", text)
    return len(cleaned)


def split_japanese_sentences(text: str, min_chars: int = 10, max_chars: int = 90) -> List[str]:
    """Split Japanese dialogue naturally while keeping quotes intact and merging tiny fragments."""
    src = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not src:
        return []

    open_to_close = {"「": "」", "『": "』", "（": "）", "(": ")"}
    close_chars = set(open_to_close.values())
    hard_ends = set("。！？!?\n")

    raw_chunks: List[str] = []
    buf: List[str] = []
    quote_stack: List[str] = []
    n = len(src)
    i = 0

    while i < n:
        ch = src[i]
        buf.append(ch)
        if ch in open_to_close:
            quote_stack.append(open_to_close[ch])
        elif quote_stack and ch == quote_stack[-1]:
            quote_stack.pop()

        is_boundary = False
        if ch == "\n":
            is_boundary = True
        elif ch in "。！？!?" and not quote_stack:
            while i + 1 < n and src[i + 1] in "。！？!?…‥」』）》）":
                i += 1
                nxt = src[i]
                buf.append(nxt)
                if quote_stack and nxt == quote_stack[-1]:
                    quote_stack.pop()
            is_boundary = True
        elif ch in "。！？!?" and quote_stack:
            if _effective_char_count("".join(buf)) >= max_chars:
                while i + 1 < n and src[i + 1] in "。！？!?…‥":
                    i += 1
                    buf.append(src[i])
                is_boundary = True
        elif ch in close_chars and not quote_stack:
            prev_ch = src[i - 1] if i > 0 else ""
            if prev_ch in hard_ends or prev_ch in "…‥":
                is_boundary = True

        if is_boundary:
            seg = "".join(buf).strip()
            if seg and _effective_char_count(seg) > 0:
                raw_chunks.append(seg)
            elif seg and raw_chunks:
                raw_chunks[-1] += seg
            buf = []
        i += 1

    tail = "".join(buf).strip()
    if tail:
        if _effective_char_count(tail) > 0 or not raw_chunks:
            raw_chunks.append(tail)
        else:
            raw_chunks[-1] += tail

    if len(raw_chunks) <= 1:
        return raw_chunks

    merged: List[str] = []
    for seg in raw_chunks:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        if prev.endswith("\n"):
            merged.append(seg)
            continue
        prev_eff = _effective_char_count(prev)
        cur_eff = _effective_char_count(seg)
        if prev_eff < min_chars and (prev_eff + cur_eff <= max_chars):
            merged[-1] = prev + seg
        elif cur_eff < min_chars and (prev_eff + cur_eff <= max_chars):
            merged[-1] = prev + seg
        else:
            merged.append(seg)

    if (
        len(merged) >= 2
        and not merged[-2].endswith("\n")
        and _effective_char_count(merged[-1]) < min_chars
    ):
        merged[-2] = merged[-2] + merged[-1]
        merged.pop()

    return [m.rstrip("\n") if not m.endswith("\n") else m for m in merged]


def _calc_dynamic_pause(prev_chunk: str, next_chunk: Optional[str], rng: random.Random) -> float:
    """Compute natural non-uniform inter-sentence pause based on ending punctuation & continuity."""
    if next_chunk is None:
        return 0.0

    raw = prev_chunk.rstrip()
    has_newline = prev_chunk.endswith("\n")
    stripped = raw.rstrip("」』）》）\"'”’ ")
    nxt = next_chunk.lstrip("「『（(“\" ")

    if has_newline or stripped.endswith(("……", "…", "‥")):
        base, lo, hi = 0.65, 0.58, 0.72
    elif stripped.endswith(("！", "？", "!", "?")):
        base, lo, hi = 0.50, 0.45, 0.55
    elif stripped.endswith(("、", "，")) or (
        nxt.startswith(("ええ", "うん", "いい", "そう", "でも", "だけど", "それに", "だって"))
        and _effective_char_count(prev_chunk) <= 14
    ):
        base, lo, hi = 0.24, 0.20, 0.28
    elif stripped.endswith("。"):
        base, lo, hi = 0.43, 0.38, 0.48
    else:
        base, lo, hi = 0.24, 0.20, 0.28

    jitter = rng.uniform(-0.04, 0.04)
    return round(max(lo, min(hi, base + jitter)), 3)


def _build_streaming_wav_header(sr: int = 48000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Build a standard PCM WAV header with 0xFFFFFFFF length markers for live streaming."""
    byte_rate = sr * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    unknown_size = 0xFFFFFFFF
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        unknown_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sr,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        unknown_size,
    )


def _smooth_pcm_chunk(
    audio_f32: np.ndarray,
    sr: int,
    fade_ms: float = 12.0,
    trailing_pause_s: float = 0.0,
) -> np.ndarray:
    """Remove DC offset, apply cosine fade-in/out to prevent clicks, and add optional pause."""
    if audio_f32.ndim > 1:
        audio_f32 = audio_f32.mean(axis=1)
    out = audio_f32.astype(np.float32, copy=True)
    if out.size == 0:
        return out

    out = out - float(np.mean(out))
    fade_samples = min(int(round(sr * (fade_ms / 1000.0))), out.size // 2)
    if fade_samples > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32))
        out[:fade_samples] *= ramp
        out[-fade_samples:] *= ramp[::-1]

    out = np.clip(out, -1.0, 1.0)
    if trailing_pause_s > 0.0:
        pad = np.zeros(int(round(sr * trailing_pause_s)), dtype=np.float32)
        out = np.concatenate([out, pad])
    return out


def _encode_pcm_stream_chunk(audio_f32: np.ndarray, sr: int, fmt: str) -> bytes:
    """Encode a single smoothed float32 mono chunk for streaming output."""
    if fmt == "wav":
        pcm16 = np.clip(audio_f32 * 32767.0, -32768.0, 32767.0).astype("<i2")
        return pcm16.tobytes()

    wav_buf = io.BytesIO()
    sf.write(wav_buf, audio_f32, sr, format="WAV", subtype="PCM_16")
    return _encode_audio(wav_buf.getvalue(), fmt)


def _get_character(cid: Optional[str]) -> Dict[str, Any]:
    target = (cid or _default_character_id or "").strip()
    if not target or target not in _characters:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown character '{target}'. Available: {list(_characters.keys())}",
        )
    return _characters[target]


def _env_translate_defaults() -> tuple[str, str, str]:
    base_url = (os.environ.get("TRANSLATE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").strip()
    api_key = (os.environ.get("TRANSLATE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    model = (os.environ.get("TRANSLATE_MODEL") or os.environ.get("OPENAI_MODEL") or "").strip()
    return base_url, api_key, model


def _load_style_card(char_cfg: Dict[str, Any]) -> str:
    sc_path = char_cfg.get("style_card_path") or ""
    if sc_path and Path(sc_path).is_file():
        return Path(sc_path).read_text(encoding="utf-8").strip()
    return char_cfg.get("style_fallback") or (
        "Preserve the character's speaking register and output only the final Japanese line."
    )


def _clean_translated_japanese(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    for left, right in (("「", "」"), ("『", "』"), ('"', '"'), ("“", "”")):
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[1:-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = " ".join(lines) if len(lines) <= 2 else lines[0]
    return text.strip()


def _normalize_base_url(url: str) -> str:
    u = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u


def _open_browser_when_ready():
    global _browser_opened
    with _browser_lock:
        if _browser_opened:
            return
    for _ in range(90):
        try:
            with httpx.Client(timeout=2.0) as client:
                res = client.get(f"{SERVER_URL}/health")
                if res.status_code == 200 and res.json().get("status") == "ok":
                    with _browser_lock:
                        if not _browser_opened:
                            _browser_opened = True
                            webbrowser.open(SERVER_URL)
                    return
        except Exception:
            pass
        time.sleep(0.3)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _characters, _default_character_id, _active_character_id, _engine
    _characters = _load_characters()
    available = [cid for cid, c in _characters.items() if c["weights_ok"]]
    if not available:
        raise RuntimeError(
            f"No valid character YAML with existing weights found in {CHARACTERS_DIR}. "
            "Copy characters/example.yaml to characters/<id>.yaml and fill in local paths."
        )

    env_default = os.environ.get("TTS_DEFAULT_CHARACTER", "").strip()
    _default_character_id = env_default if env_default in available else available[0]
    init_char = _characters[_default_character_id]
    Path(init_char["output_dir"]).mkdir(parents=True, exist_ok=True)

    voc_path = V5_VOCODER_WEIGHTS if V5_VOCODER_WEIGHTS.is_file() else None
    t0 = time.perf_counter()
    print(f"[TTS API] Loading default character '{_default_character_id}'...", flush=True)
    _engine = V4LoRAV5VocoderTTS(
        gsv_root=GSV_ROOT,
        gpt_weights_path=init_char["gpt_path"],
        v4_base_path=V4_BASE_WEIGHTS,
        v4_lora_path=init_char["lora_path"],
        v5_vocoder_path=voc_path,
    )
    _active_character_id = _default_character_id
    print(f"[TTS API] Ready in {time.perf_counter() - t0:.2f}s at {SERVER_URL}", flush=True)

    if os.environ.get("TTS_AUTO_OPEN_BROWSER", "0").strip().lower() in ("1", "true", "yes", "on"):
        threading.Thread(target=_open_browser_when_ready, daemon=True).start()

    try:
        yield
    finally:
        _engine = None
        _active_character_id = None


app = FastAPI(title="Multi-Character GPT-SoVITS TTS API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Character",
        "X-Format",
        "X-Stream",
        "X-Chunk-Count",
        "X-Voice-Fallback",
        "X-Saved",
        "X-Saved-Path",
        "X-Elapsed-Seconds",
        "X-Duration-Seconds",
        "X-Sample-Rate",
        "X-Emotion",
        "X-Seed",
        "X-Hit-Tier",
        "X-Retries",
        "X-Output-Gain-Db",
        "X-Peak",
        "X-Max-Silence-Sec",
    ],
)


def _materialize_override_ref(
    b64_data: str, filename_hint: Optional[str] = None
) -> tuple[tempfile.TemporaryDirectory, str]:
    raw_b64 = b64_data.strip()
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid override_ref_audio_b64: {exc}") from exc
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="override_ref_audio_b64 decoded to empty audio")

    allowed_exts = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    ext = Path(filename_hint or "override.wav").suffix.lower()
    if ext not in allowed_exts:
        ext = ".wav"

    tmpdir = tempfile.TemporaryDirectory(prefix="tts_ref_override_")
    ref_path = Path(tmpdir.name) / f"ref_override{ext}"
    ref_path.write_bytes(audio_bytes)
    return tmpdir, str(ref_path)


def _run_synthesis(
    char_cfg: Dict[str, Any],
    text: str,
    emotion: str,
    seed: int,
    save_file: bool,
    response_format: str = "wav",
    speed_factor: float = 1.0,
    override_ref_wav: Optional[str] = None,
    override_prompt_text: Optional[str] = None,
) -> tuple[bytes, dict, str, str]:
    global _active_character_id
    if _engine is None:
        raise RuntimeError("TTS engine is not initialized")

    cid = char_cfg["id"]
    preset = char_cfg["emotions"][emotion]
    ref_wav = override_ref_wav or preset["ref_wav"]
    prompt_text = override_prompt_text if override_ref_wav is not None else preset["prompt_text"]
    if not ref_wav or not Path(ref_wav).is_file():
        raise FileNotFoundError(f"Reference WAV missing for {cid}/{emotion}: {ref_wav}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = response_format
    filename = f"{ts}_{cid}_{emotion}_{seed}.{ext}"
    out_dir = Path(char_cfg["output_dir"])
    lang = char_cfg["language"]

    with _infer_lock:
        if _active_character_id != cid:
            _engine.switch_character(char_cfg["gpt_path"], char_cfg["lora_path"])
            _active_character_id = cid

        with tempfile.TemporaryDirectory(prefix=f"{cid}_tts_") as tmpdir:
            tmp_wav = Path(tmpdir) / f"{ts}_{cid}_{emotion}_{seed}.wav"
            meta = _engine.synthesize(
                text=text,
                ref_wav=ref_wav,
                prompt_text=prompt_text,
                out_path=tmp_wav,
                text_lang=lang,
                prompt_lang=lang,
                seed=seed,
                speed_factor=speed_factor,
                peak_limiter=True,
            )
            wav_bytes = tmp_wav.read_bytes()

        audio_bytes = _encode_audio(wav_bytes, response_format)
        saved_path_str = ""
        if save_file:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / filename
            counter = 1
            while out_path.exists():
                filename = f"{ts}_{cid}_{emotion}_{seed}_{counter}.{ext}"
                out_path = out_dir / filename
                counter += 1
            out_path.write_bytes(audio_bytes)
            saved_path_str = str(out_path)

    return audio_bytes, meta, saved_path_str, filename


def _build_audio_response(
    audio_bytes: bytes,
    meta: dict,
    char_id: str,
    emotion: str,
    response_format: str,
    saved: bool,
    saved_path: str,
    filename: str,
    voice_fallback: Optional[str] = None,
) -> Response:
    encoded_saved_path = quote(saved_path, safe=":/\\-_.") if saved_path else ""
    encoded_filename = quote(filename, safe="-_.")
    headers = {
        "X-Character": char_id,
        "X-Format": response_format,
        "X-Saved": "true" if saved else "false",
        "X-Saved-Path": encoded_saved_path,
        "X-Elapsed-Seconds": str(meta["total_elapsed_s"]),
        "X-Duration-Seconds": str(meta["final_dur_s"]),
        "X-Sample-Rate": str(meta["sr"]),
        "X-Emotion": emotion,
        "X-Seed": str(meta["hit_seed"]),
        "X-Hit-Tier": str(meta["hit_tier"]),
        "X-Retries": str(meta["retries"]),
        "X-Output-Gain-Db": str(meta["output_gain_db"]),
        "X-Peak": str(meta["peak"]),
        "X-Max-Silence-Sec": str(meta["max_silence_sec"]),
        "Content-Disposition": f'inline; filename="{filename}"; filename*=UTF-8\'\'{encoded_filename}',
        "Cache-Control": "no-store",
    }
    if voice_fallback:
        headers["X-Voice-Fallback"] = voice_fallback
    return Response(content=audio_bytes, media_type=SUPPORTED_AUDIO_FORMATS[response_format], headers=headers)


@app.get("/health")
async def health():
    vram_alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    vram_res = round(torch.cuda.memory_reserved() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return {
        "status": "ok" if _engine is not None else "loading",
        "vocoder_status": _engine.vocoder_load_status if _engine is not None else None,
        "active_character": _active_character_id,
        "default_character": _default_character_id,
        "characters": [cid for cid, c in _characters.items() if c["weights_ok"]],
        "vram_alloc_mib": vram_alloc,
        "vram_reserved_mib": vram_res,
    }


@app.get("/v1/models")
async def list_openai_models():
    created_ts = int(time.time())
    data: List[Dict[str, Any]] = [
        {"id": mid, "object": "model", "created": created_ts, "owned_by": "openai-compat"}
        for mid in OPENAI_PLACEHOLDER_MODELS
    ]
    for cid, c in _characters.items():
        if c["weights_ok"]:
            data.append({"id": cid, "object": "model", "created": created_ts, "owned_by": "local-tts"})
    return {"object": "list", "data": data}


@app.get("/characters")
async def list_characters():
    items: List[Dict[str, Any]] = [
        {
            "id": cid,
            "display_name": c["display_name"],
            "description": c["description"],
            "language": c["language"],
            "default_emotion": c["default_emotion"],
            "default_text": c["default_text"],
            "zh_placeholder": c["zh_placeholder"],
            "emotions": list(c["emotions"].keys()),
            "style_card_loaded": bool(c["style_card_path"] and Path(c["style_card_path"]).is_file()),
            "weights_ok": c["weights_ok"],
            "output_dir": f"outputs/{cid}_tts/",
        }
        for cid, c in _characters.items()
    ]
    return {
        "default_character": _default_character_id,
        "active_character": _active_character_id,
        "characters": items,
    }


@app.get("/style-card")
async def get_style_card(character: Optional[str] = Query(None)):
    char_cfg = _get_character(character)
    sc_path = char_cfg.get("style_card_path") or ""
    loaded = bool(sc_path and Path(sc_path).is_file())
    content = Path(sc_path).read_text(encoding="utf-8") if loaded else ""
    return {
        "character": char_cfg["id"],
        "display_name": char_cfg["display_name"],
        "loaded": loaded,
        "content": content,
    }


@app.get("/emotions")
async def get_emotions(character: Optional[str] = Query(None)):
    char_cfg = _get_character(character)
    return {
        "character": char_cfg["id"],
        "default_emotion": char_cfg["default_emotion"],
        "emotions": list(char_cfg["emotions"].keys()),
        "presets": [
            {"name": name, "label": info["label"], "prompt_text": info["prompt_text"]}
            for name, info in char_cfg["emotions"].items()
        ],
    }


@app.get("/translate/defaults")
async def get_translate_defaults():
    env_base, env_key, env_model = _env_translate_defaults()
    return {
        "env_configured": {"base_url": env_base, "model": env_model, "has_api_key": bool(env_key)},
        "presets": TRANSLATE_PRESETS,
    }


@app.get("/translate/models")
async def list_translate_models(
    base_url: Optional[str] = Query(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    env_base, env_key, _ = _env_translate_defaults()
    resolved_base = _normalize_base_url(base_url or env_base)
    if not resolved_base:
        raise HTTPException(status_code=400, detail="Please provide a Base URL first.")
    resolved_key = (x_api_key if x_api_key is not None else env_key).strip()
    headers = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}
    url = f"{resolved_base}/models"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            res = await client.get(url, headers=headers)
            if res.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"Failed to list models (HTTP {res.status_code})")
            data = res.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Cannot reach {url}: {exc}") from exc
    items = data.get("data") if isinstance(data, dict) else None
    models = [str(item["id"]) for item in (items or []) if isinstance(item, dict) and item.get("id")]
    return {"base_url": resolved_base, "models": models}


@app.post("/translate/prompt")
async def build_translate_prompt_preview(req: TranslateRequest):
    char_cfg = _get_character(req.character)
    source_text = req.zh_text.strip()
    if not source_text:
        raise HTTPException(status_code=400, detail="Input text must not be empty")
    emotion = (req.emotion or char_cfg["default_emotion"]).strip()
    do_translate, do_polish, mode = _resolve_translate_flags(
        char_cfg, source_text, req.do_translate, req.do_polish
    )
    mode, system_prompt, user_prompt = _build_translate_prompt(char_cfg, source_text, emotion, mode=mode)
    return {
        "character": char_cfg["id"],
        "emotion": emotion,
        "mode": mode,
        "do_translate": do_translate,
        "do_polish": do_polish,
        "prompt": f"{system_prompt}\n\n---\n\n{user_prompt}",
    }


@app.post("/translate")
async def translate_to_character_ja(req: TranslateRequest):
    char_cfg = _get_character(req.character)
    zh_text = req.zh_text.strip()
    if not zh_text:
        raise HTTPException(status_code=400, detail="zh_text must not be empty")

    emotion = (req.emotion or char_cfg["default_emotion"]).strip()
    do_translate, do_polish, mode = _resolve_translate_flags(
        char_cfg, zh_text, req.do_translate, req.do_polish
    )
    env_base, env_key, env_model = _env_translate_defaults()
    base_url = _normalize_base_url((req.base_url or "").strip() or env_base)
    api_key = (req.api_key if req.api_key is not None and req.api_key.strip() != "" else env_key).strip()
    model = ((req.model or "").strip() or env_model)
    if not base_url:
        raise HTTPException(status_code=400, detail="Missing Base URL (set in UI or TRANSLATE_BASE_URL).")
    if not model:
        raise HTTPException(status_code=400, detail="Missing Model name (set in UI or TRANSLATE_MODEL).")

    mode, system_prompt, user_prompt = _build_translate_prompt(char_cfg, zh_text, emotion, mode=mode)
    payload = {
        "model": model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    endpoint = f"{base_url}/chat/completions"
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(endpoint, headers=headers, json=payload)
            if res.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"Translation API error (HTTP {res.status_code})")
            data = res.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Translation request failed: {exc}") from exc

    raw_content = data["choices"][0]["message"]["content"]
    if isinstance(raw_content, list):
        raw_content = "".join(part.get("text", "") for part in raw_content if isinstance(part, dict))
    ja_text = _clean_translated_japanese(str(raw_content))
    if not ja_text:
        raise HTTPException(status_code=502, detail="Translation API returned empty content")
    return {
        "character": char_cfg["id"],
        "mode": mode,
        "ja_text": ja_text,
        "emotion": emotion,
        "model": data.get("model") or model,
        "base_url": base_url,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _stream_synthesis_generator(
    char_cfg: Dict[str, Any],
    chunks: List[str],
    emotion: str,
    seed: int,
    response_format: str,
    speed_factor: float,
    override_ref_wav: Optional[str] = None,
    override_prompt_text: Optional[str] = None,
    override_tmpdir: Optional[tempfile.TemporaryDirectory] = None,
) -> Iterator[bytes]:
    """Yield audio chunks sentence-by-sentence with quality guard, smoothing & dynamic pauses."""
    global _active_character_id
    if _engine is None:
        if override_tmpdir is not None:
            override_tmpdir.cleanup()
        raise RuntimeError("TTS engine is not initialized")

    cid = char_cfg["id"]
    lang = char_cfg["language"]
    preset = char_cfg["emotions"][emotion]
    ref_wav = override_ref_wav or preset["ref_wav"]
    prompt_text = override_prompt_text if override_ref_wav is not None else preset["prompt_text"]
    if not ref_wav or not Path(ref_wav).is_file():
        if override_tmpdir is not None:
            override_tmpdir.cleanup()
        raise FileNotFoundError(f"Reference WAV missing for {cid}/{emotion}: {ref_wav}")

    try:
        rng = random.Random(seed)
        if response_format == "wav":
            yield _build_streaming_wav_header(sr=48000, channels=1, bits_per_sample=16)

        for idx, chunk_text in enumerate(chunks):
            chunk_seed = seed + idx
            next_chunk = chunks[idx + 1] if idx < len(chunks) - 1 else None
            pause = _calc_dynamic_pause(chunk_text, next_chunk, rng)
            synth_text = chunk_text.strip()
            with _infer_lock:
                if _active_character_id != cid:
                    _engine.switch_character(char_cfg["gpt_path"], char_cfg["lora_path"])
                    _active_character_id = cid

                with tempfile.TemporaryDirectory(prefix=f"{cid}_stream_") as tmpdir:
                    tmp_wav = Path(tmpdir) / f"chunk_{idx}.wav"
                    _engine.synthesize(
                        text=synth_text,
                        ref_wav=ref_wav,
                        prompt_text=prompt_text,
                        out_path=tmp_wav,
                        text_lang=lang,
                        prompt_lang=lang,
                        seed=chunk_seed,
                        speed_factor=speed_factor,
                        peak_limiter=True,
                    )
                    audio_f32, sr = sf.read(str(tmp_wav), dtype="float32")

            smoothed = _smooth_pcm_chunk(audio_f32, int(sr), fade_ms=12.0, trailing_pause_s=pause)
            encoded = _encode_pcm_stream_chunk(smoothed, int(sr), response_format)
            if encoded:
                yield encoded
    finally:
        if override_tmpdir is not None:
            override_tmpdir.cleanup()


def _build_stream_response(
    char_cfg: Dict[str, Any],
    chunks: List[str],
    emotion: str,
    seed: int,
    response_format: str,
    speed_factor: float,
    voice_fallback: Optional[str] = None,
    override_ref_wav: Optional[str] = None,
    override_prompt_text: Optional[str] = None,
    override_tmpdir: Optional[tempfile.TemporaryDirectory] = None,
) -> StreamingResponse:
    headers = {
        "X-Character": char_cfg["id"],
        "X-Emotion": emotion,
        "X-Format": response_format,
        "X-Stream": "true",
        "X-Chunk-Count": str(len(chunks)),
        "X-Sample-Rate": "48000",
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    }
    if voice_fallback:
        headers["X-Voice-Fallback"] = voice_fallback
    gen = _stream_synthesis_generator(
        char_cfg, chunks, emotion, seed, response_format, speed_factor,
        override_ref_wav=override_ref_wav,
        override_prompt_text=override_prompt_text,
        override_tmpdir=override_tmpdir,
    )
    return StreamingResponse(gen, media_type=SUPPORTED_AUDIO_FORMATS[response_format], headers=headers)


@app.post("/tts")
async def synthesize_tts(req: TTSRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="TTS engine is still loading")
    char_cfg = _get_character(req.character)
    if not char_cfg["weights_ok"]:
        raise HTTPException(status_code=400, detail=f"Weights missing for character '{char_cfg['id']}'")
    text = normalize_tts_text(req.text)
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    emotion = (req.emotion or char_cfg["default_emotion"]).strip()
    if emotion not in char_cfg["emotions"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown emotion '{emotion}' for '{char_cfg['id']}'. Available: {list(char_cfg['emotions'].keys())}",
        )
    response_format = _validate_audio_format(req.response_format)
    speed_factor = float(req.speed) if req.speed is not None else 1.0
    seed = req.seed if req.seed is not None else random.randint(1, 2147483647)

    override_tmpdir: Optional[tempfile.TemporaryDirectory] = None
    override_ref_wav: Optional[str] = None
    override_prompt_text: Optional[str] = None
    if req.override_ref_audio_b64 and req.override_ref_audio_b64.strip():
        override_prompt_text = (req.override_prompt_text or "").strip()
        if not override_prompt_text:
            raise HTTPException(status_code=400, detail="override_prompt_text is required when using override_ref_audio_b64")
        override_tmpdir, override_ref_wav = _materialize_override_ref(
            req.override_ref_audio_b64, req.override_ref_filename
        )

    if req.stream:
        chunks = split_japanese_sentences(text)
        if not chunks:
            if override_tmpdir is not None:
                override_tmpdir.cleanup()
            raise HTTPException(status_code=400, detail="text must not be empty")
        return _build_stream_response(
            char_cfg, chunks, emotion, seed, response_format, speed_factor,
            override_ref_wav=override_ref_wav,
            override_prompt_text=override_prompt_text,
            override_tmpdir=override_tmpdir,
        )

    try:
        audio_bytes, meta, saved_path, filename = await asyncio.to_thread(
            _run_synthesis, char_cfg, text, emotion, seed, req.save_file, response_format, speed_factor,
            override_ref_wav, override_prompt_text,
        )
    except RuntimeError as exc:
        if "Missing encoder" in str(exc):
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc
    finally:
        if override_tmpdir is not None:
            override_tmpdir.cleanup()

    return _build_audio_response(
        audio_bytes, meta, char_cfg["id"], emotion, response_format, req.save_file, saved_path, filename
    )


@app.post("/v1/audio/speech")
async def openai_audio_speech(req: OpenAISpeechRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="TTS engine is still loading")
    char_cfg, emotion, voice_fallback = _parse_voice(req.voice)
    if not char_cfg["weights_ok"]:
        raise HTTPException(status_code=400, detail=f"Weights missing for character '{char_cfg['id']}'")
    text = normalize_tts_text(req.input)
    if not text:
        raise HTTPException(status_code=400, detail="input must not be empty")
    response_format = _validate_audio_format(req.response_format)
    speed_factor = float(req.speed) if req.speed is not None else 1.0
    seed = random.randint(1, 2147483647)

    if req.stream:
        chunks = split_japanese_sentences(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="input must not be empty")
        return _build_stream_response(
            char_cfg, chunks, emotion, seed, response_format, speed_factor, voice_fallback=voice_fallback
        )

    try:
        audio_bytes, meta, saved_path, filename = await asyncio.to_thread(
            _run_synthesis, char_cfg, text, emotion, seed, False, response_format, speed_factor
        )
    except RuntimeError as exc:
        if "Missing encoder" in str(exc):
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc

    return _build_audio_response(
        audio_bytes, meta, char_cfg["id"], emotion, response_format, False, saved_path, filename,
        voice_fallback=voice_fallback,
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPT-SoVITS Voice Studio</title>
  <style>
    :root, [data-theme="light"] {
      --bg: #F8F8F7;
      --card: #FFFFFF;
      --subtle: #F2F2F0;
      --subtle-hover: #EAEAE7;
      --border: #E5E5E3;
      --border-strong: #D1D1CE;
      --ink: #18181B;
      --ink-muted: #6E6E77;
      --ink-faint: #9B9BA3;
      --btn-bg: #18181B;
      --btn-fg: #FFFFFF;
      --btn-hover: #2E2E33;
      --ok: #15803D;
      --ok-bg: #F0FDF4;
      --warn: #B45309;
      --warn-bg: #FFFBEB;
      --warn-bd: #FDE68A;
      --err: #B91C1C;
      --err-bg: #FEF2F2;
      --shadow: 0 1px 2px rgba(0, 0, 0, 0.04), 0 8px 24px rgba(0, 0, 0, 0.03);
    }
    [data-theme="dark"] {
      --bg: #0B0B0D;
      --card: #141417;
      --subtle: #1C1C20;
      --subtle-hover: #25252B;
      --border: #27272A;
      --border-strong: #3A3A40;
      --ink: #F4F4F5;
      --ink-muted: #9A9AA3;
      --ink-faint: #6D6D76;
      --btn-bg: #F4F4F5;
      --btn-fg: #09090B;
      --btn-hover: #E4E4E7;
      --ok: #4ADE80;
      --ok-bg: rgba(74, 222, 128, 0.1);
      --warn: #FBBF24;
      --warn-bg: rgba(251, 191, 36, 0.08);
      --warn-bd: rgba(251, 191, 36, 0.25);
      --err: #F87171;
      --err-bg: rgba(248, 113, 113, 0.1);
      --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    }

    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
      padding: 28px 18px 56px;
      transition: background 0.18s ease, color 0.18s ease;
    }
    .shell {
      max-width: 780px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    /* Section 1: Minimal Header & Compact Voice Bar */
    .header-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
      flex-wrap: wrap;
    }
    .brand h1 {
      margin: 0;
      font-size: 19px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .brand-tag {
      font-size: 12px;
      color: var(--ink-muted);
      font-weight: 500;
    }
    .header-actions {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .conn-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--ink-muted);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .conn-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--ok);
    }
    .conn-dot.off { background: var(--ink-faint); }
    .icon-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 32px;
      height: 32px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--ink);
      cursor: pointer;
      transition: background 0.14s, border-color 0.14s;
    }
    .icon-btn:hover { background: var(--subtle); border-color: var(--border-strong); }
    .icon-btn svg { width: 15px; height: 15px; }

    .voice-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding: 10px 12px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: var(--shadow);
    }
    .voice-field {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      min-width: 0;
    }
    .voice-field span.vf-lbl {
      font-size: 12px;
      color: var(--ink-muted);
      font-weight: 500;
      white-space: nowrap;
    }
    .voice-bar select {
      appearance: none;
      -webkit-appearance: none;
      background: var(--subtle);
      border: 1px solid transparent;
      border-radius: 8px;
      color: var(--ink);
      font-size: 13px;
      font-weight: 600;
      padding: 6px 26px 6px 10px;
      cursor: pointer;
      background-image: linear-gradient(45deg, transparent 50%, var(--ink-muted) 50%),
                        linear-gradient(135deg, var(--ink-muted) 50%, transparent 50%);
      background-position: calc(100% - 13px) 52%, calc(100% - 9px) 52%;
      background-size: 4px 4px, 4px 4px;
      background-repeat: no-repeat;
      outline: none;
      transition: background-color 0.14s, border-color 0.14s;
    }
    .voice-bar select:hover { background-color: var(--subtle-hover); }
    .voice-bar select:focus { border-color: var(--ink); }
    .v-sep { width: 1px; height: 20px; background: var(--border); margin: 0 2px; }
    .voice-bar-right {
      margin-left: auto;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .ghost-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--ink);
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.14s, border-color 0.14s;
    }
    .ghost-btn:hover:not(:disabled) { background: var(--subtle); border-color: var(--border-strong); }
    .ghost-btn:disabled { opacity: 0.42; cursor: not-allowed; }
    .ghost-btn.active-dot::after {
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--ok);
    }
    .ghost-btn svg { width: 13px; height: 13px; flex-shrink: 0; }

    /* Section 2: Hero Script Card (Tabbed) */
    .hero-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: var(--shadow);
      overflow: hidden;
      transition: border-color 0.25s;
    }
    .hero-card.flash-ok { animation: borderFlash 0.9s ease; }
    @keyframes borderFlash {
      0% { border-color: var(--ok); box-shadow: 0 0 0 3px var(--ok-bg); }
      100% { border-color: var(--border); box-shadow: var(--shadow); }
    }
    .tab-bar {
      display: flex;
      align-items: center;
      gap: 20px;
      padding: 0 20px;
      border-bottom: 1px solid var(--border);
    }
    .tab-btn {
      position: relative;
      appearance: none;
      background: transparent;
      border: none;
      padding: 13px 2px 12px;
      font-size: 13.5px;
      font-weight: 500;
      color: var(--ink-muted);
      cursor: pointer;
      transition: color 0.14s;
    }
    .tab-btn:hover { color: var(--ink); }
    .tab-btn.is-active {
      color: var(--ink);
      font-weight: 600;
    }
    .tab-btn.is-active::after {
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      bottom: -1px;
      height: 2px;
      background: var(--ink);
      border-radius: 2px 2px 0 0;
    }
    .tab-meta {
      margin-left: auto;
      font-size: 12px;
      color: var(--ink-faint);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 240px;
    }

    .tab-panel { display: none; padding: 18px 20px 14px; }
    .tab-panel.is-active { display: block; }

    .script-area {
      width: 100%;
      min-height: 158px;
      border: none;
      background: transparent;
      color: var(--ink);
      font-family: inherit;
      font-size: 16px;
      line-height: 1.72;
      resize: vertical;
      outline: none;
      padding: 2px 0;
    }
    .script-area::placeholder { color: var(--ink-faint); }
    .aux-area {
      width: 100%;
      min-height: 112px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--subtle);
      color: var(--ink);
      font-family: inherit;
      font-size: 14.5px;
      line-height: 1.65;
      padding: 12px 14px;
      resize: vertical;
      outline: none;
      transition: border-color 0.14s, background 0.14s;
    }
    .aux-area:focus { border-color: var(--ink); background: var(--card); }
    .aux-area::placeholder { color: var(--ink-faint); }

    .inline-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    .inline-left, .inline-right {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .char-count {
      font-size: 12px;
      color: var(--ink-faint);
      font-variant-numeric: tabular-nums;
    }
    .text-btn {
      background: transparent;
      border: none;
      color: var(--ink-muted);
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      padding: 4px 6px;
      border-radius: 6px;
      transition: color 0.14s, background 0.14s;
    }
    .text-btn:hover { color: var(--ink); background: var(--subtle); }

    /* Custom Toggle Pills (replaces native checkboxes) */
    .mode-pills {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 12px;
    }
    .pill-check {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--ink-muted);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      user-select: none;
      transition: border-color 0.14s, background 0.14s, color 0.14s;
    }
    .pill-check:hover:not(.disabled) { border-color: var(--border-strong); color: var(--ink); }
    .pill-check.is-checked {
      background: var(--btn-bg);
      color: var(--btn-fg);
      border-color: var(--btn-bg);
    }
    .pill-check.disabled { opacity: 0.45; cursor: not-allowed; }
    .pill-check .p-dot {
      width: 6px; height: 6px; border-radius: 50%;
      background: currentColor; opacity: 0.45;
    }
    .pill-check.is-checked .p-dot { opacity: 1; }
    .reason-note { font-size: 12px; color: var(--ink-faint); }

    .btn-primary-sm {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 14px;
      border-radius: 8px;
      border: none;
      background: var(--btn-bg);
      color: var(--btn-fg);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.14s, opacity 0.14s;
    }
    .btn-primary-sm:hover:not(:disabled) { background: var(--btn-hover); }
    .btn-primary-sm:disabled { opacity: 0.4; cursor: not-allowed; }

    .api-drawer {
      margin-top: 12px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      display: none;
    }
    .api-drawer.open { display: block; }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 8px;
    }
    .form-grid .full { grid-column: 1 / -1; }
    .f-lbl {
      display: block;
      font-size: 11.5px;
      font-weight: 600;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }
    .f-input {
      width: 100%;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--ink);
      font-size: 13px;
      outline: none;
    }
    .f-input:focus { border-color: var(--ink); background: var(--card); }
    .inline-row { display: flex; gap: 6px; }
    .inline-row .f-input { flex: 1; }
    .preset-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }

    .msg-line {
      font-size: 12px;
      color: var(--ink-muted);
      margin-top: 8px;
      min-height: 16px;
      line-height: 1.45;
    }
    .msg-line.ok { color: var(--ok); }
    .msg-line.err { color: var(--err); }

    /* Unified bottom parameter strip inside Hero Card */
    .param-strip {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
      padding: 12px 20px;
      background: var(--subtle);
      border-top: 1px solid var(--border);
    }
    .seg {
      display: inline-flex;
      padding: 3px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
    }
    .seg-btn {
      border: none;
      background: transparent;
      color: var(--ink-muted);
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.14s, color 0.14s;
    }
    .seg-btn:hover { color: var(--ink); }
    .seg-btn.is-selected {
      background: var(--btn-bg);
      color: var(--btn-fg);
    }

    .speed-ctrl {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .speed-ctrl span.s-lbl { font-size: 12px; color: var(--ink-muted); font-weight: 500; }
    .speed-val {
      font-size: 12px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      min-width: 38px;
      color: var(--ink);
      cursor: pointer;
    }
    input[type="range"].studio-range {
      -webkit-appearance: none;
      appearance: none;
      width: 96px;
      height: 4px;
      border-radius: 999px;
      background: var(--border-strong);
      outline: none;
      cursor: pointer;
    }
    input[type="range"].studio-range::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--btn-bg);
      border: 2px solid var(--card);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
      cursor: pointer;
    }
    input[type="range"].studio-range::-moz-range-thumb {
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--btn-bg);
      border: 2px solid var(--card);
      cursor: pointer;
    }

    /* Custom Switch (replaces native checkbox) */
    .switch-btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: transparent;
      border: none;
      padding: 4px 2px;
      color: var(--ink);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      user-select: none;
    }
    .switch-btn:disabled { opacity: 0.42; cursor: not-allowed; }
    .switch-track {
      position: relative;
      width: 32px;
      height: 18px;
      border-radius: 999px;
      background: var(--border-strong);
      transition: background 0.16s;
      flex-shrink: 0;
    }
    .switch-thumb {
      position: absolute;
      top: 2px;
      left: 2px;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--card);
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
      transition: transform 0.16s;
    }
    .switch-btn[aria-checked="true"] .switch-track { background: var(--btn-bg); }
    .switch-btn[aria-checked="true"] .switch-thumb { transform: translateX(14px); background: var(--btn-fg); }

    .adv-strip {
      display: none;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
      padding: 10px 20px 12px;
      background: var(--subtle);
      border-top: 1px solid var(--border);
    }
    .adv-strip.open { display: flex; }
    .adv-seed {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .adv-seed input {
      width: 120px;
      padding: 5px 9px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--ink);
      font-size: 12.5px;
      font-variant-numeric: tabular-nums;
      outline: none;
    }
    .adv-seed input:focus { border-color: var(--ink); }

    /* Section 3: Output & Custom Minimal Player */
    .output-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px 20px;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .gen-row { display: flex; gap: 10px; align-items: center; }
    #genBtn {
      flex: 1;
      height: 44px;
      border: none;
      border-radius: 10px;
      background: var(--btn-bg);
      color: var(--btn-fg);
      font-size: 14px;
      font-weight: 600;
      letter-spacing: 0.01em;
      cursor: pointer;
      transition: background 0.14s, opacity 0.14s;
    }
    #genBtn:hover:not(:disabled) { background: var(--btn-hover); }
    #genBtn:disabled { opacity: 0.6; cursor: wait; }
    #genBtn.is-busy { animation: btnPulse 1.3s ease-in-out infinite; }
    @keyframes btnPulse { 0%, 100% { opacity: 0.92; } 50% { opacity: 0.58; } }

    .notice-bar {
      display: none;
      padding: 8px 12px;
      border-radius: 9px;
      border: 1px solid var(--warn-bd);
      background: var(--warn-bg);
      color: var(--warn);
      font-size: 12px;
    }
    .notice-bar.show { display: block; }

    /* Custom Minimal Audio Player */
    .player {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 10px 12px;
      border-radius: 11px;
      border: 1px solid var(--border);
      background: var(--subtle);
    }
    .play-btn {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      border: none;
      background: var(--btn-bg);
      color: var(--btn-fg);
      display: grid;
      place-items: center;
      cursor: pointer;
      flex-shrink: 0;
      transition: opacity 0.14s, background 0.14s;
    }
    .play-btn:hover:not(:disabled) { background: var(--btn-hover); }
    .play-btn:disabled { opacity: 0.3; cursor: not-allowed; }
    .play-btn svg { width: 14px; height: 14px; }
    .scrub-wrap {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 4px;
      min-width: 0;
    }
    .scrub-track {
      position: relative;
      height: 18px;
      display: flex;
      align-items: center;
      cursor: pointer;
    }
    .scrub-rail {
      width: 100%;
      height: 4px;
      border-radius: 999px;
      background: var(--border-strong);
      overflow: hidden;
    }
    .scrub-fill {
      height: 100%;
      width: 0%;
      background: var(--ink);
      border-radius: 999px;
      transition: width 0.06s linear;
    }
    .time-txt {
      font-size: 11.5px;
      color: var(--ink-muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .dl-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 6px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--ink);
      font-size: 12px;
      font-weight: 500;
      text-decoration: none;
      white-space: nowrap;
      flex-shrink: 0;
      transition: background 0.14s, border-color 0.14s;
    }
    .dl-btn:hover:not(.disabled) { background: var(--subtle-hover); border-color: var(--border-strong); }
    .dl-btn.disabled { opacity: 0.35; pointer-events: none; }
    .dl-btn svg { width: 13px; height: 13px; }

    .metrics-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .m-chip {
      font-size: 11.5px;
      color: var(--ink-muted);
      background: var(--subtle);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 2px 8px;
      font-variant-numeric: tabular-nums;
    }
    .m-chip strong { color: var(--ink); font-weight: 600; }

    .out-status {
      font-size: 12px;
      color: var(--ink-muted);
      white-space: pre-wrap;
      word-break: break-all;
      line-height: 1.5;
    }
    .out-status.ok { color: var(--ok); }
    .out-status.err { color: var(--err); }

    /* Expandable History */
    .hist-toggle {
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-top: 1px solid var(--border);
      padding-top: 10px;
      cursor: pointer;
      user-select: none;
      font-size: 12.5px;
      font-weight: 500;
      color: var(--ink-muted);
    }
    .hist-toggle:hover { color: var(--ink); }
    .hist-list {
      display: none;
      flex-direction: column;
      gap: 6px;
      margin-top: 8px;
    }
    .hist-list.open { display: flex; }
    .hist-empty { font-size: 12px; color: var(--ink-faint); padding: 4px 0; }
    .hist-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 7px 10px;
      border-radius: 8px;
      background: var(--subtle);
      border: 1px solid transparent;
    }
    .hist-meta { min-width: 0; flex: 1; }
    .hist-text { font-size: 12.5px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .hist-sub { font-size: 11px; color: var(--ink-muted); font-variant-numeric: tabular-nums; }
    .hist-actions { display: inline-flex; gap: 5px; flex-shrink: 0; }

    /* Clean Dialog Modals */
    dialog.modal {
      width: min(720px, 92vw);
      max-height: 84vh;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 0;
      background: var(--card);
      color: var(--ink);
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
    }
    dialog.modal::backdrop { background: rgba(0, 0, 0, 0.42); backdrop-filter: blur(2px); }
    .modal-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
    }
    .modal-head h2 { margin: 0; font-size: 15px; font-weight: 600; }
    .modal-body { padding: 16px 18px; max-height: 60vh; overflow: auto; }
    .modal-body pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      line-height: 1.65;
    }
    .modal-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 18px;
      border-top: 1px solid var(--border);
    }

    @media (max-width: 640px) {
      body { padding: 16px 12px 40px; }
      .voice-bar-right { margin-left: 0; width: 100%; }
      .v-sep { display: none; }
      .form-grid { grid-template-columns: 1fr; }
      .tab-meta { display: none; }
      .param-strip { gap: 10px; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <!-- Top Header & Compact Voice Strip -->
    <header>
      <div class="header-row">
        <div class="brand">
          <h1>GPT-SoVITS Voice Studio</h1>
          <span class="brand-tag">v4 LoRA · v5 Vocoder · 48 kHz</span>
        </div>
        <div class="header-actions">
          <div class="conn-pill">
            <span class="conn-dot off" id="connDot"></span>
            <span id="healthText">Connecting…</span>
          </div>
          <button type="button" class="icon-btn" id="themeToggle" title="Toggle light / dark theme" aria-label="Toggle light / dark theme">
            <svg id="themeIconMoon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
            <svg id="themeIconSun" style="display:none;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>
          </button>
        </div>
      </div>

      <div class="voice-bar" style="margin-top: 12px;">
        <div class="voice-field">
          <span class="vf-lbl">Voice</span>
          <select id="charSelect"></select>
        </div>
        <div class="v-sep"></div>
        <div class="voice-field">
          <span class="vf-lbl">Emotion</span>
          <select id="emotionSelect"></select>
        </div>
        <div class="voice-bar-right">
          <button type="button" class="ghost-btn" id="styleBadge" disabled>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
            <span id="styleBadgeTxt">No card</span>
          </button>
          <button type="button" class="ghost-btn" id="openRefBtn">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>
            <span id="openRefTxt">Temp Ref</span>
          </button>
        </div>
      </div>
    </header>

    <!-- Center Hero Script Card -->
    <section class="hero-card" id="heroCard">
      <div class="tab-bar" role="tablist">
        <button type="button" class="tab-btn is-active" id="tabTarget" role="tab" aria-selected="true">Target Script</button>
        <button type="button" class="tab-btn" id="tabAI" role="tab" aria-selected="false">AI Translate / Polish</button>
        <span class="tab-meta" id="charDesc">Loading voices…</span>
      </div>

      <!-- Tab 1: Target Script -->
      <div class="tab-panel is-active" id="panelTarget" role="tabpanel">
        <textarea id="textInput" class="script-area" placeholder="Enter target dialogue line directly, or switch to AI Translate / Polish to generate and fill…"></textarea>
        <div class="inline-foot">
          <div class="inline-left">
            <button type="button" class="ghost-btn" id="fillSampleBtn">Fill sample</button>
            <button type="button" class="text-btn" id="clearTextBtn">Clear</button>
          </div>
          <span class="char-count" id="textCharCount">0 chars</span>
        </div>
      </div>

      <!-- Tab 2: AI Translate / Polish -->
      <div class="tab-panel" id="panelAI" role="tabpanel">
        <textarea id="zhInput" class="aux-area" placeholder="Enter source text or draft line; output writes back to Target Script…"></textarea>
        <div class="mode-pills">
          <button type="button" class="pill-check is-checked" id="pillTranslate" aria-pressed="true">
            <span class="p-dot"></span><span>Translate to Japanese</span>
          </button>
          <button type="button" class="pill-check is-checked" id="pillPolish" aria-pressed="true">
            <span class="p-dot"></span><span>Style-Card Polish</span>
          </button>
          <span class="reason-note" id="polishReasonTag" style="display:none;">Style card required</span>
        </div>
        <div class="inline-foot">
          <div class="inline-left">
            <button type="button" class="btn-primary-sm" id="transBtn">Translate, Polish & Fill</button>
            <button type="button" class="ghost-btn" id="copyPromptBtn">Copy Prompt</button>
          </div>
          <button type="button" class="ghost-btn" id="toggleApiBtn">API Settings</button>
        </div>
        <div class="msg-line" id="transStatus">No API key? Use Copy Prompt with any chat LLM.</div>

        <div class="api-drawer" id="apiDrawer">
          <div class="preset-row" id="presetBar">
            <button type="button" class="text-btn" id="clearApiBtn">Clear</button>
          </div>
          <div class="form-grid">
            <div class="full">
              <label class="f-lbl" for="apiBaseUrl">Base URL</label>
              <input id="apiBaseUrl" class="f-input" type="text" placeholder="http://127.0.0.1:1234/v1" />
            </div>
            <div>
              <label class="f-lbl" for="apiKey">API Key (optional for local)</label>
              <input id="apiKey" class="f-input" type="password" placeholder="Stored only in browser localStorage" autocomplete="off" />
            </div>
            <div>
              <label class="f-lbl" for="apiModel">Model</label>
              <div class="inline-row">
                <input id="apiModel" class="f-input" type="text" list="modelSuggestions" placeholder="Model ID" />
                <button type="button" class="ghost-btn" id="fetchModelsBtn">Fetch</button>
              </div>
              <datalist id="modelSuggestions"></datalist>
            </div>
          </div>
        </div>
      </div>

      <!-- Unified Bottom Parameter Strip -->
      <div class="param-strip">
        <div class="seg" id="formatSegGroup" role="radiogroup">
          <button type="button" class="seg-btn is-selected" data-fmt="wav">WAV</button>
          <button type="button" class="seg-btn" data-fmt="mp3">MP3</button>
          <button type="button" class="seg-btn" data-fmt="ogg">OGG</button>
        </div>
        <div class="speed-ctrl">
          <span class="s-lbl">Speed</span>
          <input id="speedRange" class="studio-range" type="range" min="0.5" max="2.0" step="0.05" value="1.0" />
          <span class="speed-val" id="speedValue" title="Click to reset to 1.00x">1.00x</span>
        </div>
        <button type="button" class="switch-btn" id="streamSwitch" role="switch" aria-checked="false">
          <span class="switch-track"><span class="switch-thumb"></span></span>
          <span>Stream</span>
        </button>
        <button type="button" class="ghost-btn" id="toggleAdvBtn">
          <span id="advSummaryTag">Seed & Save</span>
        </button>
      </div>

      <div class="adv-strip" id="advStrip">
        <div class="adv-seed">
          <span class="f-lbl" style="margin:0;">Seed</span>
          <input id="seedInput" type="number" min="0" max="2147483647" placeholder="Random" />
        </div>
        <button type="button" class="switch-btn" id="saveSwitch" role="switch" aria-checked="true">
          <span class="switch-track"><span class="switch-thumb"></span></span>
          <span>Save to <code id="outputDirHint">outputs/</code></span>
        </button>
      </div>
    </section>

    <!-- Bottom Output & Custom Minimal Player -->
    <section class="output-card">
      <div class="notice-bar" id="oggStreamNotice">Note: Browsers have limited native support for chained OGG streams; audio will buffer before playback. Use WAV for live playback.</div>
      <div class="gen-row">
        <button type="button" id="genBtn">Synthesize</button>
      </div>

      <div class="player">
        <audio id="audioPlayer" preload="metadata" style="display:none;"></audio>
        <button type="button" class="play-btn" id="playBtn" disabled aria-label="Play or pause">
          <svg id="iconPlay" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
          <svg id="iconPause" style="display:none;" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
        </button>
        <div class="scrub-wrap">
          <div class="scrub-track" id="scrubTrack">
            <div class="scrub-rail"><div class="scrub-fill" id="scrubFill"></div></div>
          </div>
        </div>
        <span class="time-txt" id="timeTxt">0:00 / 0:00</span>
        <a id="downloadLink" class="dl-btn disabled" download="tts.wav">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          <span id="dlTxt">WAV</span>
        </a>
      </div>

      <div class="metrics-row" id="metricsBar"></div>
      <div class="out-status" id="statusText">Ready.</div>

      <div>
        <div class="hist-toggle" id="histToggle" role="button" tabindex="0">
          <span>Session History (<span id="historyCount">0</span> / 5)</span>
          <span id="histArrow">▾</span>
        </div>
        <div class="hist-list" id="historyList">
          <div class="hist-empty">Generated clips appear here.</div>
        </div>
      </div>
    </section>
  </main>

  <!-- Style Card Modal -->
  <dialog id="styleCardModal" class="modal">
    <div class="modal-head">
      <h2 id="styleCardTitle">Style Card</h2>
      <button type="button" class="ghost-btn" id="closeStyleCardBtn">Close</button>
    </div>
    <div class="modal-body"><pre id="styleCardContent">…</pre></div>
    <div class="modal-foot">
      <span class="msg-line" style="margin:0;" id="styleCardStatus"></span>
      <button type="button" class="btn-primary-sm" id="copyStyleCardBtn">Copy Card</button>
    </div>
  </dialog>

  <!-- Temporary Reference Audio Override Modal -->
  <dialog id="refModal" class="modal">
    <div class="modal-head">
      <h2>Temporary Reference Audio Override</h2>
      <button type="button" class="ghost-btn" id="closeRefModalBtn">Close</button>
    </div>
    <div class="modal-body">
      <div class="form-grid" style="margin-top:0;">
        <div class="full">
          <label class="f-lbl" for="overrideRefFile">Local reference audio (.wav / .mp3 / .ogg)</label>
          <input id="overrideRefFile" class="f-input" type="file" accept=".wav,.mp3,.ogg,.flac,audio/*" />
        </div>
        <div class="full">
          <label class="f-lbl" for="overridePromptText">Matching reference transcript</label>
          <input id="overridePromptText" class="f-input" type="text" placeholder="Exact text spoken in the reference clip" />
        </div>
      </div>
      <div class="msg-line" id="overrideRefStatus">Using YAML default reference (override does not modify disk config).</div>
    </div>
    <div class="modal-foot">
      <button type="button" class="ghost-btn" id="clearOverrideRefBtn">Restore Default</button>
      <button type="button" class="btn-primary-sm" id="doneRefModalBtn">Done</button>
    </div>
  </dialog>

  <script>
    const IS_ZH = false;
    const LS_API_KEY = "gsv_multi_tts_translate_cfg_v1";
    const LS_THEME_KEY = "gsv_studio_theme_v1";

    const connDot = document.getElementById("connDot");
    const healthText = document.getElementById("healthText");
    const themeToggle = document.getElementById("themeToggle");
    const themeIconMoon = document.getElementById("themeIconMoon");
    const themeIconSun = document.getElementById("themeIconSun");

    const charSelect = document.getElementById("charSelect");
    const emotionSelect = document.getElementById("emotionSelect");
    const charDesc = document.getElementById("charDesc");
    const styleBadge = document.getElementById("styleBadge");
    const styleBadgeTxt = document.getElementById("styleBadgeTxt");
    const openRefBtn = document.getElementById("openRefBtn");
    const openRefTxt = document.getElementById("openRefTxt");

    const heroCard = document.getElementById("heroCard");
    const tabTarget = document.getElementById("tabTarget");
    const tabAI = document.getElementById("tabAI");
    const panelTarget = document.getElementById("panelTarget");
    const panelAI = document.getElementById("panelAI");

    const textInput = document.getElementById("textInput");
    const fillSampleBtn = document.getElementById("fillSampleBtn");
    const clearTextBtn = document.getElementById("clearTextBtn");
    const textCharCount = document.getElementById("textCharCount");

    const zhInput = document.getElementById("zhInput");
    const pillTranslate = document.getElementById("pillTranslate");
    const pillPolish = document.getElementById("pillPolish");
    const polishReasonTag = document.getElementById("polishReasonTag");
    const transBtn = document.getElementById("transBtn");
    const copyPromptBtn = document.getElementById("copyPromptBtn");
    const toggleApiBtn = document.getElementById("toggleApiBtn");
    const transStatus = document.getElementById("transStatus");
    const apiDrawer = document.getElementById("apiDrawer");
    const presetBar = document.getElementById("presetBar");
    const clearApiBtn = document.getElementById("clearApiBtn");
    const apiBaseUrl = document.getElementById("apiBaseUrl");
    const apiKey = document.getElementById("apiKey");
    const apiModel = document.getElementById("apiModel");
    const fetchModelsBtn = document.getElementById("fetchModelsBtn");
    const modelSuggestions = document.getElementById("modelSuggestions");

    const segBtns = Array.from(document.querySelectorAll("#formatSegGroup .seg-btn"));
    const speedRange = document.getElementById("speedRange");
    const speedValue = document.getElementById("speedValue");
    const streamSwitch = document.getElementById("streamSwitch");
    const toggleAdvBtn = document.getElementById("toggleAdvBtn");
    const advSummaryTag = document.getElementById("advSummaryTag");
    const advStrip = document.getElementById("advStrip");
    const seedInput = document.getElementById("seedInput");
    const saveSwitch = document.getElementById("saveSwitch");
    const outputDirHint = document.getElementById("outputDirHint");

    const oggStreamNotice = document.getElementById("oggStreamNotice");
    const genBtn = document.getElementById("genBtn");
    const audioPlayer = document.getElementById("audioPlayer");
    const playBtn = document.getElementById("playBtn");
    const iconPlay = document.getElementById("iconPlay");
    const iconPause = document.getElementById("iconPause");
    const scrubTrack = document.getElementById("scrubTrack");
    const scrubFill = document.getElementById("scrubFill");
    const timeTxt = document.getElementById("timeTxt");
    const downloadLink = document.getElementById("downloadLink");
    const dlTxt = document.getElementById("dlTxt");
    const metricsBar = document.getElementById("metricsBar");
    const statusText = document.getElementById("statusText");

    const histToggle = document.getElementById("histToggle");
    const histArrow = document.getElementById("histArrow");
    const historyCount = document.getElementById("historyCount");
    const historyList = document.getElementById("historyList");

    const styleCardModal = document.getElementById("styleCardModal");
    const styleCardTitle = document.getElementById("styleCardTitle");
    const styleCardContent = document.getElementById("styleCardContent");
    const styleCardStatus = document.getElementById("styleCardStatus");
    const closeStyleCardBtn = document.getElementById("closeStyleCardBtn");
    const copyStyleCardBtn = document.getElementById("copyStyleCardBtn");

    const refModal = document.getElementById("refModal");
    const closeRefModalBtn = document.getElementById("closeRefModalBtn");
    const doneRefModalBtn = document.getElementById("doneRefModalBtn");
    const overrideRefFile = document.getElementById("overrideRefFile");
    const overridePromptText = document.getElementById("overridePromptText");
    const clearOverrideRefBtn = document.getElementById("clearOverrideRefBtn");
    const overrideRefStatus = document.getElementById("overrideRefStatus");

    let charactersMap = {};
    let selectedFormat = "wav";
    let isStreaming = false;
    let isSaveFile = true;
    let doTranslate = true;
    let doPolish = true;
    let currentBlobUrl = null;
    let activeAudioCtx = null;
    let overrideAudioB64 = "";
    let overrideAudioName = "";
    let loadedStyleCardText = "";
    const auditionHistory = [];

    // Theme (default: light, persisted to localStorage)
    function applyTheme(theme) {
      const mode = theme === "dark" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", mode);
      themeIconMoon.style.display = mode === "light" ? "block" : "none";
      themeIconSun.style.display = mode === "dark" ? "block" : "none";
      try { localStorage.setItem(LS_THEME_KEY, mode); } catch (_) {}
    }
    try { applyTheme(localStorage.getItem(LS_THEME_KEY) || "light"); } catch (_) { applyTheme("light"); }
    themeToggle.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(cur === "dark" ? "light" : "dark");
    });

    // Tabs
    function activateTab(which) {
      const showTarget = which === "target";
      tabTarget.classList.toggle("is-active", showTarget);
      tabTarget.setAttribute("aria-selected", String(showTarget));
      panelTarget.classList.toggle("is-active", showTarget);
      tabAI.classList.toggle("is-active", !showTarget);
      tabAI.setAttribute("aria-selected", String(!showTarget));
      panelAI.classList.toggle("is-active", !showTarget);
    }
    tabTarget.addEventListener("click", () => activateTab("target"));
    tabAI.addEventListener("click", () => activateTab("ai"));

    function flashHero() {
      heroCard.classList.remove("flash-ok");
      void heroCard.offsetWidth;
      heroCard.classList.add("flash-ok");
    }

    function updateCharCount() {
      const len = textInput.value.trim().length;
      textCharCount.textContent = len + (IS_ZH ? " 字" : " chars");
    }
    textInput.addEventListener("input", updateCharCount);
    clearTextBtn.addEventListener("click", () => { textInput.value = ""; updateCharCount(); textInput.focus(); });

    function setStatus(msg, cls) {
      statusText.textContent = msg;
      statusText.className = "out-status" + (cls ? " " + cls : "");
    }
    function setTransStatus(msg, cls) {
      transStatus.textContent = msg;
      transStatus.className = "msg-line" + (cls ? " " + cls : "");
    }
    function setMetrics(items) {
      metricsBar.innerHTML = "";
      for (const pair of items) {
        const chip = document.createElement("span");
        chip.className = "m-chip";
        const strong = document.createElement("strong");
        strong.textContent = pair[1];
        chip.appendChild(document.createTextNode(pair[0] + " "));
        chip.appendChild(strong);
        metricsBar.appendChild(chip);
      }
    }

    // Format, Speed, Switches & Advanced strip
    function syncParamsUI() {
      segBtns.forEach((b) => b.classList.toggle("is-selected", b.dataset.fmt === selectedFormat));
      streamSwitch.setAttribute("aria-checked", String(isStreaming));
      saveSwitch.setAttribute("aria-checked", String(isSaveFile));
      saveSwitch.disabled = isStreaming;
      dlTxt.textContent = selectedFormat.toUpperCase();
      oggStreamNotice.classList.toggle("show", isStreaming && selectedFormat === "ogg");
      if (!genBtn.classList.contains("is-busy")) {
        genBtn.textContent = isStreaming
          ? (IS_ZH ? "流式生成语音" : "Stream Synthesize")
          : (IS_ZH ? "生成语音" : "Synthesize");
      }
      const sVal = seedInput.value.trim();
      const seedTxt = sVal ? ("#" + sVal) : (IS_ZH ? "随机种子" : "Random");
      const saveTxt = isStreaming ? (IS_ZH ? "流式直出" : "Stream") : (isSaveFile ? (IS_ZH ? "保存" : "Save") : (IS_ZH ? "不落盘" : "No save"));
      advSummaryTag.textContent = seedTxt + " · " + saveTxt;
    }

    segBtns.forEach((b) => b.addEventListener("click", () => { selectedFormat = b.dataset.fmt; syncParamsUI(); }));
    speedRange.addEventListener("input", () => { speedValue.textContent = Number(speedRange.value).toFixed(2) + "x"; });
    speedValue.addEventListener("click", () => { speedRange.value = "1.0"; speedValue.textContent = "1.00x"; });
    streamSwitch.addEventListener("click", () => { isStreaming = !isStreaming; syncParamsUI(); });
    saveSwitch.addEventListener("click", () => { if (!isStreaming) { isSaveFile = !isSaveFile; syncParamsUI(); } });
    seedInput.addEventListener("input", syncParamsUI);
    toggleAdvBtn.addEventListener("click", () => advStrip.classList.toggle("open"));
    toggleApiBtn.addEventListener("click", () => apiDrawer.classList.toggle("open"));

    // Custom Minimal Audio Player
    function fmtTime(sec) {
      if (!isFinite(sec) || sec < 0) return "0:00";
      const s = Math.floor(sec);
      return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
    }
    function syncPlayIcons() {
      const paused = audioPlayer.paused;
      iconPlay.style.display = paused ? "block" : "none";
      iconPause.style.display = paused ? "none" : "block";
    }
    playBtn.addEventListener("click", () => {
      if (!audioPlayer.src) return;
      if (audioPlayer.paused) audioPlayer.play().catch(() => {});
      else audioPlayer.pause();
    });
    audioPlayer.addEventListener("play", syncPlayIcons);
    audioPlayer.addEventListener("pause", syncPlayIcons);
    audioPlayer.addEventListener("ended", syncPlayIcons);
    audioPlayer.addEventListener("loadedmetadata", () => {
      playBtn.disabled = false;
      timeTxt.textContent = fmtTime(audioPlayer.currentTime) + " / " + fmtTime(audioPlayer.duration);
    });
    audioPlayer.addEventListener("timeupdate", () => {
      const dur = audioPlayer.duration || 0;
      const pct = dur > 0 ? Math.min(100, (audioPlayer.currentTime / dur) * 100) : 0;
      scrubFill.style.width = pct + "%";
      timeTxt.textContent = fmtTime(audioPlayer.currentTime) + " / " + fmtTime(dur);
    });
    function seekAt(clientX) {
      const dur = audioPlayer.duration;
      if (!dur || !isFinite(dur)) return;
      const rect = scrubTrack.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      audioPlayer.currentTime = ratio * dur;
    }
    let draggingScrub = false;
    scrubTrack.addEventListener("pointerdown", (e) => { draggingScrub = true; seekAt(e.clientX); });
    window.addEventListener("pointermove", (e) => { if (draggingScrub) seekAt(e.clientX); });
    window.addEventListener("pointerup", () => { draggingScrub = false; });

    function loadIntoPlayer(url, filename) {
      audioPlayer.src = url;
      playBtn.disabled = false;
      scrubFill.style.width = "0%";
      downloadLink.href = url;
      downloadLink.download = filename;
      downloadLink.classList.remove("disabled");
    }

    // History drawer
    histToggle.addEventListener("click", () => {
      const open = historyList.classList.toggle("open");
      histArrow.textContent = open ? "▴" : "▾";
    });
    function renderHistory() {
      historyCount.textContent = String(auditionHistory.length);
      historyList.innerHTML = "";
      if (!auditionHistory.length) {
        const empty = document.createElement("div");
        empty.className = "hist-empty";
        empty.textContent = IS_ZH ? "生成后的音频将暂存于此。" : "Generated clips appear here.";
        historyList.appendChild(empty);
        return;
      }
      auditionHistory.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = "hist-row";
        const meta = document.createElement("div");
        meta.className = "hist-meta";
        const t1 = document.createElement("div");
        t1.className = "hist-text";
        t1.textContent = item.previewText;
        const t2 = document.createElement("div");
        t2.className = "hist-sub";
        t2.textContent = item.charId + ":" + item.emotion + " · " + item.fmt.toUpperCase() + " · " + item.dur + " · " + item.time;
        meta.appendChild(t1);
        meta.appendChild(t2);

        const acts = document.createElement("div");
        acts.className = "hist-actions";
        const pBtn = document.createElement("button");
        pBtn.type = "button";
        pBtn.className = "ghost-btn";
        pBtn.style.padding = "4px 8px";
        pBtn.textContent = IS_ZH ? "播放" : "Play";
        pBtn.addEventListener("click", () => {
          loadIntoPlayer(item.url, item.filename);
          audioPlayer.play().catch(() => {});
          setStatus((IS_ZH ? "回放：" : "Replaying: ") + item.filename, "ok");
        });
        const dBtn = document.createElement("button");
        dBtn.type = "button";
        dBtn.className = "text-btn";
        dBtn.textContent = IS_ZH ? "删除" : "Del";
        dBtn.addEventListener("click", () => {
          const removed = auditionHistory.splice(idx, 1)[0];
          if (removed && removed.url && removed.url !== currentBlobUrl) URL.revokeObjectURL(removed.url);
          renderHistory();
        });
        acts.appendChild(pBtn);
        acts.appendChild(dBtn);
        row.appendChild(meta);
        row.appendChild(acts);
        historyList.appendChild(row);
      });
    }
    function pushHistory(entry) {
      auditionHistory.unshift(entry);
      while (auditionHistory.length > 5) {
        const old = auditionHistory.pop();
        if (old && old.url && old.url !== currentBlobUrl) URL.revokeObjectURL(old.url);
      }
      renderHistory();
    }

    // API settings (localStorage)
    function saveApiCfg() {
      try {
        localStorage.setItem(LS_API_KEY, JSON.stringify({
          base_url: apiBaseUrl.value.trim(),
          api_key: apiKey.value,
          model: apiModel.value.trim(),
        }));
      } catch (_) {}
    }
    function loadApiCfg() {
      try {
        const cfg = JSON.parse(localStorage.getItem(LS_API_KEY) || "{}");
        if (cfg.base_url) apiBaseUrl.value = cfg.base_url;
        if (cfg.api_key) apiKey.value = cfg.api_key;
        if (cfg.model) apiModel.value = cfg.model;
      } catch (_) {}
    }
    [apiBaseUrl, apiKey, apiModel].forEach((el) => {
      el.addEventListener("input", saveApiCfg);
      el.addEventListener("change", saveApiCfg);
    });
    clearApiBtn.addEventListener("click", () => {
      apiBaseUrl.value = ""; apiKey.value = ""; apiModel.value = "";
      try { localStorage.removeItem(LS_API_KEY); } catch (_) {}
      setTransStatus(IS_ZH ? "已清空本地翻译 API 设置。" : "Cleared local API settings.");
    });

    async function refreshModels(silent) {
      const base = apiBaseUrl.value.trim();
      if (!base) { if (!silent) setTransStatus(IS_ZH ? "请先填写 Base URL。" : "Enter Base URL first.", "err"); return; }
      fetchModelsBtn.disabled = true;
      try {
        const headers = apiKey.value.trim() ? { "X-API-Key": apiKey.value.trim() } : {};
        const res = await fetch("/translate/models?base_url=" + encodeURIComponent(base), { headers });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
        const models = data.models || [];
        modelSuggestions.innerHTML = "";
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m;
          modelSuggestions.appendChild(opt);
        }
        if (!apiModel.value.trim() && models.length) { apiModel.value = models[0]; saveApiCfg(); }
        if (!silent) setTransStatus(IS_ZH ? ("已拉取 " + models.length + " 个模型。") : ("Fetched " + models.length + " models."), "ok");
      } catch (err) {
        if (!silent) setTransStatus((IS_ZH ? "拉取失败：" : "Fetch failed: ") + err.message, "err");
      } finally { fetchModelsBtn.disabled = false; }
    }
    fetchModelsBtn.addEventListener("click", () => refreshModels(false));

    async function loadTranslateDefaults() {
      loadApiCfg();
      try {
        const res = await fetch("/translate/defaults");
        if (!res.ok) return;
        const data = await res.json();
        for (const p of (data.presets || [])) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ghost-btn";
          btn.style.padding = "4px 10px";
          btn.textContent = p.label;
          btn.addEventListener("click", () => {
            apiBaseUrl.value = p.base_url || "";
            apiKey.value = "";
            if (p.model) apiModel.value = p.model;
            saveApiCfg();
            setTransStatus((IS_ZH ? "已填入预设：" : "Preset: ") + p.label, "ok");
            refreshModels(true);
          });
          presetBar.insertBefore(btn, clearApiBtn);
        }
      } catch (_) {}
    }

    // Translate / Polish independent toggle pills
    function syncTranslatePills() {
      const hasCard = Boolean((charactersMap[charSelect.value] || {}).style_card_loaded);
      if (!hasCard) doPolish = false;
      pillPolish.classList.toggle("disabled", !hasCard);
      pillPolish.disabled = !hasCard;
      polishReasonTag.style.display = hasCard ? "none" : "inline";

      pillTranslate.classList.toggle("is-checked", doTranslate);
      pillTranslate.setAttribute("aria-pressed", String(doTranslate));
      pillPolish.classList.toggle("is-checked", doPolish && hasCard);
      pillPolish.setAttribute("aria-pressed", String(doPolish && hasCard));

      const t = doTranslate, p = doPolish && hasCard;
      if (t && p) {
        transBtn.textContent = IS_ZH ? "翻译并填入台词" : "Translate, Polish & Fill";
        transBtn.disabled = false; copyPromptBtn.disabled = false;
      } else if (t) {
        transBtn.textContent = IS_ZH ? "仅翻译并填入" : "Translate & Fill";
        transBtn.disabled = false; copyPromptBtn.disabled = false;
      } else if (p) {
        transBtn.textContent = IS_ZH ? "仅精修并填入" : "Polish & Fill";
        transBtn.disabled = false; copyPromptBtn.disabled = false;
      } else {
        transBtn.textContent = IS_ZH ? "请至少选择一项" : "Select an option";
        transBtn.disabled = true; copyPromptBtn.disabled = true;
        setTransStatus(IS_ZH ? "请至少开启「翻译为日语」或「文风精修」。" : "Enable Translate or Style-Card Polish.", "err");
      }
    }
    pillTranslate.addEventListener("click", () => { doTranslate = !doTranslate; syncTranslatePills(); });
    pillPolish.addEventListener("click", () => { if (!pillPolish.disabled) { doPolish = !doPolish; syncTranslatePills(); } });

    async function copyTextFallback(str) {
      if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(str); return; }
      const ta = document.createElement("textarea");
      ta.value = str; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select(); document.execCommand("copy"); document.body.removeChild(ta);
    }

    copyPromptBtn.addEventListener("click", async () => {
      const src = zhInput.value.trim();
      if (!src) { setTransStatus(IS_ZH ? "请先输入中文台词或日语草稿。" : "Enter source text first.", "err"); return; }
      copyPromptBtn.disabled = true;
      try {
        const res = await fetch("/translate/prompt", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ character: charSelect.value, zh_text: src, emotion: emotionSelect.value, do_translate: doTranslate, do_polish: doPolish }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
        await copyTextFallback(data.prompt || "");
        setTransStatus(IS_ZH ? "已复制配音 Prompt，可直接粘贴给任意对话大模型。" : "Copied prompt for any chat LLM.", "ok");
      } catch (err) {
        setTransStatus((IS_ZH ? "复制失败：" : "Copy failed: ") + err.message, "err");
      } finally { syncTranslatePills(); }
    });

    transBtn.addEventListener("click", async () => {
      const src = zhInput.value.trim();
      if (!src) { setTransStatus(IS_ZH ? "请先输入中文台词或日语草稿。" : "Enter source text first.", "err"); return; }
      const payload = { character: charSelect.value, zh_text: src, emotion: emotionSelect.value, do_translate: doTranslate, do_polish: doPolish };
      if (apiBaseUrl.value.trim()) payload.base_url = apiBaseUrl.value.trim();
      if (apiKey.value.trim()) payload.api_key = apiKey.value.trim();
      if (apiModel.value.trim()) payload.model = apiModel.value.trim();
      transBtn.disabled = true;
      setTransStatus(IS_ZH ? "正在处理……" : "Processing…");
      try {
        const res = await fetch("/translate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        const data = await res.json();
        if (!res.ok) { if (res.status === 400) apiDrawer.classList.add("open"); throw new Error(data.detail || ("HTTP " + res.status)); }
        textInput.value = data.ja_text || "";
        updateCharCount();
        activateTab("target");
        flashHero();
        setTransStatus((IS_ZH ? "已填入日文台词（" : "Synced to Target Script (") + data.elapsed_s + "s)", "ok");
      } catch (err) {
        setTransStatus((IS_ZH ? "处理失败：" : "Failed: ") + err.message, "err");
      } finally { syncTranslatePills(); }
    });

    // Health, Characters, Emotions
    async function refreshHealth() {
      try {
        const res = await fetch("/health");
        if (!res.ok) throw new Error("bad status");
        const h = await res.json();
        connDot.classList.remove("off");
        const vram = h.vram_alloc_mib != null ? (" · " + h.vram_alloc_mib + " MiB") : "";
        healthText.textContent = (IS_ZH ? "已就绪 · " : "Ready · ") + (h.active_character || "-") + vram;
      } catch (_) {
        connDot.classList.add("off");
        healthText.textContent = IS_ZH ? "未连接" : "Offline";
      }
    }

    async function loadEmotionsFor(charId) {
      const res = await fetch("/emotions?character=" + encodeURIComponent(charId));
      if (!res.ok) return;
      const data = await res.json();
      emotionSelect.innerHTML = "";
      for (const p of (data.presets || [])) {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.label || p.name;
        emotionSelect.appendChild(opt);
      }
      if (data.default_emotion) emotionSelect.value = data.default_emotion;
    }

    async function onCharacterChanged(fillDefault) {
      const cid = charSelect.value;
      const c = charactersMap[cid];
      if (!c) return;
      charDesc.textContent = c.description || cid;
      const hasCard = Boolean(c.style_card_loaded);
      styleBadge.disabled = !hasCard;
      styleBadgeTxt.textContent = hasCard ? (IS_ZH ? "文风卡" : "Style card") : (IS_ZH ? "无文风卡" : "No card");
      outputDirHint.textContent = c.output_dir || ("outputs/" + cid + "_tts/");
      doPolish = hasCard;
      syncTranslatePills();
      if (fillDefault && c.default_text) {
        textInput.value = c.default_text;
        updateCharCount();
      }
      await loadEmotionsFor(cid);
    }

    async function loadCharacters() {
      try {
        const res = await fetch("/characters");
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        charactersMap = {};
        charSelect.innerHTML = "";
        for (const c of (data.characters || [])) {
          charactersMap[c.id] = c;
          const opt = document.createElement("option");
          opt.value = c.id;
          opt.textContent = c.weights_ok ? c.display_name : (c.display_name + (IS_ZH ? "（缺权重）" : " (no weights)"));
          opt.disabled = !c.weights_ok;
          charSelect.appendChild(opt);
        }
        if (data.default_character && charactersMap[data.default_character]) {
          charSelect.value = data.default_character;
        }
        await onCharacterChanged(true);
      } catch (err) {
        charDesc.textContent = (IS_ZH ? "加载角色失败：" : "Failed to load: ") + err.message;
      }
    }
    charSelect.addEventListener("change", () => onCharacterChanged(true));

    fillSampleBtn.addEventListener("click", () => {
      const c = charactersMap[charSelect.value];
      textInput.value = (c && c.default_text) ? c.default_text : "……こんにちは。今日はいい天気ですね。少し休憩しませんか？";
      updateCharCount();
      flashHero();
    });

    // Style Card Modal
    styleBadge.addEventListener("click", async () => {
      if (styleBadge.disabled) return;
      const cid = charSelect.value;
      styleCardTitle.textContent = (IS_ZH ? "文风卡 · " : "Style Card · ") + ((charactersMap[cid] || {}).display_name || cid);
      styleCardContent.textContent = IS_ZH ? "加载中……" : "Loading…";
      styleCardStatus.textContent = "";
      loadedStyleCardText = "";
      styleCardModal.showModal();
      try {
        const res = await fetch("/style-card?character=" + encodeURIComponent(cid));
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
        loadedStyleCardText = data.content || "";
        styleCardContent.textContent = loadedStyleCardText || (IS_ZH ? "（内容为空）" : "(empty)");
      } catch (err) {
        styleCardContent.textContent = (IS_ZH ? "加载失败：" : "Failed: ") + err.message;
      }
    });
    closeStyleCardBtn.addEventListener("click", () => styleCardModal.close());
    styleCardModal.addEventListener("click", (e) => { if (e.target === styleCardModal) styleCardModal.close(); });
    copyStyleCardBtn.addEventListener("click", async () => {
      if (!loadedStyleCardText) return;
      try {
        await copyTextFallback(loadedStyleCardText);
        styleCardStatus.textContent = IS_ZH ? "已复制。" : "Copied.";
        styleCardStatus.className = "msg-line ok";
      } catch (err) {
        styleCardStatus.textContent = err.message;
        styleCardStatus.className = "msg-line err";
      }
    });

    // Temp Reference Override Modal
    openRefBtn.addEventListener("click", () => refModal.showModal());
    closeRefModalBtn.addEventListener("click", () => refModal.close());
    doneRefModalBtn.addEventListener("click", () => refModal.close());
    refModal.addEventListener("click", (e) => { if (e.target === refModal) refModal.close(); });

    overrideRefFile.addEventListener("change", () => {
      const f = overrideRefFile.files && overrideRefFile.files[0];
      if (!f) {
        overrideAudioB64 = ""; overrideAudioName = "";
        openRefBtn.classList.remove("active-dot");
        openRefTxt.textContent = IS_ZH ? "临时参考音频" : "Temp Ref";
        overrideRefStatus.textContent = IS_ZH ? "当前使用 YAML 默认参考。" : "Using YAML default reference.";
        overrideRefStatus.className = "msg-line";
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        overrideAudioB64 = String(reader.result || "");
        overrideAudioName = f.name || "override.wav";
        openRefBtn.classList.add("active-dot");
        openRefTxt.textContent = IS_ZH ? "已覆盖参考" : "Ref Override";
        overrideRefStatus.textContent = (IS_ZH ? "已加载：" : "Loaded: ") + overrideAudioName;
        overrideRefStatus.className = "msg-line ok";
      };
      reader.onerror = () => {
        overrideAudioB64 = ""; overrideAudioName = "";
        overrideRefStatus.textContent = IS_ZH ? "读取文件失败。" : "Failed to read file.";
        overrideRefStatus.className = "msg-line err";
      };
      reader.readAsDataURL(f);
    });
    clearOverrideRefBtn.addEventListener("click", () => {
      overrideRefFile.value = "";
      overridePromptText.value = "";
      overrideAudioB64 = "";
      overrideAudioName = "";
      openRefBtn.classList.remove("active-dot");
      openRefTxt.textContent = IS_ZH ? "临时参考音频" : "Temp Ref";
      overrideRefStatus.textContent = IS_ZH ? "已恢复默认 YAML 参考。" : "Restored default YAML reference.";
      overrideRefStatus.className = "msg-line";
    });

    // Streaming WAV Helpers
    function finalizeWavHeader(rawBytes) {
      const buf = rawBytes.slice(0);
      if (buf.length < 44) return buf;
      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      dv.setUint32(4, buf.length - 8, true);
      dv.setUint32(40, buf.length - 44, true);
      return buf;
    }
    function concatUint8(chunks) {
      const total = chunks.reduce((acc, c) => acc + c.length, 0);
      const out = new Uint8Array(total);
      let offset = 0;
      for (const c of chunks) { out.set(c, offset); offset += c.length; }
      return out;
    }
    function fmtNow() { return new Date().toTimeString().slice(0, 8); }

    async function handleStreamResponse(res, fmt, charId, emotion, previewText, tStart) {
      const chunkCount = res.headers.get("X-Chunk-Count") || "?";
      const sampleRate = Number(res.headers.get("X-Sample-Rate") || "48000");
      const reader = res.body.getReader();
      const rawChunks = [];
      let totalBytes = 0, ttfa = null, playCtx = null, nextTime = 0, headerConsumed = false;
      let pcmRemainder = new Uint8Array(0), totalPcmSamples = 0;
      if (fmt === "wav") {
        try {
          if (activeAudioCtx) activeAudioCtx.close().catch(() => {});
          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) { playCtx = new AC({ sampleRate }); activeAudioCtx = playCtx; }
        } catch (_) {}
      }
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || !value.length) continue;
        rawChunks.push(value);
        totalBytes += value.length;
        if (ttfa === null && (fmt !== "wav" || totalBytes > 44)) {
          ttfa = (performance.now() - tStart) / 1000;
          setMetrics([["TTFA", ttfa.toFixed(2) + "s"], [IS_ZH ? "分块" : "Chunks", chunkCount]]);
          setStatus(IS_ZH ? ("首句到达（TTFA " + ttfa.toFixed(2) + "s），正在播放…") : ("First chunk (TTFA " + ttfa.toFixed(2) + "s)…"));
        }
        if (playCtx && fmt === "wav") {
          let pcmSlice = value;
          if (!headerConsumed) {
            if (totalBytes <= 44) continue;
            pcmSlice = value.slice(Math.max(0, 44 - (totalBytes - value.length)));
            headerConsumed = true;
          }
          const combined = concatUint8([pcmRemainder, pcmSlice]);
          const usableLen = combined.length - (combined.length % 2);
          pcmRemainder = combined.slice(usableLen);
          if (usableLen > 0) {
            const sampleCount = usableLen / 2;
            const dv = new DataView(combined.buffer, combined.byteOffset, usableLen);
            const buf = playCtx.createBuffer(1, sampleCount, sampleRate);
            const ch = buf.getChannelData(0);
            for (let i = 0; i < sampleCount; i++) ch[i] = dv.getInt16(i * 2, true) / 32768.0;
            const src = playCtx.createBufferSource();
            src.buffer = buf; src.connect(playCtx.destination);
            const startAt = Math.max(playCtx.currentTime + 0.02, nextTime);
            src.start(startAt); nextTime = startAt + buf.duration;
            totalPcmSamples += sampleCount;
          }
        }
      }
      const totalSec = (performance.now() - tStart) / 1000;
      const merged = concatUint8(rawChunks);
      const finalBytes = fmt === "wav" ? finalizeWavHeader(merged) : merged;
      const mimeMap = { wav: "audio/wav", mp3: "audio/mpeg", ogg: "audio/ogg" };
      const blob = new Blob([finalBytes], { type: mimeMap[fmt] || "application/octet-stream" });
      const url = URL.createObjectURL(blob);
      currentBlobUrl = url;
      const filename = charId + "_" + emotion + "_stream." + fmt;
      loadIntoPlayer(url, filename);
      if (fmt !== "wav" || !playCtx) audioPlayer.play().catch(() => {});
      const durStr = (fmt === "wav" && totalPcmSamples > 0) ? ((totalPcmSamples / sampleRate).toFixed(2) + "s") : "-";
      setMetrics([
        ["TTFA", ttfa != null ? (ttfa.toFixed(2) + "s") : "-"],
        [IS_ZH ? "分块" : "Chunks", chunkCount],
        [IS_ZH ? "耗时" : "Total", totalSec.toFixed(2) + "s"],
        [IS_ZH ? "大小" : "Size", (finalBytes.length / 1024).toFixed(1) + " KB"],
      ]);
      pushHistory({ url, filename, charId, emotion, fmt, dur: durStr, previewText: previewText.slice(0, 32), time: fmtNow() });
      setStatus(IS_ZH ? "流式生成完成。" : "Stream complete.", "ok");
    }

    // Generate
    genBtn.addEventListener("click", async () => {
      const text = textInput.value.trim();
      if (!text) {
        activateTab("target");
        textInput.focus();
        setStatus(IS_ZH ? "请先输入要合成的日文台词。" : "Enter target dialogue first.", "err");
        return;
      }
      const payload = {
        character: charSelect.value,
        text,
        emotion: emotionSelect.value,
        response_format: selectedFormat,
        speed: Number(speedRange.value),
        stream: isStreaming,
        save_file: !isStreaming && isSaveFile,
      };
      if (seedInput.value.trim() !== "") payload.seed = Number(seedInput.value.trim());
      if (overrideAudioB64) {
        const refTxt = overridePromptText.value.trim();
        if (!refTxt) { refModal.showModal(); setStatus(IS_ZH ? "使用临时参考音频时请填写对应参考文本。" : "Enter matching transcript for override audio.", "err"); return; }
        payload.override_ref_audio_b64 = overrideAudioB64;
        payload.override_ref_filename = overrideAudioName || "override.wav";
        payload.override_prompt_text = refTxt;
      }
      genBtn.disabled = true;
      genBtn.classList.add("is-busy");
      genBtn.textContent = isStreaming ? (IS_ZH ? "流式生成中…" : "Streaming…") : (IS_ZH ? "正在合成…" : "Synthesizing…");
      setMetrics([]);
      setStatus(isStreaming ? (IS_ZH ? "等待首句生成…" : "Waiting for first chunk…") : (IS_ZH ? "正在推理…" : "Running inference…"));
      const tStart = performance.now();
      try {
        const res = await fetch("/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || ("HTTP " + res.status));
        }
        if (isStreaming) {
          await handleStreamResponse(res, selectedFormat, payload.character, payload.emotion, text, tStart);
        } else {
          const blob = await res.blob();
          const url = URL.createObjectURL(blob);
          currentBlobUrl = url;
          const usedChar = res.headers.get("X-Character") || payload.character;
          const usedFmt = res.headers.get("X-Format") || selectedFormat;
          const elapsed = res.headers.get("X-Elapsed-Seconds") || "?";
          const dur = res.headers.get("X-Duration-Seconds") || "?";
          const tier = res.headers.get("X-Hit-Tier") || "?";
          const maxSil = res.headers.get("X-Max-Silence-Sec") || "?";
          const usedSeed = res.headers.get("X-Seed") || "?";
          const saved = res.headers.get("X-Saved") === "true";
          const savedPath = res.headers.get("X-Saved-Path") ? decodeURIComponent(res.headers.get("X-Saved-Path")) : "";
          const parts = savedPath ? savedPath.split(/[/\\]/) : [];
          const filename = parts.length ? parts[parts.length - 1] : (usedChar + "_" + payload.emotion + "_" + usedSeed + "." + usedFmt);
          loadIntoPlayer(url, filename);
          audioPlayer.play().catch(() => {});
          setMetrics([
            [IS_ZH ? "耗时" : "Total", elapsed + "s"],
            [IS_ZH ? "时长" : "Duration", dur + "s"],
            ["Tier", tier],
            [IS_ZH ? "静音" : "Max Sil", maxSil + "s"],
            [IS_ZH ? "大小" : "Size", (blob.size / 1024).toFixed(1) + " KB"],
          ]);
          pushHistory({ url, filename, charId: usedChar, emotion: payload.emotion, fmt: usedFmt, dur: dur + "s", previewText: text.slice(0, 32), time: fmtNow() });
          setStatus(saved && savedPath ? ((IS_ZH ? "已保存：" : "Saved: ") + savedPath) : (IS_ZH ? "完成（未落盘）。" : "Done (not saved to disk)."), "ok");
        }
        refreshHealth();
      } catch (err) {
        setStatus((IS_ZH ? "失败：" : "Error: ") + err.message, "err");
      } finally {
        genBtn.disabled = false;
        genBtn.classList.remove("is-busy");
        syncParamsUI();
      }
    });

    syncParamsUI();
    refreshHealth();
    loadCharacters();
    loadTranslateDefaults();
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(content=HTML_PAGE)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")
