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
            chunk_seed = seed + idx * 17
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
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPT-SoVITS Multi-Character TTS Workbench</title>
  <style>
    :root {
      --bg: #f3f5fa; --card: #ffffff; --surface: #f8f9fc;
      --text: #181c26; --muted: #647084; --border: #e1e5ee;
      --accent: #4f46e5; --accent-hover: #4338ca; --accent-soft: #eef2ff;
      --ok: #067647; --ok-soft: #ecfdf3;
      --warn: #b54708; --warn-soft: #fffaeb; --warn-border: #fedf89;
      --err: #b42318; --shadow: 0 12px 36px rgba(15, 23, 42, 0.07);
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0e1118; --card: #161b26; --surface: #111620;
        --text: #edf1f8; --muted: #94a0b8; --border: #272f40;
        --accent: #6366f1; --accent-hover: #818cf8; --accent-soft: #1f2540;
        --ok: #34d399; --ok-soft: rgba(52, 211, 153, 0.12);
        --warn: #fbbf24; --warn-soft: rgba(251, 191, 36, 0.1); --warn-border: rgba(251, 191, 36, 0.3);
        --err: #f87171; --shadow: 0 14px 40px rgba(0, 0, 0, 0.35);
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg); color: var(--text);
      display: flex; justify-content: center; padding: 26px 16px 40px;
      line-height: 1.45;
    }
    .app { width: 100%; max-width: 820px; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 18px; padding: 24px 26px; box-shadow: var(--shadow);
    }
    .header {
      display: flex; align-items: flex-start; justify-content: space-between;
      gap: 14px; flex-wrap: wrap; margin-bottom: 18px;
      padding-bottom: 16px; border-bottom: 1px solid var(--border);
    }
    .header h1 { margin: 0 0 4px; font-size: 21px; font-weight: 700; letter-spacing: -0.01em; }
    .subtitle { margin: 0; font-size: 12.5px; color: var(--muted); }
    .status-pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 500;
      background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); }
    .section {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px 16px; margin-bottom: 14px;
    }
    .section-accent { background: var(--accent-soft); }
    .section-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
    .section-title { font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    label { display: block; font-size: 12.5px; font-weight: 600; margin-bottom: 6px; color: var(--text); }
    textarea, select, input[type="number"], input[type="text"], input[type="password"] {
      width: 100%; padding: 9px 12px; font-size: 14px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--card); color: var(--text); outline: none;
    }
    textarea:focus, select:focus, input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12); }
    textarea { min-height: 76px; resize: vertical; line-height: 1.55; }
    #textInput { min-height: 106px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .grid-3 { display: grid; grid-template-columns: 1fr 0.9fr 1.3fr; gap: 12px; align-items: start; }
    .char-meta { font-size: 12px; color: var(--muted); margin-top: 8px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--card); border: 1px solid var(--border); color: var(--muted); }
    .badge.ok { color: var(--ok); background: var(--ok-soft); border-color: transparent; }
    button.badge { padding: 3px 9px; font-size: 11px; font-weight: 600; border-radius: 999px; cursor: pointer; }
    button.badge:disabled { opacity: 0.55; cursor: not-allowed; }
    dialog.modal {
      width: min(760px, 92vw); max-height: 84vh; border: 1px solid var(--border);
      border-radius: 16px; padding: 0; background: var(--card); color: var(--text);
      box-shadow: var(--shadow);
    }
    dialog.modal::backdrop { background: rgba(10, 14, 24, 0.5); }
    .modal-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 14px 18px; border-bottom: 1px solid var(--border); }
    .modal-head h2 { margin: 0; font-size: 15px; font-weight: 700; }
    .modal-body { padding: 14px 18px; max-height: 62vh; overflow: auto; }
    .modal-body pre { margin: 0; white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; line-height: 1.6; color: var(--text); }
    .modal-foot { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 18px; border-top: 1px solid var(--border); }
    .override-panel { margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border); }
    .override-panel summary { font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; user-select: none; }
    .override-grid { display: grid; grid-template-columns: 1fr 1.2fr; gap: 10px; margin-top: 10px; align-items: end; }
    @media (max-width: 640px) { .override-grid { grid-template-columns: 1fr; } }
    .translate-actions { display: flex; gap: 10px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
    .translate-status { font-size: 12px; color: var(--muted); flex: 1; min-width: 160px; }
    .translate-status.ok { color: var(--ok); }
    .translate-status.err { color: var(--err); }
    details.api-settings { margin-top: 10px; border-top: 1px dashed var(--border); padding-top: 10px; }
    details.api-settings summary { font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; user-select: none; }
    .preset-bar { display: flex; gap: 6px; flex-wrap: wrap; margin: 10px 0 8px; }
    .chip-btn { padding: 4px 10px; font-size: 11.5px; font-weight: 500; border-radius: 999px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; }
    .chip-btn:hover { border-color: var(--accent); color: var(--accent); }
    .settings-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 8px; }
    .settings-grid .full { grid-column: 1 / -1; }
    .inline-model-row { display: flex; gap: 6px; }
    .inline-model-row input { flex: 1; }
    .speed-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
    .speed-header label { margin-bottom: 0; }
    .speed-val { font-variant-numeric: tabular-nums; font-size: 12px; font-weight: 700; color: var(--accent); }
    .speed-row { display: flex; align-items: center; gap: 8px; padding: 8px 10px; border-radius: 10px; border: 1px solid var(--border); background: var(--card); }
    input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; margin: 0; }
    .toggles-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
    .toggle-item { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 9px 12px; border-radius: 10px; background: var(--card); border: 1px solid var(--border); font-size: 12.5px; cursor: pointer; margin: 0; font-weight: 500; }
    .toggle-item.disabled { opacity: 0.55; cursor: not-allowed; }
    .toggle-item input { width: 17px; height: 17px; accent-color: var(--accent); margin: 0; cursor: pointer; }
    .notice { display: none; margin-top: 10px; padding: 9px 12px; border-radius: 10px; font-size: 12px; line-height: 1.5; background: var(--warn-soft); border: 1px solid var(--warn-border); color: var(--warn); }
    .notice.show { display: block; }
    .actions { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
    button, .btn-link { appearance: none; border: none; border-radius: 10px; padding: 10px 18px; font-size: 14px; font-weight: 600; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; }
    #transBtn { background: var(--card); color: var(--accent); border: 1px solid var(--accent); padding: 7px 13px; font-size: 12.5px; }
    #genBtn { flex: 1; background: var(--accent); color: #fff; min-height: 42px; }
    #genBtn:hover:not(:disabled) { background: var(--accent-hover); }
    #genBtn:disabled, #transBtn:disabled { opacity: 0.6; cursor: wait; }
    .btn-link { background: var(--card); color: var(--text); border: 1px solid var(--border); min-height: 42px; }
    .btn-link:hover:not(.disabled) { border-color: var(--accent); color: var(--accent); }
    .btn-link.disabled { pointer-events: none; opacity: 0.45; }
    audio { width: 100%; height: 40px; margin-top: 4px; }
    .metrics { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .metric-chip { padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-variant-numeric: tabular-nums; background: var(--card); border: 1px solid var(--border); color: var(--muted); }
    .metric-chip strong { color: var(--text); font-weight: 600; }
    .status { margin-top: 10px; font-size: 12.5px; line-height: 1.5; color: var(--muted); white-space: pre-wrap; word-break: break-all; }
    .status.ok { color: var(--ok); }
    .status.err { color: var(--err); }
    @media (max-width: 640px) { .card { padding: 18px; } .grid-2, .grid-3, .settings-grid, .toggles-bar { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main class="app">
    <div class="card">
      <header class="header">
        <div>
          <h1>Multi-Character GPT-SoVITS TTS Workbench</h1>
          <p class="subtitle">v4 LoRA + runtime v5 Vocoder (48 kHz) · OpenAI-compatible <code>/v1/audio/speech</code></p>
        </div>
        <div class="status-pill"><span class="status-dot"></span><span id="healthText">Connecting…</span></div>
      </header>

      <section class="section section-accent">
        <div class="grid-2">
          <div>
            <label for="charSelect">Character (characters/*.yaml)</label>
            <select id="charSelect"></select>
          </div>
          <div>
            <label for="emotionSelect">Emotion Preset</label>
            <select id="emotionSelect"></select>
          </div>
        </div>
        <div class="char-meta">
          <span id="charDesc">Loading characters…</span>
          <button type="button" class="badge" id="styleBadge" disabled>No style card</button>
        </div>
        <details class="override-panel" id="overrideRefPanel">
          <summary>Temporary Reference Audio Override (optional, does not modify YAML)</summary>
          <div class="override-grid">
            <div>
              <label for="overrideRefFile">Local reference audio (.wav / .mp3 / .ogg)</label>
              <input id="overrideRefFile" type="file" accept=".wav,.mp3,.ogg,.flac,audio/*" style="font-size:12px;padding:6px 8px;background:var(--card);border:1px solid var(--border);border-radius:10px;width:100%;" />
            </div>
            <div>
              <label for="overridePromptText">Matching reference transcript</label>
              <input id="overridePromptText" type="text" placeholder="Enter the exact text spoken in the reference clip" />
            </div>
          </div>
          <div class="translate-actions" style="margin-top:8px;">
            <button type="button" class="chip-btn" id="clearOverrideRefBtn">Clear & Restore Default</button>
            <span id="overrideRefStatus" class="translate-status">Using YAML default emotion reference audio.</span>
          </div>
        </details>
      </section>

      <section class="section">
        <div class="section-head"><span class="section-title">Optional Translation / Voice-Acting Polish</span></div>
        <textarea id="zhInput" placeholder="Enter source text or a Japanese draft…"></textarea>
        <div class="preset-bar" style="margin:8px 0 6px;align-items:center;">
          <label class="chip-btn" style="display:inline-flex;align-items:center;gap:6px;margin:0;cursor:pointer;">
            <input id="chkTranslate" type="checkbox" checked style="width:auto;margin:0;accent-color:var(--accent);" />
            <span>Translate to Japanese</span>
          </label>
          <label class="chip-btn" id="chkPolishLabel" style="display:inline-flex;align-items:center;gap:6px;margin:0;cursor:pointer;">
            <input id="chkPolish" type="checkbox" checked style="width:auto;margin:0;accent-color:var(--accent);" />
            <span>Style-Card Polish</span>
          </label>
          <span id="polishReasonTag" class="badge" style="display:none;">Style card required</span>
        </div>
        <div class="translate-actions">
          <button id="transBtn" type="button">Translate & Polish</button>
          <button id="copyPromptBtn" type="button" class="chip-btn" style="padding:7px 12px;font-size:12.5px;">Copy Prompt</button>
          <span id="transStatus" class="translate-status">No API key? Click Copy Prompt and paste into any chat LLM.</span>
        </div>
        <details class="api-settings" id="apiSettingsPanel">
          <summary>Translation API Settings (OpenAI-compatible)</summary>
          <div class="preset-bar" id="presetBar">
            <button type="button" class="chip-btn" id="clearApiBtn">Clear Local Settings</button>
          </div>
          <div class="settings-grid">
            <div class="full">
              <label for="apiBaseUrl">Base URL</label>
              <input id="apiBaseUrl" type="text" placeholder="http://127.0.0.1:1234/v1" />
            </div>
            <div>
              <label for="apiKey">API Key (optional for local)</label>
              <input id="apiKey" type="password" placeholder="Stored only in browser localStorage" autocomplete="off" />
            </div>
            <div>
              <label for="apiModel">Model</label>
              <div class="inline-model-row">
                <input id="apiModel" type="text" list="modelSuggestions" placeholder="Model ID" />
                <button type="button" class="chip-btn" id="fetchModelsBtn">Fetch</button>
              </div>
              <datalist id="modelSuggestions"></datalist>
            </div>
          </div>
        </details>
      </section>

      <section class="section">
        <div class="section-head">
          <span class="section-title">Synthesis</span>
          <button type="button" class="chip-btn" id="fillSampleBtn">Fill Sample Line</button>
        </div>
        <label for="textInput">Target Text</label>
        <textarea id="textInput" placeholder="Enter target dialogue line…"></textarea>

        <div class="grid-3" style="margin-top: 12px;">
          <div>
            <label for="formatSelect">Output Format</label>
            <select id="formatSelect">
              <option value="wav" selected>WAV (48 kHz lossless)</option>
              <option value="mp3">MP3 (compressed)</option>
              <option value="ogg">OGG (Vorbis)</option>
            </select>
          </div>
          <div>
            <label for="seedInput">Seed (blank = random)</label>
            <input id="seedInput" type="number" min="0" max="2147483647" placeholder="Random" />
          </div>
          <div>
            <div class="speed-header">
              <label for="speedRange">Speed</label>
              <span class="speed-val" id="speedValue">1.00x</span>
            </div>
            <div class="speed-row">
              <input id="speedRange" type="range" min="0.5" max="2.0" step="0.05" value="1.0" />
              <button type="button" class="chip-btn" id="speedResetBtn">Reset</button>
            </div>
          </div>
        </div>

        <div class="toggles-bar">
          <label class="toggle-item" for="streamToggle">
            <span>Streaming output (<code>stream=true</code>)</span>
            <input id="streamToggle" type="checkbox" />
          </label>
          <label class="toggle-item" id="saveToggleLabel" for="saveToggle">
            <span>Save to <code id="outputDirHint">outputs/</code></span>
            <input id="saveToggle" type="checkbox" checked />
          </label>
        </div>

        <div class="notice" id="oggStreamNotice">
          Note: Native browser <code>&lt;audio&gt;</code> has limited support for chained OGG streams. Audio will be smoothly buffered for playback and download; switch to <strong>WAV</strong> for live sentence-by-sentence playback.
        </div>

        <div class="actions">
          <button id="genBtn" type="button">Synthesize</button>
          <a id="downloadLink" class="btn-link disabled" download="tts.wav">Download WAV</a>
        </div>
      </section>

      <section class="section" style="margin-bottom: 0;">
        <div class="section-head"><span class="section-title">Preview & Telemetry</span></div>
        <audio id="audioPlayer" controls preload="none"></audio>
        <div class="metrics" id="metricsBar"></div>
        <div id="statusText" class="status">Ready.</div>
      </section>
    </div>
  </main>

  <dialog id="styleCardModal" class="modal">
    <div class="modal-head">
      <h2 id="styleCardTitle">Style Card</h2>
      <button type="button" class="chip-btn" id="closeStyleCardBtn">Close</button>
    </div>
    <div class="modal-body">
      <pre id="styleCardContent">Loading…</pre>
    </div>
    <div class="modal-foot">
      <span id="styleCardStatus" class="translate-status"></span>
      <button type="button" class="chip-btn" id="copyStyleCardBtn" style="padding:6px 14px;font-size:12.5px;">Copy Style Card</button>
    </div>
  </dialog>

  <script>
    const LS_KEY = "gsv_multi_tts_translate_cfg_v1";
    const healthText = document.getElementById("healthText");
    const charSelect = document.getElementById("charSelect");
    const emotionSelect = document.getElementById("emotionSelect");
    const charDesc = document.getElementById("charDesc");
    const styleBadge = document.getElementById("styleBadge");
    const styleCardModal = document.getElementById("styleCardModal");
    const styleCardTitle = document.getElementById("styleCardTitle");
    const styleCardContent = document.getElementById("styleCardContent");
    const styleCardStatus = document.getElementById("styleCardStatus");
    const closeStyleCardBtn = document.getElementById("closeStyleCardBtn");
    const copyStyleCardBtn = document.getElementById("copyStyleCardBtn");
    const overrideRefFile = document.getElementById("overrideRefFile");
    const overridePromptText = document.getElementById("overridePromptText");
    const clearOverrideRefBtn = document.getElementById("clearOverrideRefBtn");
    const overrideRefStatus = document.getElementById("overrideRefStatus");
    const outputDirHint = document.getElementById("outputDirHint");

    const zhInput = document.getElementById("zhInput");
    const chkTranslate = document.getElementById("chkTranslate");
    const chkPolish = document.getElementById("chkPolish");
    const chkPolishLabel = document.getElementById("chkPolishLabel");
    const polishReasonTag = document.getElementById("polishReasonTag");
    const transBtn = document.getElementById("transBtn");
    const copyPromptBtn = document.getElementById("copyPromptBtn");
    const fillSampleBtn = document.getElementById("fillSampleBtn");
    const transStatus = document.getElementById("transStatus");
    const presetBar = document.getElementById("presetBar");
    const clearApiBtn = document.getElementById("clearApiBtn");
    const apiBaseUrl = document.getElementById("apiBaseUrl");
    const apiKey = document.getElementById("apiKey");
    const apiModel = document.getElementById("apiModel");
    const fetchModelsBtn = document.getElementById("fetchModelsBtn");
    const modelSuggestions = document.getElementById("modelSuggestions");

    const textInput = document.getElementById("textInput");
    const formatSelect = document.getElementById("formatSelect");
    const seedInput = document.getElementById("seedInput");
    const speedRange = document.getElementById("speedRange");
    const speedValue = document.getElementById("speedValue");
    const speedResetBtn = document.getElementById("speedResetBtn");
    const streamToggle = document.getElementById("streamToggle");
    const saveToggle = document.getElementById("saveToggle");
    const saveToggleLabel = document.getElementById("saveToggleLabel");
    const oggStreamNotice = document.getElementById("oggStreamNotice");

    const genBtn = document.getElementById("genBtn");
    const downloadLink = document.getElementById("downloadLink");
    const audioPlayer = document.getElementById("audioPlayer");
    const metricsBar = document.getElementById("metricsBar");
    const statusText = document.getElementById("statusText");

    let charactersMap = {};
    let currentBlobUrl = null;
    let activeAudioCtx = null;
    let overrideAudioB64 = "";
    let overrideAudioName = "";
    let loadedStyleCardText = "";

    function setStatus(msg, cls = "") { statusText.textContent = msg; statusText.className = "status" + (cls ? " " + cls : ""); }
    function setTransStatus(msg, cls = "") { transStatus.textContent = msg; transStatus.className = "translate-status" + (cls ? " " + cls : ""); }
    function setMetrics(items) {
      metricsBar.innerHTML = "";
      for (const [k, v] of items) {
        const chip = document.createElement("span");
        chip.className = "metric-chip";
        chip.innerHTML = `${k}: <strong>${v}</strong>`;
        metricsBar.appendChild(chip);
      }
    }
    function syncControlState() {
      const fmt = formatSelect.value, isStream = streamToggle.checked;
      saveToggle.disabled = isStream;
      saveToggleLabel.classList.toggle("disabled", isStream);
      genBtn.textContent = isStream ? "Stream Synthesize" : "Synthesize";
      downloadLink.textContent = `Download ${fmt.toUpperCase()}`;
      oggStreamNotice.classList.toggle("show", isStream && fmt === "ogg");
    }

    speedRange.addEventListener("input", () => { speedValue.textContent = `${Number(speedRange.value).toFixed(2)}x`; });
    speedResetBtn.addEventListener("click", () => { speedRange.value = "1.0"; speedValue.textContent = "1.00x"; });
    formatSelect.addEventListener("change", syncControlState);
    streamToggle.addEventListener("change", syncControlState);

    function saveApiCfg() { try { localStorage.setItem(LS_KEY, JSON.stringify({ base_url: apiBaseUrl.value.trim(), api_key: apiKey.value, model: apiModel.value.trim() })); } catch (_) {} }
    function loadApiCfg() { try { const cfg = JSON.parse(localStorage.getItem(LS_KEY) || "{}"); if (cfg.base_url) apiBaseUrl.value = cfg.base_url; if (cfg.api_key) apiKey.value = cfg.api_key; if (cfg.model) apiModel.value = cfg.model; } catch (_) {} }
    [apiBaseUrl, apiKey, apiModel].forEach((el) => { el.addEventListener("input", saveApiCfg); el.addEventListener("change", saveApiCfg); });
    clearApiBtn.addEventListener("click", () => { apiBaseUrl.value = ""; apiKey.value = ""; apiModel.value = ""; try { localStorage.removeItem(LS_KEY); } catch (_) {} setTransStatus("Cleared local API settings."); });

    async function refreshHealth() {
      try {
        const res = await fetch("/health"); if (!res.ok) return;
        const h = await res.json();
        healthText.textContent = `Ready · ${h.active_character || "-"}${h.vram_alloc_mib != null ? " · " + h.vram_alloc_mib + " MiB" : ""}`;
      } catch (_) { healthText.textContent = "Offline"; }
    }

    async function refreshModels(silent = false) {
      const base = apiBaseUrl.value.trim(); if (!base) return;
      fetchModelsBtn.disabled = true;
      try {
        const headers = apiKey.value.trim() ? { "X-API-Key": apiKey.value.trim() } : {};
        const res = await fetch(`/translate/models?base_url=${encodeURIComponent(base)}`, { headers });
        const data = await res.json(); if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        modelSuggestions.innerHTML = "";
        for (const m of (data.models || [])) { const o = document.createElement("option"); o.value = m; modelSuggestions.appendChild(o); }
        if (!apiModel.value.trim() && (data.models || []).length) { apiModel.value = data.models[0]; saveApiCfg(); }
        if (!silent) setTransStatus(`Fetched ${(data.models || []).length} models.`, "ok");
      } catch (err) { if (!silent) setTransStatus(`Fetch failed: ${err.message}`, "err"); }
      finally { fetchModelsBtn.disabled = false; }
    }
    fetchModelsBtn.addEventListener("click", () => refreshModels(false));

    async function loadTranslateDefaults() {
      loadApiCfg();
      try {
        const data = await (await fetch("/translate/defaults")).json();
        for (const p of (data.presets || [])) {
          const btn = document.createElement("button");
          btn.type = "button"; btn.className = "chip-btn"; btn.textContent = p.label;
          btn.addEventListener("click", () => { apiBaseUrl.value = p.base_url || ""; apiKey.value = ""; if (p.model) apiModel.value = p.model; saveApiCfg(); refreshModels(true); });
          presetBar.insertBefore(btn, clearApiBtn);
        }
      } catch (_) {}
    }

    async function loadEmotionsFor(cid) {
      const data = await (await fetch(`/emotions?character=${encodeURIComponent(cid)}`)).json();
      emotionSelect.innerHTML = "";
      for (const p of (data.presets || [])) { const o = document.createElement("option"); o.value = p.name; o.textContent = p.label || p.name; emotionSelect.appendChild(o); }
      if (data.default_emotion) emotionSelect.value = data.default_emotion;
    }

    function updateTranslateModeUI() {
      const hasCard = Boolean((charactersMap[charSelect.value] || {}).style_card_loaded);
      chkPolish.disabled = !hasCard;
      chkPolishLabel.style.opacity = hasCard ? "1" : "0.55";
      chkPolishLabel.style.cursor = hasCard ? "pointer" : "not-allowed";
      polishReasonTag.style.display = hasCard ? "none" : "inline-flex";
      if (!hasCard) chkPolish.checked = false;

      const t = chkTranslate.checked;
      const p = chkPolish.checked && hasCard;
      if (t && p) {
        transBtn.textContent = "Translate & Polish";
        transBtn.disabled = false;
        copyPromptBtn.disabled = false;
      } else if (t) {
        transBtn.textContent = "Translate Only";
        transBtn.disabled = false;
        copyPromptBtn.disabled = false;
      } else if (p) {
        transBtn.textContent = "Polish Only";
        transBtn.disabled = false;
        copyPromptBtn.disabled = false;
      } else {
        transBtn.textContent = "Select an option";
        transBtn.disabled = true;
        copyPromptBtn.disabled = true;
        setTransStatus("Select at least one of Translate or Style-Card Polish.", "err");
      }
    }
    chkTranslate.addEventListener("change", updateTranslateModeUI);
    chkPolish.addEventListener("change", updateTranslateModeUI);

    async function onCharacterChanged() {
      const c = charactersMap[charSelect.value]; if (!c) return;
      charDesc.textContent = c.description || c.id;
      const hasCard = Boolean(c.style_card_loaded);
      styleBadge.disabled = !hasCard;
      styleBadge.classList.toggle("ok", hasCard);
      styleBadge.textContent = hasCard ? "Style card loaded (view)" : "No style card";
      outputDirHint.textContent = c.output_dir || `outputs/${c.id}_tts/`;
      zhInput.placeholder = c.zh_placeholder || "Enter source text or a Japanese draft…";
      chkPolish.checked = hasCard;
      updateTranslateModeUI();
      if (c.default_text) textInput.value = c.default_text;
      await loadEmotionsFor(c.id);
    }

    styleBadge.addEventListener("click", async () => {
      if (styleBadge.disabled) return;
      const cid = charSelect.value;
      styleCardTitle.textContent = `Style Card · ${(charactersMap[cid] || {}).display_name || cid}`;
      styleCardContent.textContent = "Loading…";
      styleCardStatus.textContent = "";
      loadedStyleCardText = "";
      styleCardModal.showModal();
      try {
        const res = await fetch(`/style-card?character=${encodeURIComponent(cid)}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        loadedStyleCardText = data.content || "";
        styleCardContent.textContent = loadedStyleCardText || "(empty style card)";
      } catch (err) { styleCardContent.textContent = `Failed to load: ${err.message}`; }
    });
    closeStyleCardBtn.addEventListener("click", () => styleCardModal.close());
    styleCardModal.addEventListener("click", (e) => { if (e.target === styleCardModal) styleCardModal.close(); });
    copyStyleCardBtn.addEventListener("click", async () => {
      if (!loadedStyleCardText) return;
      try {
        await copyTextFallback(loadedStyleCardText);
        styleCardStatus.textContent = "Style card copied.";
        styleCardStatus.className = "translate-status ok";
      } catch (err) { styleCardStatus.textContent = `Copy failed: ${err.message}`; styleCardStatus.className = "translate-status err"; }
    });

    overrideRefFile.addEventListener("change", () => {
      const f = overrideRefFile.files && overrideRefFile.files[0];
      if (!f) { overrideAudioB64 = ""; overrideAudioName = ""; overrideRefStatus.textContent = "Using YAML default emotion reference audio."; overrideRefStatus.className = "translate-status"; return; }
      const reader = new FileReader();
      reader.onload = () => {
        overrideAudioB64 = String(reader.result || "");
        overrideAudioName = f.name || "override.wav";
        overrideRefStatus.textContent = `Override loaded: ${overrideAudioName} (enter matching transcript)`;
        overrideRefStatus.className = "translate-status ok";
      };
      reader.onerror = () => { overrideAudioB64 = ""; overrideAudioName = ""; overrideRefStatus.textContent = "Failed to read file."; overrideRefStatus.className = "translate-status err"; };
      reader.readAsDataURL(f);
    });
    clearOverrideRefBtn.addEventListener("click", () => {
      overrideRefFile.value = ""; overridePromptText.value = ""; overrideAudioB64 = ""; overrideAudioName = "";
      overrideRefStatus.textContent = "Override cleared. Using YAML default reference.";
      overrideRefStatus.className = "translate-status";
    });

    async function loadCharacters() {
      const data = await (await fetch("/characters")).json();
      charactersMap = {}; charSelect.innerHTML = "";
      for (const c of (data.characters || [])) {
        charactersMap[c.id] = c;
        const o = document.createElement("option");
        o.value = c.id; o.textContent = c.weights_ok ? c.display_name : `${c.display_name} (weights missing)`;
        o.disabled = !c.weights_ok; charSelect.appendChild(o);
      }
      if (data.default_character && charactersMap[data.default_character]) charSelect.value = data.default_character;
      await onCharacterChanged();
    }
    charSelect.addEventListener("change", onCharacterChanged);

    fillSampleBtn.addEventListener("click", () => {
      const c = charactersMap[charSelect.value];
      textInput.value = (c && c.default_text) ? c.default_text : "……こんにちは。今日はいい天気ですね。少し休憩しませんか？";
      setStatus("Sample line filled. Click Synthesize to preview.", "ok");
    });

    async function copyTextFallback(str) {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(str);
        return;
      }
      const ta = document.createElement("textarea");
      ta.value = str;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }

    copyPromptBtn.addEventListener("click", async () => {
      const src = zhInput.value.trim(); if (!src) { setTransStatus("Enter source text or a Japanese draft first.", "err"); return; }
      copyPromptBtn.disabled = true;
      try {
        const res = await fetch("/translate/prompt", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            character: charSelect.value, zh_text: src, emotion: emotionSelect.value,
            do_translate: chkTranslate.checked, do_polish: chkPolish.checked,
          }),
        });
        const data = await res.json(); if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        await copyTextFallback(data.prompt || "");
        const modeMap = { translate_only: "Translate Only", polish_only: "Polish Only", translate_and_polish: "Translate & Polish" };
        setTransStatus(`Copied ${modeMap[data.mode] || data.mode} prompt (${data.emotion}).`, "ok");
      } catch (err) { setTransStatus(`Copy failed: ${err.message}`, "err"); }
      finally { updateTranslateModeUI(); }
    });

    transBtn.addEventListener("click", async () => {
      const zh = zhInput.value.trim(); if (!zh) { setTransStatus("Enter source text or a Japanese draft first.", "err"); return; }
      const payload = {
        character: charSelect.value, zh_text: zh, emotion: emotionSelect.value,
        do_translate: chkTranslate.checked, do_polish: chkPolish.checked,
      };
      if (apiBaseUrl.value.trim()) payload.base_url = apiBaseUrl.value.trim();
      if (apiKey.value.trim()) payload.api_key = apiKey.value.trim();
      if (apiModel.value.trim()) payload.model = apiModel.value.trim();
      transBtn.disabled = true; setTransStatus("Processing…");
      try {
        const res = await fetch("/translate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        const data = await res.json(); if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        textInput.value = data.ja_text || "";
        const modeMap = { translate_only: "Translate Only", polish_only: "Polish Only", translate_and_polish: "Translate & Polish" };
        setTransStatus(`${modeMap[data.mode] || data.mode} done · ${data.emotion} · ${data.model} · ${data.elapsed_s}s`, "ok");
      } catch (err) { setTransStatus(`Failed: ${err.message}`, "err"); }
      finally { updateTranslateModeUI(); }
    });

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
      let offset = 0; for (const c of chunks) { out.set(c, offset); offset += c.length; }
      return out;
    }

    async function handleStreamResponse(res, fmt, charId, emotion, tStart) {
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
        rawChunks.push(value); totalBytes += value.length;

        if (ttfa === null && (fmt !== "wav" || totalBytes > 44)) {
          ttfa = (performance.now() - tStart) / 1000;
          setMetrics([["Mode", "Stream"], ["Format", fmt.toUpperCase()], ["Chunks", chunkCount], ["TTFA", `${ttfa.toFixed(2)}s`]]);
          setStatus(fmt === "wav" ? `First chunk arrived (TTFA ${ttfa.toFixed(2)}s) — playing live…` : `First chunk arrived (TTFA ${ttfa.toFixed(2)}s) — buffering remaining chunks…`);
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

      if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
      currentBlobUrl = URL.createObjectURL(blob);
      audioPlayer.src = currentBlobUrl;
      if (fmt !== "wav" || !playCtx) audioPlayer.play().catch(() => {});

      downloadLink.href = currentBlobUrl;
      downloadLink.download = `${charId}_${emotion}_stream.${fmt}`;
      downloadLink.classList.remove("disabled");

      const metrics = [["Mode", "Stream"], ["Format", fmt.toUpperCase()], ["Chunks", chunkCount], ["TTFA", ttfa != null ? `${ttfa.toFixed(2)}s` : "-"], ["Total", `${totalSec.toFixed(2)}s`]];
      if (fmt === "wav" && totalPcmSamples > 0) metrics.push(["Duration", `${(totalPcmSamples / sampleRate).toFixed(2)}s`]);
      metrics.push(["Size", `${(finalBytes.length / 1024).toFixed(1)} KB`]);
      setMetrics(metrics);
      setStatus(`Stream complete · ${charId} · loaded into player for replay & download.`, "ok");
    }

    genBtn.addEventListener("click", async () => {
      const text = textInput.value.trim(); if (!text) { setStatus("Enter target text first.", "err"); return; }
      const fmt = formatSelect.value, isStream = streamToggle.checked;
      const payload = {
        character: charSelect.value, text, emotion: emotionSelect.value,
        response_format: fmt, speed: Number(speedRange.value),
        stream: isStream, save_file: !isStream && saveToggle.checked,
      };
      if (seedInput.value.trim() !== "") payload.seed = Number(seedInput.value.trim());
      if (overrideAudioB64) {
        const refTxt = overridePromptText.value.trim();
        if (!refTxt) { setStatus("Enter the matching reference transcript for the override audio.", "err"); return; }
        payload.override_ref_audio_b64 = overrideAudioB64;
        payload.override_ref_filename = overrideAudioName || "override.wav";
        payload.override_prompt_text = refTxt;
      }
      genBtn.disabled = true; genBtn.textContent = isStream ? "Streaming…" : "Synthesizing…";
      setMetrics([]);
      setStatus(isStream ? "Opening stream, waiting for first chunk…" : "Running inference…");
      const tStart = performance.now();

      try {
        const res = await fetch("/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.detail || `HTTP ${res.status}`); }
        if (isStream) {
          await handleStreamResponse(res, fmt, payload.character, payload.emotion, tStart);
        } else {
          const blob = await res.blob();
          if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
          currentBlobUrl = URL.createObjectURL(blob);
          const usedChar = res.headers.get("X-Character") || payload.character;
          const usedFmt = res.headers.get("X-Format") || fmt;
          const elapsed = res.headers.get("X-Elapsed-Seconds") || "?";
          const dur = res.headers.get("X-Duration-Seconds") || "?";
          const tier = res.headers.get("X-Hit-Tier") || "?";
          const maxSil = res.headers.get("X-Max-Silence-Sec") || "?";
          const usedSeed = res.headers.get("X-Seed") || "?";
          const savedPath = res.headers.get("X-Saved-Path") ? decodeURIComponent(res.headers.get("X-Saved-Path")) : "";
          audioPlayer.src = currentBlobUrl; audioPlayer.play().catch(() => {});
          downloadLink.href = currentBlobUrl;
          downloadLink.download = savedPath ? savedPath.split(/[/\\]/).pop() : `${usedChar}_${payload.emotion}_${usedSeed}.${usedFmt}`;
          downloadLink.classList.remove("disabled");
          setMetrics([["Format", usedFmt.toUpperCase()], ["Elapsed", `${elapsed}s`], ["Duration", `${dur}s`], ["Tier", tier], ["Max Sil", `${maxSil}s`], ["Seed", usedSeed]]);
          setStatus(savedPath ? `OK · Saved: ${savedPath}` : "OK · Streamed without saving to disk", "ok");
        }
        refreshHealth();
      } catch (err) { setStatus(`Error: ${err.message}`, "err"); }
      finally { genBtn.disabled = false; syncControlState(); }
    });

    syncControlState();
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
