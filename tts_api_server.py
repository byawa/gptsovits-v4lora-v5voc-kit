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
  POST /tts                     Synthesize speech -> audio/wav stream + metadata headers
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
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
import torch
import yaml
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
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


class TTSRequest(BaseModel):
    character: Optional[str] = Field(None, description="Character ID from GET /characters")
    text: str = Field(..., min_length=1, description="Target text to synthesize")
    emotion: Optional[str] = Field(None, description="Emotion preset name")
    seed: Optional[int] = Field(None, ge=0, le=2147483647, description="Optional random seed")
    save_file: bool = Field(True, description="Whether to persist WAV under outputs/{character}_tts/")


class TranslateRequest(BaseModel):
    character: Optional[str] = Field(None, description="Target character ID")
    zh_text: str = Field(..., min_length=1, description="Source dialogue line to translate/rewrite")
    emotion: Optional[str] = Field(None, description="Target emotion preset")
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


def _run_synthesis(
    char_cfg: Dict[str, Any],
    text: str,
    emotion: str,
    seed: int,
    save_file: bool,
) -> tuple[bytes, dict, str, str]:
    global _active_character_id
    if _engine is None:
        raise RuntimeError("TTS engine is not initialized")

    cid = char_cfg["id"]
    preset = char_cfg["emotions"][emotion]
    ref_wav = preset["ref_wav"]
    if not ref_wav or not Path(ref_wav).is_file():
        raise FileNotFoundError(f"Reference WAV missing for {cid}/{emotion}: {ref_wav}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ts}_{cid}_{emotion}_{seed}.wav"
    out_dir = Path(char_cfg["output_dir"])
    lang = char_cfg["language"]

    with _infer_lock:
        if _active_character_id != cid:
            _engine.switch_character(char_cfg["gpt_path"], char_cfg["lora_path"])
            _active_character_id = cid

        if save_file:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / filename
            counter = 1
            while out_path.exists():
                filename = f"{ts}_{cid}_{emotion}_{seed}_{counter}.wav"
                out_path = out_dir / filename
                counter += 1
            meta = _engine.synthesize(
                text=text,
                ref_wav=ref_wav,
                prompt_text=preset["prompt_text"],
                out_path=out_path,
                text_lang=lang,
                prompt_lang=lang,
                seed=seed,
                peak_limiter=True,
            )
            wav_bytes = out_path.read_bytes()
            saved_path_str = str(out_path)
        else:
            with tempfile.TemporaryDirectory(prefix=f"{cid}_tts_") as tmpdir:
                out_path = Path(tmpdir) / filename
                meta = _engine.synthesize(
                    text=text,
                    ref_wav=ref_wav,
                    prompt_text=preset["prompt_text"],
                    out_path=out_path,
                    text_lang=lang,
                    prompt_lang=lang,
                    seed=seed,
                    peak_limiter=True,
                )
                wav_bytes = out_path.read_bytes()
            saved_path_str = ""

    return wav_bytes, meta, saved_path_str, filename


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


@app.post("/translate")
async def translate_to_character_ja(req: TranslateRequest):
    char_cfg = _get_character(req.character)
    zh_text = req.zh_text.strip()
    if not zh_text:
        raise HTTPException(status_code=400, detail="zh_text must not be empty")

    emotion = (req.emotion or char_cfg["default_emotion"]).strip()
    env_base, env_key, env_model = _env_translate_defaults()
    base_url = _normalize_base_url((req.base_url or "").strip() or env_base)
    api_key = (req.api_key if req.api_key is not None and req.api_key.strip() != "" else env_key).strip()
    model = ((req.model or "").strip() or env_model)
    if not base_url:
        raise HTTPException(status_code=400, detail="Missing Base URL (set in UI or TRANSLATE_BASE_URL).")
    if not model:
        raise HTTPException(status_code=400, detail="Missing Model name (set in UI or TRANSLATE_MODEL).")

    style_card = _load_style_card(char_cfg)
    emo_info = char_cfg["emotions"].get(emotion) or {}
    emotion_hint = emo_info.get("hint") or f"Target emotion: {emotion}. Preserve the character's register."

    system_prompt = (
        f"You are a dialogue translator/rewriter for the character '{char_cfg['display_name']}'.\n"
        "Follow the style card below strictly and output ONLY the final natural Japanese line.\n\n"
        f"{style_card}\n\n"
        f"- Target emotion preset: `{emotion}`\n"
        f"- Delivery hint: {emotion_hint}\n"
        "- Output ONLY the target dialogue line with no explanations, romaji, or Markdown fences."
    )
    payload = {
        "model": model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Translate/rewrite for '{char_cfg['display_name']}' (emotion: {emotion}):\n{zh_text}"},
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
        "ja_text": ja_text,
        "emotion": emotion,
        "model": data.get("model") or model,
        "base_url": base_url,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.post("/tts")
async def synthesize_tts(req: TTSRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="TTS engine is still loading")
    char_cfg = _get_character(req.character)
    if not char_cfg["weights_ok"]:
        raise HTTPException(status_code=400, detail=f"Weights missing for character '{char_cfg['id']}'")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    emotion = (req.emotion or char_cfg["default_emotion"]).strip()
    if emotion not in char_cfg["emotions"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown emotion '{emotion}' for '{char_cfg['id']}'. Available: {list(char_cfg['emotions'].keys())}",
        )
    seed = req.seed if req.seed is not None else random.randint(1, 2147483647)
    try:
        wav_bytes, meta, saved_path, filename = await asyncio.to_thread(
            _run_synthesis, char_cfg, text, emotion, seed, req.save_file
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc

    encoded_saved_path = quote(saved_path, safe=":/\\-_.") if saved_path else ""
    encoded_filename = quote(filename, safe="-_.")
    headers = {
        "X-Character": char_cfg["id"],
        "X-Saved": "true" if req.save_file else "false",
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
        "Content-Disposition": f"inline; filename=\"{filename}\"; filename*=UTF-8''{encoded_filename}",
        "Cache-Control": "no-store",
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GPT-SoVITS Multi-Character TTS Workbench</title>
  <style>
    :root {
      --bg: #f6f7fb; --card: #ffffff; --text: #1f2430; --muted: #667085;
      --border: #dfe3ec; --accent: #4f46e5; --accent-hover: #4338ca;
      --accent-soft: #eef2ff; --ok: #067647; --err: #b42318; --panel: #f9fafc;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #11131a; --card: #191d27; --text: #eef1f7; --muted: #9aa4b8;
        --border: #2a3142; --accent: #6366f1; --accent-hover: #818cf8;
        --accent-soft: #232842; --ok: #34d399; --err: #f87171; --panel: #141821;
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); display: flex; justify-content: center; padding: 28px 16px; }
    .card { width: 100%; max-width: 740px; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 26px; box-shadow: 0 8px 30px rgba(16,24,40,0.06); height: fit-content; }
    h1 { margin: 0 0 6px; font-size: 22px; }
    .subtitle { margin: 0 0 18px; font-size: 13px; color: var(--muted); }
    .char-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 12px 14px; border-radius: 12px; background: var(--accent-soft); border: 1px solid var(--border); margin-bottom: 16px; }
    .char-desc { font-size: 12px; color: var(--muted); align-self: center; line-height: 1.45; }
    label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    textarea, select, input[type="number"], input[type="text"], input[type="password"] { width: 100%; padding: 9px 12px; font-size: 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); outline: none; }
    textarea { min-height: 84px; resize: vertical; }
    .translate-box { padding: 14px; border: 1px solid var(--border); border-radius: 12px; background: var(--panel); margin-bottom: 16px; }
    .translate-actions { display: flex; gap: 10px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
    .translate-status { font-size: 12px; color: var(--muted); flex: 1; }
    .translate-status.ok { color: var(--ok); }
    .translate-status.err { color: var(--err); }
    details.api-settings { margin-top: 10px; border-top: 1px dashed var(--border); padding-top: 10px; }
    details.api-settings summary { font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; }
    .preset-bar { display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0 8px; }
    .chip-btn { padding: 5px 10px; font-size: 12px; border-radius: 999px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; }
    .settings-grid, .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
    .settings-grid .full { grid-column: 1 / -1; }
    @media (max-width: 560px) { .char-bar, .row, .settings-grid { grid-template-columns: 1fr; } }
    .toggle-row { display: flex; align-items: center; justify-content: space-between; margin-top: 14px; padding: 10px 12px; border-radius: 10px; background: var(--accent-soft); font-size: 13px; }
    .actions { display: flex; gap: 10px; margin-top: 16px; }
    button, .btn-link { border: none; border-radius: 10px; padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; }
    #transBtn { background: var(--card); color: var(--accent); border: 1px solid var(--accent); padding: 8px 14px; font-size: 13px; }
    #genBtn { flex: 1; background: var(--accent); color: #fff; }
    #genBtn:disabled, #transBtn:disabled { opacity: 0.6; cursor: wait; }
    .btn-link { background: transparent; color: var(--text); border: 1px solid var(--border); }
    .btn-link.disabled { pointer-events: none; opacity: 0.45; }
    .player-box { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--border); }
    audio { width: 100%; margin-top: 8px; }
    .status { margin-top: 10px; font-size: 13px; line-height: 1.5; color: var(--muted); white-space: pre-wrap; word-break: break-all; }
    .status.ok { color: var(--ok); }
    .status.err { color: var(--err); }
    .inline-model-row { display: flex; gap: 6px; }
    .inline-model-row input { flex: 1; }
  </style>
</head>
<body>
  <main class="card">
    <h1>Multi-Character GPT-SoVITS TTS Workbench</h1>
    <p class="subtitle">v4 LoRA + runtime v5 Vocoder (48 kHz) · Single-character VRAM resident hot-swap</p>

    <section class="char-bar">
      <div>
        <label for="charSelect">Character (characters/*.yaml)</label>
        <select id="charSelect"></select>
      </div>
      <div class="char-desc" id="charDesc">Loading characters...</div>
    </section>

    <section class="translate-box">
      <label for="zhInput">Source Text (optional LLM translation/rewriting via style card)</label>
      <textarea id="zhInput" placeholder="Enter text to translate..."></textarea>
      <div class="translate-actions">
        <button id="transBtn" type="button">Translate with Style Card</button>
        <span id="transStatus" class="translate-status">Uses the selected character's local style card and emotion preset.</span>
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

    <div>
      <label for="textInput">Target Text</label>
      <textarea id="textInput" placeholder="Enter target dialogue line..."></textarea>
    </div>

    <div class="row">
      <div>
        <label for="emotionSelect">Emotion Preset</label>
        <select id="emotionSelect"></select>
      </div>
      <div>
        <label for="seedInput">Seed (blank = random)</label>
        <input id="seedInput" type="number" min="0" max="2147483647" placeholder="Random" />
      </div>
    </div>

    <label class="toggle-row" for="saveToggle">
      <span>Save output WAV to <code id="outputDirHint">outputs/</code></span>
      <input id="saveToggle" type="checkbox" checked />
    </label>

    <div class="actions">
      <button id="genBtn" type="button">Synthesize</button>
      <a id="downloadLink" class="btn-link disabled" download="tts.wav">Download WAV</a>
    </div>

    <div class="player-box">
      <label for="audioPlayer">Preview</label>
      <audio id="audioPlayer" controls preload="none"></audio>
      <div id="statusText" class="status">Ready.</div>
    </div>
  </main>

  <script>
    const LS_KEY = "gsv_multi_tts_translate_cfg_v1";
    const charSelect = document.getElementById("charSelect");
    const charDesc = document.getElementById("charDesc");
    const outputDirHint = document.getElementById("outputDirHint");
    const zhInput = document.getElementById("zhInput");
    const transBtn = document.getElementById("transBtn");
    const transStatus = document.getElementById("transStatus");
    const presetBar = document.getElementById("presetBar");
    const clearApiBtn = document.getElementById("clearApiBtn");
    const apiBaseUrl = document.getElementById("apiBaseUrl");
    const apiKey = document.getElementById("apiKey");
    const apiModel = document.getElementById("apiModel");
    const fetchModelsBtn = document.getElementById("fetchModelsBtn");
    const modelSuggestions = document.getElementById("modelSuggestions");
    const textInput = document.getElementById("textInput");
    const emotionSelect = document.getElementById("emotionSelect");
    const seedInput = document.getElementById("seedInput");
    const saveToggle = document.getElementById("saveToggle");
    const genBtn = document.getElementById("genBtn");
    const audioPlayer = document.getElementById("audioPlayer");
    const downloadLink = document.getElementById("downloadLink");
    const statusText = document.getElementById("statusText");
    let charactersMap = {};
    let currentBlobUrl = null;

    function setStatus(msg, cls = "") { statusText.textContent = msg; statusText.className = "status" + (cls ? " " + cls : ""); }
    function setTransStatus(msg, cls = "") { transStatus.textContent = msg; transStatus.className = "translate-status" + (cls ? " " + cls : ""); }
    function saveApiCfg() { try { localStorage.setItem(LS_KEY, JSON.stringify({ base_url: apiBaseUrl.value.trim(), api_key: apiKey.value, model: apiModel.value.trim() })); } catch (_) {} }
    function loadApiCfg() { try { const cfg = JSON.parse(localStorage.getItem(LS_KEY) || "{}"); if (cfg.base_url) apiBaseUrl.value = cfg.base_url; if (cfg.api_key) apiKey.value = cfg.api_key; if (cfg.model) apiModel.value = cfg.model; } catch (_) {} }
    [apiBaseUrl, apiKey, apiModel].forEach((el) => { el.addEventListener("input", saveApiCfg); el.addEventListener("change", saveApiCfg); });
    clearApiBtn.addEventListener("click", () => { apiBaseUrl.value = ""; apiKey.value = ""; apiModel.value = ""; try { localStorage.removeItem(LS_KEY); } catch (_) {} setTransStatus("Cleared local API settings."); });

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

    async function onCharacterChanged() {
      const c = charactersMap[charSelect.value]; if (!c) return;
      charDesc.textContent = `${c.description || ""}${c.style_card_loaded ? " · Style card loaded" : ""}`;
      outputDirHint.textContent = c.output_dir || `outputs/${c.id}_tts/`;
      zhInput.placeholder = c.zh_placeholder || "Enter text to translate...";
      if (c.default_text) textInput.value = c.default_text;
      await loadEmotionsFor(c.id);
    }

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

    transBtn.addEventListener("click", async () => {
      const zh = zhInput.value.trim(); if (!zh) { setTransStatus("Enter source text first.", "err"); return; }
      const payload = { character: charSelect.value, zh_text: zh, emotion: emotionSelect.value };
      if (apiBaseUrl.value.trim()) payload.base_url = apiBaseUrl.value.trim();
      if (apiKey.value.trim()) payload.api_key = apiKey.value.trim();
      if (apiModel.value.trim()) payload.model = apiModel.value.trim();
      transBtn.disabled = true; setTransStatus("Translating...");
      try {
        const res = await fetch("/translate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        const data = await res.json(); if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        textInput.value = data.ja_text || "";
        setTransStatus(`Done · ${data.model} · ${data.elapsed_s}s`, "ok");
      } catch (err) { setTransStatus(`Failed: ${err.message}`, "err"); }
      finally { transBtn.disabled = false; }
    });

    genBtn.addEventListener("click", async () => {
      const text = textInput.value.trim(); if (!text) { setStatus("Enter target text first.", "err"); return; }
      const payload = { character: charSelect.value, text, emotion: emotionSelect.value, save_file: saveToggle.checked };
      if (seedInput.value.trim() !== "") payload.seed = Number(seedInput.value.trim());
      genBtn.disabled = true; genBtn.textContent = "Synthesizing...";
      setStatus("Running inference...");
      try {
        const res = await fetch("/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.detail || `HTTP ${res.status}`); }
        const blob = await res.blob();
        if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
        currentBlobUrl = URL.createObjectURL(blob);
        const usedChar = res.headers.get("X-Character") || payload.character;
        const elapsed = res.headers.get("X-Elapsed-Seconds") || "?";
        const dur = res.headers.get("X-Duration-Seconds") || "?";
        const tier = res.headers.get("X-Hit-Tier") || "?";
        const maxSil = res.headers.get("X-Max-Silence-Sec") || "?";
        const usedSeed = res.headers.get("X-Seed") || "?";
        const savedPath = res.headers.get("X-Saved-Path") ? decodeURIComponent(res.headers.get("X-Saved-Path")) : "";
        audioPlayer.src = currentBlobUrl; audioPlayer.play().catch(() => {});
        downloadLink.href = currentBlobUrl;
        downloadLink.download = savedPath ? savedPath.split(/[/\\]/).pop() : `${usedChar}_${payload.emotion}_${usedSeed}.wav`;
        downloadLink.classList.remove("disabled");
        setStatus(`OK · ${usedChar} · ${elapsed}s · dur ${dur}s · tier ${tier} · max_sil ${maxSil}s · seed ${usedSeed}${savedPath ? "\nSaved: " + savedPath : ""}`, "ok");
      } catch (err) { setStatus(`Error: ${err.message}`, "err"); }
      finally { genBtn.disabled = false; genBtn.textContent = "Synthesize"; }
    });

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
