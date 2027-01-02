# gptsovits-v4lora-v5voc-kit

**English** | [简体中文](./README_zh.md)

Generic, reproducible **multi-character Japanese TTS fine-tuning & local deployment toolkit** for **GPT-SoVITS (`v4 LoRA` + runtime `v5` 48 kHz Vocoder)** targeting **Windows + NVIDIA RTX 50-series (Blackwell `sm_120`, 8 GB VRAM)** — with zero edits to upstream `GPT-SoVITS/` source code.

> **Research & Non-Commercial Notice**: Repository code and documentation are released under the **[MIT License](./LICENSE)**. **No game audio, dialogue transcripts, official base models, or copyrighted character assets are included.** Fine-tuned demo weights hosted on Hugging Face follow their own **`CC-BY-NC-SA 4.0`** license and are intended strictly for non-commercial technical research and personal study.

---

## Workflow Overview

```mermaid
flowchart LR
    A["Cleaned .list + 44.1 kHz WAVs"] --> B["mine_ref_audio.py<br/>(4-8s acoustic screening)"]
    A --> C["analyze_style_card.py<br/>(local register & style card)"]
    A --> D["GPT (s1v3) via launch_s1_single_gpu.py<br/>+ SoVITS v4 LoRA (rank 32)"]
    B --> E["characters/&lt;id&gt;.yaml"]
    C --> E
    D --> E
    E --> F["tts_api_server.py / start_tts.bat<br/>(Single-char VRAM hot-swap + Web UI / API)"]
```

---

## Architecture Choice (`v4 LoRA + v5 Vocoder`)

| Component | Weight / Source | Role |
| :--- | :--- | :--- |
| **GPT (T2S)** | Fine-tuned `s1v3.ckpt` | Semantic token prediction (tuned by **effective update steps**, not a fixed epoch) |
| **SoVITS Base** | Official `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz CFM acoustic backbone |
| **SoVITS LoRA** | Fine-tuned `v4` LoRA (`rank=32`, `e4`) | Speaker timbre adaptation without 32 kHz `v2Pro` buzz |
| **Vocoder** | Official `gsv-v5-pretrained/vocoder.pth` *(swapped at runtime)* | Same 194-key `Generator` topology as `v4`, loaded with `strict=True` for cleaner highs |

> **Keep `gsv-v4-pretrained/vocoder.pth` on disk**: Upstream `TTS.__init__` loads it during `v4` initialization before runtime replacement with `gsv-v5-pretrained/vocoder.pth`.

---

## Quickstart (Windows, Python 3.10 + CUDA 12.8)

> **AI Agent Quick Deploy**: Handing this repo to a coding agent? Point it directly at **[AGENTS.md](./AGENTS.md)** first for the low-cost 3-step deterministic pipeline (`check_env.py` → `download_models.py` → `start_tts.bat`).

### 1. Prepare upstream `GPT-SoVITS` & official base models
Clone [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) into `./GPT-SoVITS/` (do not modify upstream source), then run the one-click downloader (supports `HF_ENDPOINT=https://hf-mirror.com` and `--dry-run`):
```powershell
python scripts/download_models.py --gsv-root ./GPT-SoVITS --dry-run
python scripts/download_models.py --gsv-root ./GPT-SoVITS --infer-only
# Optional: also fetch public demo weights (WhiteSpirit/sinsemilla-gptsovits-v4)
python scripts/download_models.py --gsv-root ./GPT-SoVITS --with-demo sakuya,ginko
```
Recommended per-character layout:
```text
./models/characters/<id>/     # GPT (.ckpt), v4 LoRA (.pth), refs/
./characters/<id>.yaml        # Copy from characters/example.yaml (gitignored)
./outputs/<id>_tts/           # Auto-saved outputs when save_file=true
```

### 2. Run the environment & model health check
```powershell
$env:CUDAGraph = "0"   # Required on Blackwell sm_120 to avoid ~18s stalls
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

python scripts/check_env.py --gsv-root ./GPT-SoVITS
```

### 3. Add a character YAML config
Copy [characters/example.yaml](./characters/example.yaml) to `characters/<character_id>.yaml` and fill in your local GPT/LoRA weights, emotion reference WAVs (`4–8s`, never attenuated/normalized), and optional local style card path.
*(All `characters/*.yaml` files except `example.yaml` are gitignored automatically.)*

### 4. Launch the multi-character Web UI & OpenAI-compatible API
Double-click **`start_tts.bat`** (or run `python tts_api_server.py`). Once `/health` returns `200 OK`, your browser opens automatically at `http://127.0.0.1:9880`:

- **Web Workbench (`GET /`)**: Zero external CDN, light/dark adaptive UI with **Output Format (`wav`/`mp3`/`ogg`)**, **Speed slider (`0.5x–2.0x`)**, **Streaming toggle (`stream=true` with live Web Audio API playback for WAV + TTFA telemetry)**, **independent Translate & Style-Card Polish checkboxes**, **one-click Sample Line & Copy Prompt** (zero API key needed), **Style Card modal viewer**, and **Temporary Reference Audio Override** (no YAML edit, auto-cleaned).
- **Native Endpoints**: `GET /characters`, `GET /emotions?character=<id>`, `GET /style-card?character=<id>`, `POST /translate`, `POST /translate/prompt`, `POST /tts` (supports `wav`/`mp3`/`ogg`, `speed`, `stream`, `override_ref_audio_b64`).
- **OpenAI-Compatible Endpoints (SillyTavern / Open WebUI)**:
  - `GET /v1/models` — standard OpenAI model list (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` + loaded local character IDs).
  - `POST /v1/audio/speech` — accepts `input`, `voice` (`character` or `character:emotion`; OpenAI built-in names like `alloy`/`nova` safely fall back to default with `X-Voice-Fallback`), `response_format` (`wav`/`mp3`/`ogg`), `speed`, and `stream`.
  ```json
  {
    "model": "tts-1",
    "voice": "character:calm",
    "input": "……今日は少し冷えますね。",
    "response_format": "mp3",
    "speed": 1.0,
    "stream": false
  }
  ```
- **Quality & Streaming Guards**: Half-width punctuation normalization, Japanese quote-safe splitting with short-fragment merging, **punctuation-driven dynamic inter-sentence pauses** (`0.20–0.72s` with `±0.04s` jitter), DC-offset removal + `12 ms` cosine fade, Tier 4 `cut5` early-stop cap + `compress_internal_silence` (`<= 1.2s`), downward `-1.0 dBFS` peak ceiling, and `0.3s` tail trim.

---

## Benchmarks & Demo Weights

Verified on **NVIDIA RTX 5060 Laptop GPU (Blackwell `sm_120`, 8 GB VRAM)** using two characters from ***Tasogare no Sinsemilla*** (**《黄昏的禁忌之药》 / 《黄昏のシンセミア》**):

| Character | Register | Dataset Scale | Optimal GPT (`bs=4`) | Training Time (`1A + GPT + LoRA`) | Peak VRAM (Train / Infer) | Demo Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Minakami Sakuya**<br/>(皆神沙久耶 / 皆神 さくや) | Polite (`です/ます`) | `1,321` lines<br/>(`1.86 h`; `1,314` GPT-kept) | `e4` (`~1,316` steps) | `~24 min` *(SoVITS `v4 LoRA` `~18 min`)* | `~5.2 GiB` / `< 2.1 GiB` | [`sakuya/` on WhiteSpirit/sinsemilla-gptsovits-v4](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4/tree/main/sakuya) (`CC-BY-NC-SA 4.0`) |
| **Ginko**<br/>(银子 / 銀子) | Casual (`タメ口`) | `2,620` lines<br/>(`3.56 h`) | `e6` (`3,924` steps) | **`~59.3 min`** (`1A ~4.4m` / `GPT 6ep ~8.0m` / `LoRA 4ep ~46.9m`) | **`< 5.8 GiB`** / **`< 3.3 GiB`** | [`ginko/` on WhiteSpirit/sinsemilla-gptsovits-v4](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4/tree/main/ginko) (`CC-BY-NC-SA 4.0`) |

> **Hot-swap VRAM check**: Switching dynamically between two characters in `tts_api_server.py` keeps only one character's GPT + LoRA weights resident in VRAM (`~1.8 GiB` allocated / `~2.1–3.2 GiB` reserved) while reusing the `v5` vocoder.

---

## GPT Epoch Selection: Tune by Effective Update Steps

Do **not** hard-code `epoch=4` across characters. Under `batch_size=4`, GPT (`s1v3`) responsiveness depends strongly on **effective update steps**, corpus scale, and speaking-style variance:
- Smaller polite corpus (`1,321` lines, `~329` steps/epoch): **`e4` (`~1,316` steps)** peaked before later epochs (`e5+`, `e8`, `e12`) grew rigid.
- Larger casual corpus (`2,620` lines, `654` steps/epoch): **`e4` (`2,616` steps)** felt slightly under-tuned, while **`e6` (`3,924` steps)** delivered noticeably tighter pacing and stronger emotional tension.
- Always save checkpoints every `1–2` epochs (`e4`, `e6`, etc.) and pick via **in-character blind listening**.

---

## Decoupling Timbre from Persona: Local Style Cards

Fine-tuning captures **timbre and vocal habits**, whereas perceived *persona* depends heavily on the **linguistic register** of the input text (e.g., polite `です/ます` vs. casual `タメ口`). Testing a casual speaker with polite lines causes stiff prosody and persona mismatch even when the model trained cleanly.

Use the bundled scripts (keep generated cards local; never commit raw transcripts):
1. `python scripts/mine_ref_audio.py --list <train.list> --out-dir <out_dir> --top-k 5` — semi-automatic emotion-bucketed reference miner (`calm`/`warm`/`angry`/`cold`/`sad`; supports optional `--emotion-map` CSV/TSV/JSON Priority 1 + text/acoustic heuristic fallback, exports audition folders + TSV/JSON + ready-to-paste `emotions_snippet.yaml`).
2. `python scripts/analyze_style_card.py --list <train.list> --name "<Name>" --out <style_card.md>` — computes polite/casual ratios, pronoun tendencies, top sentence-final endings, and fillers into a Markdown style card for `/translate`.

---

## Toolkit Index

| Path | Description |
| :--- | :--- |
| [tts_api_server.py](./tts_api_server.py) | Multi-character FastAPI server & built-in single-page Web UI (`characters/*.yaml`) |
| [start_tts.bat](./start_tts.bat) / [start_tts.ps1](./start_tts.ps1) | One-click Windows launchers with `CUDAGraph=0` and auto browser open |
| [characters/example.yaml](./characters/example.yaml) | Sanitized character configuration template (`characters/*.yaml` gitignored) |
| [AGENTS.md](./AGENTS.md) | Low-cost deterministic 3-step deployment guide for AI coding agents |
| [scripts/download_models.py](./scripts/download_models.py) | One-click downloader for official base weights & optional demo weights (`HF_ENDPOINT`, `--dry-run`) |
| [scripts/check_env.py](./scripts/check_env.py) | Python, GPU (`sm_120` / `CUDAGraph=0`), env vars, packages & pretrained model checker |
| [scripts/mine_ref_audio.py](./scripts/mine_ref_audio.py) | Emotion-bucketed reference miner (`--emotion-map`, audition folders, `emotions_snippet.yaml`) |
| [scripts/analyze_style_card.py](./scripts/analyze_style_card.py) | Local Japanese style card draft generator from any `.list` file |
| [scripts/infer_v4lora_v5voc.py](./scripts/infer_v4lora_v5voc.py) | Standalone CLI/library inference engine (`max_silence_sec <= 1.5s` 4-tier guard + hot-swap) |
| [scripts/launch_s1_single_gpu.py](./scripts/launch_s1_single_gpu.py) | Windows single-GPU GPT (`s1_train.py`) launcher bypassing `DDPStrategy(gloo)` crash |
| [AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md) | Structured **Symptom -> Root Cause -> Deterministic Fix** playbook ([中文](./AGENT_TROUBLESHOOTING_zh.md)) |
| [configs/infer_template.yaml](./configs/infer_template.yaml) | Sanitized `TTS_Config` YAML template (`v4` base slot) |

---

## License

- **Code & Documentation**: [MIT License](./LICENSE).
- **Hugging Face Demo Weights** ([WhiteSpirit/sinsemilla-gptsovits-v4](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4), hosting both `sakuya/` and `ginko/`): **`CC-BY-NC-SA 4.0`** (non-commercial research and personal study only).
