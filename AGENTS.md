# AGENTS.md — Low-Cost Deterministic Deployment Guide

> Read this file first before exploring the repository. It defines the **exact 3-step pipeline** to deploy `gptsovits-v4lora-v5voc-kit` with zero edits to upstream `GPT-SoVITS/` source code.

## Hard Rules
- **Do NOT modify `GPT-SoVITS/` source code.**
- **Do NOT commit personal `characters/*.yaml`, local audio, or API keys.**
- Always set before running inference or training on Windows / RTX 50-series (`sm_120`):
  ```powershell
  $env:CUDAGraph = "0"
  $env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
  $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
  ```

## Recommended Directory Layout
```text
./GPT-SoVITS/                 # Unmodified upstream repo
./models/characters/<id>/     # Per-character GPT (.ckpt), v4 LoRA (.pth), refs/
./characters/<id>.yaml        # Copy from characters/example.yaml (gitignored)
./outputs/<id>_tts/           # Auto-saved outputs when save_file=true
```

## 3-Step Pipeline

### Step 1 — Environment Preflight
```powershell
python scripts/check_env.py --gsv-root ./GPT-SoVITS
```
Confirm Python 3.10, PyTorch CUDA (`sm_120`), required packages, and base model slots.

### Step 2 — Download Official Base Models (+ Optional Demo Weights)
Preview first with `--dry-run` (skips files that already exist locally):
```powershell
python scripts/download_models.py --gsv-root ./GPT-SoVITS --dry-run
```
Download base models (set `HF_ENDPOINT=https://hf-mirror.com` if needed):
```powershell
python scripts/download_models.py --gsv-root ./GPT-SoVITS --infer-only
```
Optional public demo weights (`WhiteSpirit/sinsemilla-gptsovits-v4`, `CC-BY-NC-SA 4.0`):
```powershell
python scripts/download_models.py --gsv-root ./GPT-SoVITS --with-demo sakuya,ginko
```

### Step 3 — Start Server & Smoke Check
1. Copy `characters/example.yaml` -> `characters/<id>.yaml` and fill local paths.
2. Start via `start_tts.bat` (or `python tts_api_server.py`).
3. Verify readiness & OpenAI compatibility:
   - `GET http://127.0.0.1:9880/health` -> `status: "ok"`
   - `GET http://127.0.0.1:9880/v1/models` -> `object: "list"`
   - `POST http://127.0.0.1:9880/v1/audio/speech` -> valid `audio/wav`, `audio/mpeg`, or `audio/ogg`

## Quick Error Lookup
| Error / Symptom | Fix |
| :--- | :--- |
| ~18s stall on unseen lengths (`sm_120`) | Set `CUDAGraph=0` and `parallel_infer=False, use_cuda_graph=False` |
| `UnpicklingError: Weights only load failed` | Set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` |
| Near-silent garbled audio (`~ -35 dBFS`) | Load base `s2Gv4.pth` in `TTS_Config`, then `init_vits_weights(lora)` |
| `vocoder.pth` missing on startup | Keep `gsv-v4-pretrained/vocoder.pth` on disk even when swapping `v5` vocoder |
| Single-GPU `s1_train.py` `gloo` crash | Launch via `scripts/launch_s1_single_gpu.py` |
| Long silence tail in `cut5` fallback | Already handled by Tier 4 early-stop cap + `compress_internal_silence` |

For full root-cause details, see [AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md).
