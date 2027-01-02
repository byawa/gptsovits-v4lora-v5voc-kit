# GPT-SoVITS Agent Troubleshooting & Deployment Playbook

**English** | [简体中文](./AGENT_TROUBLESHOOTING_zh.md)

> Structured engineering reference for AI agents and developers deploying **GPT-SoVITS** (`v2Pro` / `v4` LoRA / `v5` Vocoder) on **Windows + Python 3.10 + PyTorch 2.11+cu128 + RTX 50-series (Blackwell `sm_120`, 8 GB VRAM)** without modifying upstream `GPT-SoVITS/` source code.

---

## 1. Environment & Compatibility (Windows / Blackwell `sm_120`)

### 1.1 6–10× Inference Stall with CUDA Graphs on Blackwell (`sm_120`)
- **Symptom**: Enabling CUDA Graphs triggers a severe `~25s/it` stall in the synthesis stage on Windows RTX 5060 (`sm_120`), driving cold start to `35–41s` and average latency up **6–10×** (e.g., `v4 LoRA + v5 Vocoder`: `4.86s → 29.61s`; `v5turbo`: `2.47s → 26.45s`).
- **Root Cause**: `tools/acceleration.py` enables `torch_static_cuda_graph` (`AccelInference`) by default; on Blackwell `sm_120` + Windows (`torch 2.11+cu128`), graph capture/recompilation stalls synthesis across both `v4` and `v5`.
- **Deterministic Fix**:
  1. Permanently set environment variable **`CUDAGraph=0`** before importing `TTS_infer_pack`.
  2. Permanently pass **`parallel_infer=False, use_cuda_graph=False`** in every `tts.run(req)` call.
  3. Typical clean-line latency stays at normal hardware speed (`~1.8s` on `v5turbo`, `~3.6s` on `v4 LoRA + v5 Vocoder`). Note: `flash-attn` (`2.8.3.post2`) also ships no Windows wheel on PyPI, so leave `use_flash_attention=False` unless using a custom build.

### 1.2 PyTorch 2.6–2.11 `weights_only=True` Checkpoint Load Failures
- **Symptom**: `UnpicklingError: Weights only load failed` when loading older `.pth` / `.ckpt` weights containing numpy/OmegaConf/argparse globals.
- **Root Cause**: Newer PyTorch defaults `torch.load(..., weights_only=True)`.
- **Deterministic Fix**: Export **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`** in the process environment before starting training or inference.

### 1.3 Windows Single-GPU `s1_train.py` `DDPStrategy(gloo)` Crash (`0xC0000005`)
- **Symptom**: Stage 1B GPT training (`s1_train.py`) immediately crashes with Windows access violation `0xC0000005` during `all_reduce` / `gloo` initialization.
- **Root Cause**: Upstream `s1_train.py` unconditionally initializes `DDPStrategy(process_group_backend="gloo")` even for single-GPU Windows runs.
- **Deterministic Fix**: Launch `s1_train.py` via `scripts/launch_s1_single_gpu.py`, which monkey-patches `pytorch_lightning.strategies.DDPStrategy` -> `SingleDeviceStrategy(device="cuda:0")` and replaces `DistributedBucketSampler` with single-rank indexing (`rank=0, num_replicas=1`) in memory without editing upstream files.

### 1.4 Python 3.10 + No MSVC Build Tools + `torchcodec` Missing
- **Symptom**: `pyopenjtalk` / `opencc` fail to compile from source without MSVC Build Tools; `torchaudio.load()` fails on `cu128` due to missing `torchcodec`; `gradio` 3.36 + `gradio-client` 2.7 fails on `serializing`.
- **Deterministic Fix** (inside an isolated Python 3.10 venv, never Python 3.12/3.13):
  - Install prebuilt `pyopenjtalk-plus` instead of source `pyopenjtalk`; skip `--no-binary=opencc`.
  - Pin `gradio==3.50.2`, `gradio-client==0.6.1`, and `resampy==0.4.3`.
  - Provide a pure-Python `jieba_fast` shim delegating to `jieba` in `site-packages/jieba_fast/__init__.py` if `jieba_fast` wheel fails to build.
  - Add a `sitecustomize.py` fallback for `torchaudio.load` / `torchaudio.save` backed by `soundfile`.

### 1.5 High-Frequency Electronic Noise Floor in `v5turbo / v5dev` (No SoVITS FT)
- **Symptom**: Even with fine-tuned GPT weights, sensitive Japanese character voice acting synthesized with base `s2Gv5turbo.pth` (4-step distilled) or `s2Gv5dev.pth` (32-step undistilled, `CFG=1.30`) exhibits audible high-frequency electronic hiss/noise floor compared to fine-tuned `v4 LoRA`.
- **Root Cause**: Although `v5turbo / v5dev` reduce VRAM by `~1.16 GiB` (`~2.28 vs 3.46 GiB` alloc) without SoVITS LoRA training, skipping SoVITS adaptation leaves residual spectral/electronic artifacts in expressive speech—and 32-step `v5dev` is also slower (`~5.63s` vs `~3.63s` clean-line avg).
- **Deterministic Fix**: For high-fidelity Japanese character dubbing, stick to **`v4 LoRA + v5 Vocoder`** (runtime `strict=True` swap of `gsv-v5-pretrained/vocoder.pth` onto `s2Gv4.pth + LoRA`). Reserve `v5turbo / v5dev` only for low-VRAM drafts where noise floor is acceptable.

---

## 2. Runtime & Loading Traps (`TTS_infer_pack.TTS`)

### 2.1 `FileNotFoundError` for Relative Pretrained Paths on Import
- **Symptom**: `FileNotFoundError: .../<parent_dir>/GPT_SoVITS/pretrained_models/...` when running a script from outside `GPT-SoVITS/`.
- **Root Cause**: `TTS.py` captures `now_dir = os.getcwd()` **at module import time**. Calling `os.chdir(gsv_root)` inside `main()` after `from TTS_infer_pack.TTS import TTS` is already too late.
- **Deterministic Fix**: Always execute `os.chdir(gsv_root)` and prepend `gsv_root`, `gsv_root/GPT_SoVITS`, and `gsv_root/GPT_SoVITS/eres2net` to `sys.path` **before** importing `TTS_infer_pack.TTS`.

### 2.2 Passing a LoRA Path Directly into `TTS_Config` Destroys Audio (`RMS ~ -35 dBFS`)
- **Symptom**: Initializing `TTS_Config({"v4": {..., "vits_weights_path": "<lora_path>.pth"}})` logs `missing_keys=['enc_p.ssl_proj.weight', ...]` and outputs near-silent/garbled audio (`~ -35 dBFS`).
- **Root Cause**: `TTS_Config` overwrites `default_configs["v4"]["vits_weights_path"]` with the user-supplied path. When `init_vits_weights(lora_path)` runs, it loads `default_configs["v4"]["vits_weights_path"]` as the **base model** and then overlays the 258-key LoRA delta onto an uninitialized `SynthesizerTrnV3`.
- **Deterministic Fix**:
  1. Initialize `TTS_Config` and `TTS(cfg)` with `vits_weights_path` pointing to the **base model** (`gsv-v4-pretrained/s2Gv4.pth`).
  2. Immediately call `tts.init_vits_weights("<lora_checkpoint>.pth")` after `TTS(cfg)` finishes.

### 2.3 Runtime `v4 LoRA + v5 Vocoder` Swap (Zero Source Edits)
- **Symptom**: `v4 LoRA` has zero noise floor but slightly narrower upper bandwidth; `v5` zero-shot has high bandwidth but noticeably higher noise floor in intense/angry speech.
- **Root Cause**: `gsv-v4-pretrained/vocoder.pth` and `gsv-v5-pretrained/vocoder.pth` have different learned weights, yet share the exact same **194-key** HiFi-GAN `Generator` topology (`initial_channel=100`, `upsample_rates=[10, 6, 2, 2, 2]`).
- **Deterministic Fix**:
  1. Keep `gsv-v4-pretrained/vocoder.pth` on disk because `TTS(cfg)` loads it during `init_vocoder("v4")`.
  2. After `tts.init_vits_weights(lora_path)`, load `gsv-v5-pretrained/vocoder.pth` into `tts.vocoder` with `strict=True` (`<All keys matched successfully>`), then `.eval().half().to(device)`.

---

## 3. Inference Stability & Audio Quality Guards

### 3.1 `cut0` Multi-Sentence Silence Loops (`25–32s` Hung Generation)
- **Symptom**: Long or pause-heavy lines (e.g., `……ふぅ。やっと……`) under `text_split_method="cut0"` occasionally generate 20–28s of near-absolute silence in the middle of the utterance while still speaking the start and end.
- **Root Cause**: With `cut0` and default `repetition_penalty=1.35`, T2S (`sakuya-e4.ckpt`) can stall in a silent-frame token loop until hitting high token counts (`~765–1500`). Meanwhile `TTS.py` defaults `hz=50, max_sec=54` (`early_stop_num=2700`), wasting both T2S steps and 48 kHz CFM/vocoder time.
- **Deterministic Fix**:
  1. **Dynamic T2S Early-Stop Cap**: Since `self.configs.hz` is only used in `TTS.py` to compute `early_stop_num = hz * max_sec`, temporarily set `hz=25` (matching `25 Hz` semantic token rate) and `max_sec = ceil(max_allowed_dur) + 1` where `max_allowed_dur = max(12.0, effective_chars * 0.45)`.
  2. **Pre-Vocoder Abort Hook**: Wrap `tts.using_vocoder_synthesis` at instance level to raise an internal sentinel if `semantic_tokens.shape[-1] > limit_tokens`, skipping the entire 48 kHz CFM + vocoder decode. **Important**: `TTS.run()` catches exceptions inside synthesis and falls back to yielding 1s of zeros, so record an explicit abort flag on the wrapper instance instead of relying solely on exception propagation.
  3. **4-Tier Fallback Ladder**:
     - Tier 1: `cut0`, `rp=1.35`, `seed`
     - Tier 2: `cut0`, `rp=1.50`, `seed + 1`
     - Tier 3: `cut0`, `rp=1.50`, `seed + 2`
     - Tier 4 (hard fallback): `cut5`, `rp=1.35`, `seed` *(**keep** `hz/max_sec` early-stop cap and `_active_token_limit` active)*
  4. **Pure NumPy Guard + Best-Candidate Selection + Internal Silence Compression**: Reject outputs with consecutive silence (`50ms` RMS `< -45 dBFS`) `> 1.5s` (`max_silence_sec > 1.5s`), overall silence ratio `> 45%`, or `dur > max_allowed_dur`. If no tier passes cleanly, keep the candidate with the **smallest `max_consec_silence_s`** (never blindly overwrite with the last failed Tier 4 result). As a final safety net, `compress_internal_silence()` compresses abnormal internal dead-air runs (`> 1.2s`) smoothly down to `0.55s` with a `10 ms` cosine crossfade. Do **not** globally lock `rp=1.50`.

### 3.2 Streaming Pacing & Text Normalization
- **Fixed short inter-sentence pause sounds robotic**: Using a flat `0.14s` pause between streamed chunks feels rushed and mechanical. Use **punctuation-driven dynamic pauses** with `±0.04s` random jitter:
  - Ellipsis / newline (`……` / `\n`): `0.58–0.72s`
  - Exclamation / question (`！` / `？`): `0.45–0.55s`
  - Standard period (`。`): `0.38–0.48s`
  - Tight continuation (comma / short connective): `0.20–0.28s`
- **Half-width punctuation bypasses pause rules**: Always run `normalize_tts_text()` before splitting and synthesis to convert `...` / `......` → `……`, `?!` / `!?` → `？！` / `！？`, strip stray stage directions (e.g. `*sigh*`, `（微笑）`, `【…】`), and collapse redundant whitespace.

### 3.3 OpenAI Client Compatibility (`/v1/models` & Built-in Voice Fallback)
- **Symptom**: Third-party clients (SillyTavern, Open WebUI) fail connection tests (`404` on `/v1/models`) or fail with `400` because they send OpenAI built-in voices like `alloy` or `nova`.
- **Deterministic Fix**:
  1. Expose `GET /v1/models` returning standard OpenAI list format with placeholder IDs (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`) plus currently loaded local character IDs.
  2. Map OpenAI built-in voice names (`alloy`, `ash`, `coral`, `echo`, `fable`, `nova`, `onyx`, `sage`, `shimmer`, etc.) and omitted `voice` to the default character & emotion, returning `X-Voice-Fallback` header and logging the fallback. Keep returning `400` for genuinely unknown custom `character` or `character:emotion` strings so typos are not silently swallowed.

### 3.2 Audio Gain & Reference Selection Taboos
- **Never attenuate / loudness-normalize input reference WAVs**: Stepping down a high-energy reference (e.g., to `-16 dBFS`) breaks acoustic conditioning and amplifies hoarseness/noise.
- **Never apply positive output gain boost**: Boosting quiet clips (e.g., `+4 dB`) lifts subtle vocoder/model noise floors into audibility. Only apply **downward linear peak limiting (`-1.0 dBFS` ≈ `0.8913`)** to prevent clipping on intense/angry lines, plus **trailing pure silence trimming beyond `0.3s`** (never cut mid-sentence pauses).
- **Avoid high-epoch GPT checkpoints & tune by effective steps**: Do **not** hard-code `epoch=4` blindly across different datasets. At `batch_size=4`, a smaller polite-register corpus (~1.86 h / 1,321 utterances, `1,314` GPT-kept, `~329` steps/epoch) peaked at **`e4` (`~1,316` steps)**, whereas `e8`/`e12` memorized dataset-average prosody and resisted emotional conditioning; on a larger casual-register corpus (~3.56 h / 2,620 utterances, `654` steps/epoch), **`e4` (`2,616` steps)** felt slightly under-tuned and **`e6` (`3,924` steps)** produced stronger pacing and emotional tension. Save every `1–2` epochs (e.g., `e4` and `e6`) and select via **in-character** blind listening.

---

## 4. Training Notes (8 GB VRAM Budget)

- **Quick preflight**: Run `python scripts/check_env.py --gsv-root ./GPT-SoVITS` before training or starting `tts_api_server.py` (`characters/*.yaml`) to verify Python, Blackwell `sm_120` + `CUDAGraph=0`, required packages, and base models.
- **GPT (`s1v3`)**: `batch_size=4, if_dpo=False` via `scripts/launch_s1_single_gpu.py`. Save checkpoints every `1–2` epochs (e.g., `epochs=6, save_every_epoch=2`, or longer sweeps only when testing) and select the sweet spot by **update steps + in-character blind listening** rather than a fixed epoch count. Peak VRAM ~`5.7 GiB` (`~8.0 min` for 6 epochs on 2,620 utterances).
- **`v4` SoVITS LoRA**: `batch_size=2, lora_rank=32, epochs=4, save_every_epoch=2, grad_ckpt=True, fp16_run=True` -> peaks around `~5.2–5.5 GiB` VRAM (safe under 8 GB; `~18 min` for `~1.85h` / 1,321 utterances, `~46.9 min` for `~3.56h` / 2,620 utterances).
- **Dataset Long-Tail & Style Reality**: Script emotion tags often misclassify vocal intensity; use `scripts/mine_ref_audio.py` to screen clean `4–8s` candidates by `RMS`, peak headroom, edge silence, and `pyin` F0 stats, and use `scripts/analyze_style_card.py` to draft a local character style card so blind testing matches the speaker's register (polite vs. casual).
