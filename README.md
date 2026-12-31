# Sakuya (Minakami Sakuya) GPT-SoVITS Pure Japanese TTS Deployment (`v4 LoRA + v5 Vocoder`)

**English** | [简体中文](./README_zh.md)

Lightweight, reproducible inference & single-GPU Windows deployment kit for **Minakami Sakuya** (**皆神沙久耶 / 皆神 さくや**) from the visual novel ***Tasogare no Sinsemilla*** (**《黄昏的禁忌之药》 / 《黄昏のシンセミア》**), targeting **NVIDIA RTX 50-series (Blackwell `sm_120`, 8 GB VRAM)** with GPT-SoVITS **GPT (`s1v3`) + `v4` LoRA + `v5` 48 kHz Vocoder**.

> **Research & Non-Commercial Notice**: This repository contains deployment scripts, sanitized configuration templates, and engineering troubleshooting guides only. **No game audio, dialogue transcripts, official base models, or copyrighted character assets are included.** Fine-tuned character weights are hosted separately on Hugging Face. Intended strictly for non-commercial technical research and personal voice-synthesis study.

---

## Final Architecture Choice

Character weights target **Minakami Sakuya (皆神沙久耶 / 皆神 さくや)** — *Tasogare no Sinsemilla* (《黄昏的禁忌之药》 / 《黄昏のシンセミア》).

| Component | Weight / Source | Role |
| :--- | :--- | :--- |
| **GPT (T2S)** | `sakuya-e4.ckpt` *(fine-tuned, epoch 4)* | Semantic token prediction (`e4` avoids high-epoch prosody rigidity) |
| **SoVITS Base** | Official `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz CFM acoustic backbone |
| **SoVITS LoRA** | `sakuya_v4_e4_s2644_l32.pth` *(rank 32, epoch 4)* | Speaker timbre adaptation without 32 kHz `v2Pro` buzz |
| **Vocoder** | Official `gsv-v5-pretrained/vocoder.pth` *(swapped at runtime)* | Drops directly onto `v4` (`strict=True`, 194 keys) for cleaner high-frequency fidelity |

> **Note on `gsv-v4-pretrained/vocoder.pth`**: Upstream `TTS.__init__` loads `gsv-v4-pretrained/vocoder.pth` during `v4` initialization before runtime replacement, so keep `gsv-v4-pretrained/vocoder.pth` on disk alongside `gsv-v5-pretrained/vocoder.pth` when keeping upstream `GPT-SoVITS/` unmodified.

---

## Weights Setup (Hugging Face + Official Base Models)

1. **Clone upstream [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)** into `./GPT-SoVITS/` (do not modify upstream source).
2. **Download official pretrained base models** into `GPT-SoVITS/GPT_SoVITS/pretrained_models/`:
   - `chinese-hubert-base/`
   - `chinese-roberta-wwm-ext-large/`
   - `fast_langdetect/` (`lid.176.bin`, `lid.176.ftz`)
   - `gsv-v4-pretrained/s2Gv4.pth` & `gsv-v4-pretrained/vocoder.pth`
   - `gsv-v5-pretrained/vocoder.pth` *(only `vocoder.pth` is needed from `v5`; `s2Gv5*.pth` is not required)*
   - *(Optional for training)* `s1v3.ckpt`
3. **Download the 2 fine-tuned weights for Minakami Sakuya** from Hugging Face:
   - **Repository**: https://huggingface.co/WhiteSpirit/sakuya-gptsovits-v4
   - Place `sakuya-e4.ckpt` -> `GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt`
   - Place `sakuya_v4_e4_s2644_l32.pth` -> `GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth`

---

## Quickstart (Windows, Python 3.10 + CUDA 12.8)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:NLTK_DATA = "<PATH_TO_NLTK_DATA>"
$env:CUDAGraph = "0"   # Required on Blackwell sm_120 to avoid ~18s stall

python scripts/infer_v4lora_v5voc.py `
  --gsv-root ./GPT-SoVITS `
  --gpt-weights ./GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt `
  --v4-base ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth `
  --v4-lora ./GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth `
  --v5-vocoder ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained/vocoder.pth `
  --ref-wav ./path/to/reference.wav `
  --prompt-text "<REFERENCE_TRANSCRIPT_JA>" `
  --text "<TARGET_TEXT_JA>" `
  --out ./outputs/sample.wav
```

---

## Documentation Index

- **[AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md)** — Structured **Symptom -> Root Cause -> Deterministic Fix** playbook designed for AI coding agents and reproducibility on Windows / RTX 50-series GPUs.
- **[configs/infer_template.yaml](./configs/infer_template.yaml)** — Sanitized `TTS_Config` YAML template (`v4` base slot).
- **[scripts/infer_v4lora_v5voc.py](./scripts/infer_v4lora_v5voc.py)** — Standalone production inference wrapper with T2S early-abort, 4-tier silence-loop fallback, downward `-1.0 dBFS` peak ceiling, and `0.3s` trailing silence trim.
- **[scripts/launch_s1_single_gpu.py](./scripts/launch_s1_single_gpu.py)** — Windows single-GPU GPT (`s1_train.py`) launcher bypassing `DDPStrategy(gloo)` crash.
