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

---

## Cross-Character Reproducibility Benchmark

The same **`GPT (s1v3) + SoVITS v4 LoRA (rank 32, e4) + runtime v5 Vocoder`** recipe and Windows/Blackwell workarounds were reproduced with zero recipe changes on a second Japanese character dataset (**~3.56 hours / 2,620 utterances**, single-GPU RTX 5060 Laptop 8 GB):

| Stage | Config | Elapsed Time | Peak VRAM (`nvidia-smi` / PyTorch) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **1A Feature Extraction** | `version=v4`, `s2Gv4.pth` | `~4.4 min` (`263.6s`) | — | `2,620 / 2,620` (0% loss) |
| **1Bb GPT (`s1v3`)** | `bs=4`, `6 epochs`, `save_every=2`, single-GPU launcher | `~8.0 min` (`482.3s`) | `5,780 MiB` (`< 5.7 GiB`) | `654` steps/epoch; `e4=2,616`, `e6=3,924` steps |
| **1Ba SoVITS `v4 LoRA`** | `bs=2`, `rank=32`, `4 epochs`, `grad_ckpt=True`, `fp16` | `~46.9 min` (`2,815.3s`) | `5,611 MiB` (`< 5.5 GiB`) | Zero OOM; `e2/e4` saved cleanly |
| **Total Training Pipeline** | End-to-end (`1A + GPT + LoRA`) | **`~59.3 min`** (`~60 min`) | **`< 5.8 GiB`** | Zero source edits required |
| **Inference (`v4 LoRA + v5 Voc`)** | `CUDAGraph=0`, `48 kHz`, `cut0` + 4-tier guard | `~5.1–8.2s` (Tier 1) | **`< 3.3 GiB`** (`alloc 3.14 / reserved 3.22 GiB`) | `strict=True` vocoder swap verified |

---

## GPT Epoch Selection: Tune by Total Update Steps, Not a Fixed Epoch

Do **not** hard-code `epoch=4` across characters. Under `batch_size=4`, GPT (`s1v3`) convergence and emotional responsiveness depend strongly on **effective update steps**, dataset size, and speaking-style variance:

- **Polite register (`です/ます`), ~1.86 h / 1,321 utterances** (`1,314` kept after GPT length filtering, `~329` steps/epoch): **`e4` (`~1,316` steps)** hit the sweet spot—earlier epochs (`e2–e3`) showed weaker pause naturalness, while later epochs (`e5–e6`, `e8`, `e12`) sped up and grew rigid.
- **Casual register (`タメ口`), ~3.56 h / 2,620 utterances** (`654` steps/epoch): **`e4` (`2,616` steps)** felt slightly under-tuned, whereas **`e6` (`3,924` steps)** delivered noticeably tighter pacing and stronger emotional tension during blind tests.
- **Practical takeaway**: Always save checkpoints every `1–2` epochs (e.g., `e4` and `e6`, tracking `~1,300–4,000` updates at `bs=4` depending on corpus scale and prosody diversity) and pick the checkpoint via **in-character blind listening** rather than blindly locking `epoch=4`.

---

## Decoupling Timbre from Persona: Why You Need a Character Style Card

Acoustic and T2S fine-tuning capture **timbre, pitch range, and baseline vocal habits**, while a character's perceived *persona* depends heavily on the **linguistic register** of the input text (for example, polite `です/ます` vs. casual `タメ口`).

- **Cross-register blind-test pitfall**: Evaluating a casual-speaking character using polite `です/ます` test lines causes stiff prosody and persona mismatch even when the acoustic model itself trained cleanly.
- **Recommended pre-testing workflow** (keep character-specific cards local, never commit raw transcripts):
  1. Compute aggregate statistics directly from the cleaned training `.list`: first-/second-person pronoun tendencies, polite vs. casual ending ratios, and top sentence-final particles/fillers.
  2. Summarize those rules into a **local character style card** (no raw copyrighted lines in public repos).
  3. Inject the style card into an LLM translation/rewriting frontend—and use it to author **in-character test lines** across target emotions (`calm`, `warm`, `angry`, etc.) before running blind evaluation or production rollout.
