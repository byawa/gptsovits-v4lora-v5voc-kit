# GPT-SoVITS 纯日语角色语音部署包（`v4 LoRA + v5 声码器`）

[English](./README.md) | **简体中文**

面向 **NVIDIA RTX 50 系（Blackwell `sm_120`，8 GB 显存）** + **Windows** 的轻量化、可复现纯日语角色 TTS 部署套件，采用 GPT-SoVITS **GPT (`s1v3`) + `v4` LoRA + `v5` 48 kHz 声码器** 方案。

> **非商用研究声明**：本仓库仅包含脱敏后的部署脚本、配置模板与工程排障文档，不包含任何游戏原始音频、台词文本或受版权保护的角色素材。仅限非商用技术研究与个人语音合成学习使用。

---

## 最终架构选择

| 组件 | 权重 / 来源 | 作用 |
| :--- | :--- | :--- |
| **GPT (T2S)** | `sakuya-e4.ckpt` *（微调第 4 轮）* | 语义 token 预测（`e4` 避免高轮次死板、保留情绪服从度） |
| **SoVITS 底座** | 官方 `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz CFM 声学主干 |
| **SoVITS LoRA** | `sakuya_v4_e4_s2644_l32.pth` *（rank 32，第 4 轮）* | 角色音色适配，规避 `v2Pro` 32 kHz 电音与带宽上限 |
| **Vocoder（声码器）** | 官方 `gsv-v5-pretrained/vocoder.pth` *（运行时替换）* | 与 `v4` 同为 194 key `Generator`（`strict=True`），显著提升高频清晰度并保持零底噪 |

> **关于 `gsv-v4-pretrained/vocoder.pth`**：在不修改上游 `GPT-SoVITS/` 源码的前提下，`TTS.__init__` 初始化 `v4` 时仍会从磁盘读取 `gsv-v4-pretrained/vocoder.pth`，因此请与 `gsv-v5-pretrained/vocoder.pth` 一并保留在对应目录。

---

## 权重准备（Hugging Face + 官方底模）

1. **克隆上游 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)** 至 `./GPT-SoVITS/`（无需修改源码）。
2. **下载官方预训练底模** 至 `GPT-SoVITS/GPT_SoVITS/pretrained_models/`：
   - `chinese-hubert-base/`
   - `chinese-roberta-wwm-ext-large/`
   - `fast_langdetect/`（`lid.176.bin`、`lid.176.ftz`）
   - `gsv-v4-pretrained/s2Gv4.pth` 与 `gsv-v4-pretrained/vocoder.pth`
   - `gsv-v5-pretrained/vocoder.pth` *（`v5` 仅需 `vocoder.pth`，无需下载 `s2Gv5*.pth`）*
   - *（如需重新训练）* `s1v3.ckpt`
3. **从 Hugging Face 下载 2 个角色微调权重**：
   - **仓库地址**：https://huggingface.co/WhiteSpirit/sakuya-gptsovits-v4
   - `sakuya-e4.ckpt` -> `GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt`
   - `sakuya_v4_e4_s2644_l32.pth` -> `GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth`

---

## 快速开始（Windows，Python 3.10 + CUDA 12.8）

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:NLTK_DATA = "<PATH_TO_NLTK_DATA>"
$env:CUDAGraph = "0"   # Blackwell sm_120 必设，规避约 18s 停顿

python scripts/infer_v4lora_v5voc.py `
  --gsv-root ./GPT-SoVITS `
  --gpt-weights ./GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt `
  --v4-base ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth `
  --v4-lora ./GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth `
  --v5-vocoder ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained/vocoder.pth `
  --ref-wav ./path/to/reference.wav `
  --prompt-text "<参考音频日文原文>" `
  --text "<待合成日文台词>" `
  --out ./outputs/sample.wav
```

---

## 文档索引

- **[AGENT_TROUBLESHOOTING_zh.md](./AGENT_TROUBLESHOOTING_zh.md)** — 面向 AI Agent 与开发者的结构化排障与部署手册（现象 → 根因 → 确定性解法）。
- **[AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md)** — 英文版排障手册。
- **[configs/infer_template.yaml](./configs/infer_template.yaml)** — 脱敏后的 `TTS_Config` 配置模板（`v4` 底座槽位）。
- **[scripts/infer_v4lora_v5voc.py](./scripts/infer_v4lora_v5voc.py)** — 独立推理封装（T2S 动态早停、四级静音死循环兜底、仅向下 `-1.0 dBFS` 峰值限幅、`0.3s` 尾静音裁剪）。
- **[scripts/launch_s1_single_gpu.py](./scripts/launch_s1_single_gpu.py)** — Windows 单卡 GPT（`s1_train.py`）启动器，绕开 `DDPStrategy(gloo)` 崩溃。
