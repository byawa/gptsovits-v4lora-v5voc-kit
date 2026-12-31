# 皆神沙久耶 (Minakami Sakuya) GPT-SoVITS 纯日语部署套件 (`v4 LoRA + v5 声码器`)

[English](./README.md) | **简体中文**

面向视觉小说 **《黄昏的禁忌之药》 / 《黄昏のシンセミア》 (*Tasogare no Sinsemilla*)** 角色 **皆神沙久耶 / 皆神 さくや (Minakami Sakuya)** 的轻量化、可复现纯日语 TTS 推理与 Windows 单卡部署套件，适配 **NVIDIA RTX 50 系（Blackwell `sm_120`，8 GB 显存）**，采用 GPT-SoVITS **GPT (`s1v3`) + `v4` LoRA + `v5` 48 kHz 声码器** 方案。

> **合规与非商用声明**：本仓库仅包含部署脚本、脱敏配置模板与工程排障文档，**不包含任何游戏原声、台词文本、官方底模或受版权保护的角色素材**。微调角色权重单独托管于 Hugging Face。本项目仅限非商用技术研究与个人语音合成学习交流使用。

---

## 最终架构选型

对应微调权重角色：**皆神沙久耶 / 皆神 さくや (Minakami Sakuya)** — 出自《黄昏的禁忌之药》 / 《黄昏のシンセミア》 (*Tasogare no Sinsemilla*)。

| 组件 | 权重 / 来源 | 作用 |
| :--- | :--- | :--- |
| **GPT (T2S)** | `sakuya-e4.ckpt` *(微调第 4 轮)* | 语义 token 预测（`e4` 兼顾语气服从度，避免高轮次僵硬惯性） |
| **SoVITS 底模** | 官方 `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz CFM 声学底座 |
| **SoVITS LoRA** | `sakuya_v4_e4_s2644_l32.pth` *(`rank=32`, 第 4 轮)* | 音色微调，避开 32 kHz `v2Pro` 电音与底噪问题 |
| **Vocoder 声码器** | 官方 `gsv-v5-pretrained/vocoder.pth` *(运行时替换)* | 与 `v4` 同为 `194` 个 key 的 `Generator`，`strict=True` 无缝混搭提升高频广度 |

> **关于 `gsv-v4-pretrained/vocoder.pth`**：在不修改上游 `GPT-SoVITS/` 源码的前提下，`TTS.__init__` 初始化 `v4` 时仍会从磁盘加载该文件，因此请与 `gsv-v5-pretrained/vocoder.pth` 一并保留。

---

## 权重准备（Hugging Face + 官方底模）

1. **克隆上游仓库 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)** 至 `./GPT-SoVITS/`（无需修改源码）。
2. **下载官方预训练底模** 至 `GPT-SoVITS/GPT_SoVITS/pretrained_models/`：
   - `chinese-hubert-base/`
   - `chinese-roberta-wwm-ext-large/`
   - `fast_langdetect/`（`lid.176.bin`、`lid.176.ftz`）
   - `gsv-v4-pretrained/s2Gv4.pth` 与 `gsv-v4-pretrained/vocoder.pth`
   - `gsv-v5-pretrained/vocoder.pth` *（仅需 `v5` 的 `vocoder.pth`，不需要 `s2Gv5*.pth`）*
   - *（如需重新训练）* `s1v3.ckpt`
3. **从 Hugging Face 下载 2 个皆神沙久耶微调权重**：
   - **权重仓库**：https://huggingface.co/WhiteSpirit/sakuya-gptsovits-v4
   - `sakuya-e4.ckpt` -> `GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt`
   - `sakuya_v4_e4_s2644_l32.pth` -> `GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth`

---

## 快速开始（Windows，Python 3.10 + CUDA 12.8）

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:NLTK_DATA = "<PATH_TO_NLTK_DATA>"
$env:CUDAGraph = "0"   # Blackwell sm_120 必设，规避约 18s 静态图停顿

python scripts/infer_v4lora_v5voc.py `
  --gsv-root ./GPT-SoVITS `
  --gpt-weights ./GPT-SoVITS/GPT_weights_v2Pro/sakuya-e4.ckpt `
  --v4-base ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth `
  --v4-lora ./GPT-SoVITS/SoVITS_weights_v4/sakuya_v4_e4_s2644_l32.pth `
  --v5-vocoder ./GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained/vocoder.pth `
  --ref-wav ./path/to/reference.wav `
  --prompt-text "<参考音频对应的日文文本>" `
  --text "<目标日文台词>" `
  --out ./outputs/sample.wav
```

---

## 文档索引

- **[AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md)** — 面向 AI 编程代理与复现者的结构化 **现象 → 根因 → 确定性解法** 排障手册（英文版，便于 Agent 检索）。
- **[configs/infer_template.yaml](./configs/infer_template.yaml)** — 脱敏后的 `TTS_Config` YAML 配置模板（`v4` 底模槽位）。
- **[scripts/infer_v4lora_v5voc.py](./scripts/infer_v4lora_v5voc.py)** — 独立生产推理封装，内置 T2S 动态早停、四级静音死循环兜底、仅向下 `-1.0 dBFS` 峰值限幅与 `0.3s` 尾静音裁剪。
- **[scripts/launch_s1_single_gpu.py](./scripts/launch_s1_single_gpu.py)** — Windows 单卡 GPT（`s1_train.py`）启动器，绕过 `DDPStrategy(gloo)` 崩溃。
