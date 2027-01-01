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

---

## 跨角色可复现性基准

同一套 **`GPT (s1v3) + SoVITS v4 LoRA (rank 32, e4) + 运行时替换 v5 vocoder`** 配方与全部 Windows / Blackwell 避坑配置，在零配方改动的前提下已在第二角色纯日语语料（**约 `3.56` 小时 / `2,620` 条**，单卡 RTX 5060 Laptop 8 GB）上完成全流程复现：

| 阶段 | 配置 | 耗时 | 峰值显存（`nvidia-smi` / PyTorch） | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| **1A 特征提取** | `version=v4`, `s2Gv4.pth` | 约 `4.4 min`（`263.6s`） | — | `2,620 / 2,620`（0% 丢失） |
| **1Bb GPT (`s1v3`)** | `bs=4`, `6 epochs`, `save_every=2`, 单卡启动器 | 约 `8.0 min`（`482.3s`） | `5,780 MiB`（`< 5.7 GiB`） | `654` 步/轮；`e4=2,616`、`e6=3,924` 步 |
| **1Ba SoVITS `v4 LoRA`** | `bs=2`, `rank=32`, `4 epochs`, `grad_ckpt=True`, `fp16` | 约 `46.9 min`（`2,815.3s`） | `5,611 MiB`（`< 5.5 GiB`） | 零 OOM；`e2/e4` 正常落盘 |
| **训练全流程合计** | 端到端（`1A + GPT + LoRA`） | **约 `59.3 min`**（`~60 min`） | **`< 5.8 GiB`** | 无需修改上游源码 |
| **推理（`v4 LoRA + v5 Voc`）** | `CUDAGraph=0`, `48 kHz`, `cut0` + 四级兜底 | 约 `5.1–8.2s`（Tier 1） | **`< 3.3 GiB`**（`alloc 3.14 / reserved 3.22 GiB`） | `strict=True` 声码器替换通过 |

---

## GPT 训练轮数选型原则：按有效更新步数与听感，而非死锁固定 Epoch

切忌在所有角色上盲目写死 `epoch=4`。在 `batch_size=4` 下，GPT（`s1v3`）的最佳停点与**有效更新步数**、数据集规模以及语体/韵律多样性强相关：

- **敬体角色（`です/ます`），约 `1.86` 小时 / `1,321` 条语料**（GPT 越界过滤后保留 `1,314` 条，约 `329` 步/轮）：**`e4`（约 `1,316` 步）** 表现最佳；`e2–e3` 停顿与换气略欠自然，`e5–e6`、`e8`、`e12` 起语速变紧且趋于僵硬。
- **常体角色（`タメ口`），约 `3.56` 小时 / `2,620` 条语料**（`654` 步/轮）：**`e4`（`2,616` 步）** 略欠火候，而在 **`e6`（`3,924` 步）** 下盲测节奏与情绪张力明显更优。
- **实操建议**：训练时每 `1–2` 轮保存一次权重（如同时保留 `e4` 与 `e6`，按语料规模与韵律复杂度重点观察约 `1,300 ~ 4,000` 有效更新步区间），再通过**符合角色口吻的盲测听感**定案。

---

## 音色与人设解耦：为什么需要角色文风卡

声学模型与 T2S 微调只能保证**音色、音域与基础发声习惯**，而角色展现出的“性格与人设”高度依赖输入文本的**语体**（例如礼貌敬体 `です/ます` 与亲近常体口语 `タメ口` 的显著差异）。

- **跨语体测试陷阱**：若直接用敬语测试台词去验收常体口语角色，即使声学微调完全合格，也会出现韵律发僵与强烈的人设割裂感，导致盲测失真。
- **推荐做法**（文风卡仅本地留存，勿将原始台词写入公开仓库）：
  1. 从清洗后的训练 `.list` 中统计第一/第二人称习惯、敬常体句尾占比与高频语气词/口癖。
  2. 沉淀为**本地角色文风卡**（不含受版权保护的原始台词）。
  3. 将文风卡注入 LLM 翻译/改写前端，并在正式盲测前据此编写**贴合该角色语体**的多情绪测试句（如 `calm`、`warm`、`angry`）。
