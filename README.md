# gptsovits-v4lora-v5voc-kit

**简体中文** | [English](./README_en.md)

面向 **Windows + NVIDIA RTX 50 系（Blackwell `sm_120`，8 GB 显存）** 的 **GPT-SoVITS（`v4 LoRA` + 运行时替换 `v5` 48 kHz 声码器）** 日语多角色 TTS 通用微调与本地部署工具包，**全程零修改上游 `GPT-SoVITS/` 源码**。

> **开源协议与合规声明**：本仓库代码与文档采用 **[MIT License](./LICENSE)** 开源。**不包含任何游戏原声、台词文本、官方底模或受版权保护的角色素材**。托管于 Hugging Face 的示例微调权重遵循独立的 **`CC-BY-NC-SA 4.0`** 协议，仅限非商用技术研究与个人学习交流使用。

---

## 工作流总览

```mermaid
flowchart LR
    A["清洗后的 .list + 44.1 kHz WAV"] --> B["mine_ref_audio.py<br/>(4-8s 声学参考初筛)"]
    A --> C["analyze_style_card.py<br/>(本地语体与文风卡统计)"]
    A --> D["GPT (s1v3) 单卡启动器<br/>+ SoVITS v4 LoRA (rank 32)"]
    B --> E["characters/&lt;id&gt;.yaml"]
    C --> E
    D --> E
    E --> F["tts_api_server.py / start_tts.bat<br/>(单角色常驻显存热切换 + 网页/API)"]
```

---

## 架构选型（`v4 LoRA + v5 声码器`）

| 组件 | 权重 / 来源 | 作用 |
| :--- | :--- | :--- |
| **GPT (T2S)** | 微调 `s1v3.ckpt` | 语义 token 预测（按**有效更新步数 + 听感**选型，而非死锁固定 epoch） |
| **SoVITS 底模** | 官方 `gsv-v4-pretrained/s2Gv4.pth` | 48 kHz CFM 声学底座 |
| **SoVITS LoRA** | 微调 `v4` LoRA（`rank=32`, `e4`） | 音色微调，避开 32 kHz `v2Pro` 电音与底噪 |
| **Vocoder 声码器** | 官方 `gsv-v5-pretrained/vocoder.pth` *(运行时替换)* | 与 `v4` 同为 `194` 个 key 的 `Generator`，`strict=True` 无损混搭提升高频广度 |

> **磁盘须保留 `gsv-v4-pretrained/vocoder.pth`**：不改上游 `GPT-SoVITS/` 源码时，`TTS.__init__` 初始化 `v4` 仍需从磁盘加载它，随后在运行时替换为 `v5` 声码器。

---

## 快速上手（Windows，Python 3.10 + CUDA 12.8）

> **交给 AI Agent 一键部署**：把本仓库交给编程 Agent 时，请让它优先阅读 **[AGENTS.md](./AGENTS.md)**，按「环境体检 → 拉取底模 → 启动冒烟」三步确定性流水线执行，大幅减少盲目试错额度消耗。

### 1. 准备上游 `GPT-SoVITS` 与官方底模
将 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 克隆至 `./GPT-SoVITS/`（无需修改源码），然后使用一键下载脚本拉取底模（支持 `HF_ENDPOINT=https://hf-mirror.com` 镜像源与 `--dry-run` 预检）：
```powershell
python scripts/download_models.py --gsv-root ./GPT-SoVITS --dry-run
python scripts/download_models.py --gsv-root ./GPT-SoVITS --infer-only
# 可选：同时拉取 Hugging Face 公开示例权重（WhiteSpirit/sinsemilla-gptsovits-v4）
python scripts/download_models.py --gsv-root ./GPT-SoVITS --with-demo sakuya,ginko
```
推荐多角色目录规范：
```text
./models/characters/<角色ID>/  # 角色 GPT (.ckpt)、v4 LoRA (.pth)、refs/
./characters/<角色ID>.yaml     # 从 characters/example.yaml 复制（已 gitignore）
./outputs/<角色ID>_tts/        # save_file=true 时自动归档
```

### 2. 运行一键环境与底模体检
```powershell
$env:CUDAGraph = "0"   # Blackwell sm_120 必设，规避约 18s 静态图停顿
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

python scripts/check_env.py --gsv-root ./GPT-SoVITS
```

### 3. 配置角色 YAML
复制 [characters/example.yaml](./characters/example.yaml) 为 `characters/<角色ID>.yaml`，填入本地 GPT/LoRA 权重路径、情绪参考 WAV（`4–8s`，**严禁降音量归一化**）以及可选的本地文风卡路径。
*（除 `example.yaml` 外，`characters/*.yaml` 已默认加入 `.gitignore`，避免本机配置泄露。）*

### 4. 双击启动多角色网页工作台与 OpenAI 兼容 API
双击 **`start_tts.bat`**（或执行 `python tts_api_server.py`）。`/health` 返回 `200 OK` 后自动打开浏览器 `http://127.0.0.1:9880`：

- **内置网页工作台（`GET /`）**：零外部 CDN、自适应浅/深色，支持 **输出格式（`wav`/`mp3`/`ogg`）**、**语速滑块（`0.5x–2.0x`）**、**分句流式开关（`stream=true`，WAV 支持 Web Audio API 实时边生成边播放 + TTFA 遥测）**、**「翻译为日语」与「文风/配音精修」独立多选**、**无 API Key 一键示例与复制 Prompt**、**文风卡弹窗查看**以及**临时覆盖参考音频**（不改 YAML，用完即清）。
- **原生接口**：`GET /characters`、`GET /emotions?character=<id>`、`GET /style-card?character=<id>`、`POST /translate`、`POST /translate/prompt`、`POST /tts`（支持 `wav`/`mp3`/`ogg`、`speed`、`stream`、`override_ref_audio_b64`）。
- **OpenAI 兼容接口（对接 SillyTavern / Open WebUI 等）**：
  - `GET /v1/models` — 返回标准 OpenAI 列表结构（`tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` + 当前已就绪角色 ID）。
  - `POST /v1/audio/speech` — 支持 `input`、`voice`（`character` 或 `character:emotion`；传入 `alloy`/`nova` 等内置音色名时自动回落默认角色/情绪并返回 `X-Voice-Fallback`）、`response_format`（`wav`/`mp3`/`ogg`）、`speed` 与 `stream`。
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
- **质检与流式保护**：半角标点归一化、日语引号保护切句与短碎片合并、**按语义/标点动态非均匀句间停顿**（`0.20–0.72s` + `±0.04s` 抖动）、直流偏移消除 + `12 ms` 余弦淡入淡出、Tier 4 `cut5` 早停上限 + `compress_internal_silence`（`<= 1.2s`）、仅向下 `-1.0 dBFS` 峰值限幅与 `0.3s` 尾静音裁剪。

---

## 实战验证与示例权重（Benchmarks & Demo Weights）

在 **NVIDIA RTX 5060 Laptop GPU（Blackwell `sm_120`，8 GB 显存）** 上基于视觉小说 **《黄昏的禁忌之药》 / 《黄昏のシンセミア》 (*Tasogare no Sinsemilla*)** 两位不同语体角色完成实测：

| 角色 | 语体特征 | 语料规模 | 最佳 GPT（`bs=4`） | 全流程耗时（`1A + GPT + LoRA`） | 峰值显存（训练 / 推理） | 示例权重 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **皆神沙久耶**<br/>(Minakami Sakuya / 皆神 さくや) | 敬体（`です/ます`） | `1,321` 条<br/>（`1.86 h`，GPT 保留 `1,314` 条） | `e4`（约 `1,316` 步） | 约 `24 min` *(LoRA 约 `18 min`)* | 约 `5.2 GiB` / `< 2.1 GiB` | [WhiteSpirit/sinsemilla-gptsovits-v4 (`sakuya/`)](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4/tree/main/sakuya)（`CC-BY-NC-SA 4.0`） |
| **银子**<br/>(Ginko / 銀子) | 常体（`タメ口`） | `2,620` 条<br/>（`3.56 h`） | `e6`（`3,924` 步） | **约 `59.3 min`**（`1A ~4.4m` / `GPT 6ep ~8.0m` / `LoRA 4ep ~46.9m`） | **`< 5.8 GiB`** / **`< 3.3 GiB`** | [WhiteSpirit/sinsemilla-gptsovits-v4 (`ginko/`)](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4/tree/main/ginko)（`CC-BY-NC-SA 4.0`） |

> **多角色显存热切换实测**：`tts_api_server.py` 在双角色间动态切换时仅驻留单角色 GPT + LoRA 权重（切换后约 `1.8 GiB` allocated / `2.1–3.2 GiB` reserved），同时复用已替换的 `v5` 声码器。

---

## GPT 训练轮数选型原则：按有效更新步数而非固定 Epoch

切忌在不同规模角色上盲目写死 `epoch=4`。在 `batch_size=4` 下，GPT（`s1v3`）的最佳停点取决于**有效更新步数**、数据规模与韵律多样性：
- 较小敬体语料（`1,321` 条，约 `329` 步/轮）：**`e4`（约 `1,316` 步）** 最佳，`e5+`/`e8`/`e12` 开始偏快僵硬。
- 较大常体语料（`2,620` 条，`654` 步/轮）：**`e4`（`2,616` 步）** 略欠火候，**`e6`（`3,924` 步）** 节奏与情绪张力明显更优。
- 建议每 `1–2` 轮保存权重（如留 `e4`、`e6`），再用**符合角色语体**的台词盲测定案。

---

## 音色与人设解耦：为什么需要角色文风卡

微调只能保证**音色与基础发声习惯**，角色的“性格与人设”高度依赖输入文本的**语体**（如敬体 `です/ます` 与常体 `タメ口`）。若用敬语台词盲测常体角色，即便模型训练合格，也会产生韵律发僵与人设割裂。

使用内置工具脚本完成准备（文风卡仅本地留存，勿上传原始台词）：
1. `python scripts/mine_ref_audio.py --list <train.list> --out-dir <out_dir> --top-k 5` — 参考音频情绪分桶半自动海选（`calm`/`warm`/`angry`/`cold`/`sad`；支持 `--emotion-map` 外部标签优先 + 文本/声学打分兜底，导出分桶试听文件夹、汇总表及可直接粘贴进 `characters/*.yaml` 的 `emotions_snippet.yaml`）。
2. `python scripts/analyze_style_card.py --list <train.list> --name "<角色名>" --out <style_card.md>` — 一键统计敬常体占比、人称与高频句尾语气词，生成本地文风卡草稿供 `/translate` 使用。

---

## 工具包文件索引

| 路径 | 说明 |
| :--- | :--- |
| [tts_api_server.py](./tts_api_server.py) | 多角色 FastAPI 常驻服务与内置单页网页工作台（读取 `characters/*.yaml`） |
| [start_tts.bat](./start_tts.bat) / [start_tts.ps1](./start_tts.ps1) | Windows 一键双击启动器（自动注入 `CUDAGraph=0` 并打开浏览器） |
| [characters/example.yaml](./characters/example.yaml) | 脱敏角色配置模板（其余 `characters/*.yaml` 默认忽略） |
| [AGENTS.md](./AGENTS.md) | 面向编程 Agent 的低消耗三步确定性部署指南 |
| [scripts/download_models.py](./scripts/download_models.py) | 一键拉取官方底模与可选公开演示权重（支持 `HF_ENDPOINT` 与 `--dry-run`） |
| [scripts/check_env.py](./scripts/check_env.py) | 一键检查 Python、GPU（`sm_120` / `CUDAGraph=0`）、环境变量、依赖与官方底模 |
| [scripts/mine_ref_audio.py](./scripts/mine_ref_audio.py) | 情绪分桶参考音频半自动海选工具（`--emotion-map`、试听目录、`emotions_snippet.yaml`） |
| [scripts/analyze_style_card.py](./scripts/analyze_style_card.py) | 本地日语角色文风卡统计生成器（从 `.list` 输出 Markdown 草稿） |
| [scripts/infer_v4lora_v5voc.py](./scripts/infer_v4lora_v5voc.py) | 独立推理库与 CLI（`max_silence_sec <= 1.5s` 四级兜底 + 角色热切换） |
| [scripts/launch_s1_single_gpu.py](./scripts/launch_s1_single_gpu.py) | Windows 单卡 GPT（`s1_train.py`）启动器，绕过 `DDPStrategy(gloo)` 崩溃 |
| [AGENT_TROUBLESHOOTING.md](./AGENT_TROUBLESHOOTING.md) | 面向 AI Agent 的结构化排障手册（[中文版](./AGENT_TROUBLESHOOTING_zh.md)） |
| [configs/infer_template.yaml](./configs/infer_template.yaml) | 脱敏 `TTS_Config` YAML 模板（`v4` 底模槽位） |

---

## 开源协议

- **本仓库代码与文档**：[MIT License](./LICENSE)。
- **Hugging Face 示例权重**（[WhiteSpirit/sinsemilla-gptsovits-v4](https://huggingface.co/WhiteSpirit/sinsemilla-gptsovits-v4)，托管 `sakuya/` 与 `ginko/`）：**`CC-BY-NC-SA 4.0`**（仅限非商用技术研究与个人学习使用）。
