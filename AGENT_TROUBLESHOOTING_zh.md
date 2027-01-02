# GPT-SoVITS Agent 排障与部署手册

[English](./AGENT_TROUBLESHOOTING.md) | **简体中文**

> 面向 AI Agent 与开发者的结构化工程参考：在**不修改上游 `GPT-SoVITS/` 源码**的前提下，于 **Windows + Python 3.10 + PyTorch 2.11+cu128 + RTX 50 系（Blackwell `sm_120`，8 GB 显存）** 上部署 **GPT-SoVITS**（`v2Pro` / `v4` LoRA / `v5` 声码器）。

---

## 1. 环境与兼容性（Windows / Blackwell `sm_120`）

### 1.1 Blackwell (`sm_120`) 开启 CUDA Graph 触发 6–10× 合成停顿
- **现象**：Windows + RTX 5060（`sm_120`）下开启 CUDA Graph 会在合成阶段触发约 `25s/it` 的严重停顿，冷启动飙至 `35–41s`，平均耗时暴增 **6–10×**（例如 `v4 LoRA + v5 Vocoder`：`4.86s → 29.61s`；`v5turbo`：`2.47s → 26.45s`）。
- **根因**：`tools/acceleration.py` 默认启用 `torch_static_cuda_graph`（`AccelInference`）；在 Blackwell `sm_120` + Windows（`torch 2.11+cu128`）上，无论 `v4` 还是 `v5` 都会触发重捕获与编译停顿。
- **确定性解法**：
  1. 在导入 `TTS_infer_pack` 前**永久设置**环境变量 **`CUDAGraph=0`**。
  2. 每次调用 `tts.run(req)` **永久显式传入** **`parallel_infer=False, use_cuda_graph=False`**。
  3. 干净句耗时即可恢复正常硬件速度（`v5turbo` 约 `1.8s`，`v4 LoRA + v5 Vocoder` 约 `3.6s`）。另注：PyPI 上 `flash-attn`（`2.8.3.post2`）无 Windows wheel，无自定义编译包时保持 `use_flash_attention=False`。

### 1.2 PyTorch 2.6–2.11 `weights_only=True` 加载旧权重报错
- **现象**：加载包含 numpy/OmegaConf/argparse 对象的旧 `.pth` / `.ckpt` 时抛 `UnpicklingError: Weights only load failed`。
- **根因**：新版 PyTorch 默认 `torch.load(..., weights_only=True)`。
- **确定性解法**：启动训练或推理前注入环境变量 **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`**。

### 1.3 Windows 单卡运行 `s1_train.py` 触发 `DDPStrategy(gloo)` 崩溃（`0xC0000005`）
- **现象**：1B GPT 训练在初始化 `all_reduce` / `gloo` 时直接发生 Windows 访问冲突 `0xC0000005`。
- **根因**：上游 `s1_train.py` 即使在单卡 Windows 上也无条件启用 `DDPStrategy(process_group_backend="gloo")`。
- **确定性解法**：通过 `scripts/launch_s1_single_gpu.py` 启动 `s1_train.py`，在内存中运行时将单卡 `DDPStrategy` 切为 `"auto"`（`SingleDeviceStrategy`），并兼容 `dist.get_world_size` / `get_rank`，无需改动上游源码。

### 1.4 Python 3.10 + 无 MSVC 编译工具 + 缺 `torchcodec`
- **现象**：无 MSVC 时 `pyopenjtalk` / `opencc` 源码编译失败；`cu128` 环境下 `torchaudio.load()` 因缺 `torchcodec` 报错；`gradio` 3.36 + `gradio-client` 2.7 缺 `serializing`。
- **确定性解法**（务必使用独立 Python 3.10 虚拟环境，禁止使用 Python 3.12/3.13）：
  - 安装预编译 `pyopenjtalk-plus` 替代 `pyopenjtalk`，跳过 `--no-binary=opencc`。
  - 锁定 `gradio==3.50.2`、`gradio-client==0.6.1`、`resampy==0.4.3`。
  - 若 `jieba_fast` 编译失败，在 `site-packages/jieba_fast/__init__.py` 放置委托 `jieba` 的纯 Python 兼容模块。
  - 在 `site-packages/sitecustomize.py` 中为 `torchaudio.load` / `torchaudio.save` 添加基于 `soundfile` 的回退实现。

### 1.5 高敏日语配音下 `v5turbo / v5dev`（免 SoVITS 微调）存在高频电音底噪
- **现象**：即使搭配微调后的 GPT 权重，免 SoVITS LoRA 的 `s2Gv5turbo.pth`（4 步蒸馏）与 `s2Gv5dev.pth`（32 步无蒸馏，`CFG=1.30`）在敏感日语角色配音下仍存在可闻的高频电音底噪。
- **根因**：`v5turbo / v5dev` 虽能省约 `1.16 GiB` 显存（`~2.28 vs 3.46 GiB` alloc），但跳过 SoVITS 角色微调后仍会残留高频电音瑕疵；且 32 步 `v5dev` 速度反而慢于封板方案（干净句均值 `~5.63s` vs `~3.63s`）。
- **确定性解法**：追求高保真与低底噪时请坚持 **`v4 LoRA + v5 Vocoder`**（在 `s2Gv4.pth + LoRA` 上运行时以 `strict=True` 替换加载 `gsv-v5-pretrained/vocoder.pth`）。`v5turbo / v5dev` 仅适合对底噪不敏感的低显存草稿试听。

---

## 2. 运行时与加载坑位（`TTS_infer_pack.TTS`）

### 2.1 从外部目录运行脚本报 `FileNotFoundError`
- **现象**：`FileNotFoundError: .../<parent_dir>/GPT_SoVITS/pretrained_models/...`。
- **根因**：`TTS.py` 在**模块导入时**执行 `now_dir = os.getcwd()`；如果在 `from TTS_infer_pack.TTS import TTS` 之后再 `os.chdir(gsv_root)` 已经太晚。
- **确定性解法**：务必在导入 `TTS_infer_pack.TTS` **之前**执行 `os.chdir(gsv_root)`，并将 `gsv_root`、`gsv_root/GPT_SoVITS`、`gsv_root/GPT_SoVITS/eres2net` 加入 `sys.path`。

### 2.2 直接向 `TTS_Config` 传入 LoRA 权重会导致音色崩坏（`RMS ~ -35 dBFS`）
- **现象**：`TTS_Config({"v4": {..., "vits_weights_path": "<lora>.pth"}})` 输出大量 `missing_keys=['enc_p.ssl_proj.weight', ...]`，生成音频极小声且失真。
- **根因**：`TTS_Config` 会把 `default_configs["v4"]["vits_weights_path"]` 覆盖为用户传入的 LoRA 路径；随后 `init_vits_weights` 把 258-key 的 LoRA 增量误当作底座加载到随机初始化的 `SynthesizerTrnV3` 上。
- **确定性解法**：
  1. 用**官方底座** `gsv-v4-pretrained/s2Gv4.pth` 初始化 `TTS_Config` 与 `TTS(cfg)`。
  2. 初始化完成后再显式调用 `tts.init_vits_weights("<lora_checkpoint>.pth")`。

### 2.3 `v4 LoRA + v5 声码器` 运行时无损混搭
- **现象**：`v4 LoRA` 几乎零底噪但高频广度略逊于原声；`v5` 零样本广度极高但生气与极端场景底噪明显偏多。
- **根因**：`gsv-v4-pretrained/vocoder.pth` 与 `gsv-v5-pretrained/vocoder.pth` 权重不同，但同属 **194 key** 的完全相同 HiFi-GAN `Generator` 结构（`initial_channel=100`，`upsample_rates=[10, 6, 2, 2, 2]`）。
- **确定性解法**：
  1. 磁盘保留 `gsv-v4-pretrained/vocoder.pth`（供 `TTS(cfg)` 初始化读取）。
  2. 在 `tts.init_vits_weights(lora_path)` 之后，用 `strict=True` 将 `gsv-v5-pretrained/vocoder.pth` 加载进 `tts.vocoder`（`<All keys matched successfully>`），再执行 `.eval().half().to(device)`。

---

## 3. 推理稳定性与音质防护

### 3.1 `cut0` 长句中途静音死循环（`25–32s` 异常拖长）
- **现象**：在 `text_split_method="cut0"` 下，含停顿/叹气的长句偶尔在句中生成 20–28 秒近绝对静音，但首尾仍正常发声。
- **根因**：`cut0` + 默认 `repetition_penalty=1.35` 下 T2S 可能卡入静音 token 循环直到 `~765–1500` tokens；而 `TTS.py` 默认 `hz=50, max_sec=54`（`early_stop_num=2700`），浪费大量 T2S 与 48 kHz CFM/声码器时间。
- **确定性解法**：
  1. **动态 T2S 早停**：`TTS.py` 中 `self.configs.hz` 仅用于计算 `early_stop_num = hz * max_sec`。临时设 `hz=25`（匹配 `25 Hz` 语义 token 速率）与 `max_sec = ceil(max_allowed_dur) + 1`（`max_allowed_dur = max(12.0, 有效字数 * 0.45)`）。
  2. **声码器前中止钩子**：实例级包装 `tts.using_vocoder_synthesis`，当 `semantic_tokens.shape[-1] > limit_tokens` 时立即中止并跳过 CFM/声码器计算。**注意**：`TTS.run()` 内部会捕获异常并回退输出 1 秒静音，因此必须在包装实例上显式置位中止标记（如 `_aborted_info`）。
  3. **四级自动重试与降级梯队**：
     - Tier 1：`cut0`、`rp=1.35`、`seed`
     - Tier 2：`cut0`、`rp=1.50`、`seed + 1`
     - Tier 3：`cut0`、`rp=1.50`、`seed + 2`
     - Tier 4（硬兜底）：`cut5`、`rp=1.35`、`seed` *（恢复原 `hz/max_sec`）*
  4. **纯 NumPy 检测**：若 `50ms` 窗 RMS `< -45 dBFS` 的连续静音 `> 1.5s`（`max_silence_sec > 1.5s`，已由 `2.5s` 收紧以拦截句中单段异常长停顿）、总静音占比 `> 45%` 或时长超 `max_allowed_dur` 则判失败重试。**不要**全局锁定 `rp=1.50`（部分吐槽短句在 `rp=1.50` 下反而会触发静音循环）。`tts_api_server.py` 与 `scripts/infer_v4lora_v5voc.py` 均已内置该规则并输出 `X-Max-Silence-Sec` / `max_silence_sec`。

### 3.2 音频增益与参考音频禁忌
- **严禁对输入参考音频做降音量/响度归一化**：大幅拉低高能参考音频（如降至 `-16 dBFS`）会破坏声学条件并放大失声与底噪。
- **严禁在输出端做正向响度提亮**：对安静片段做正向增益（如 `+4 dB`）会直接抬高底噪。仅允许**向下的线性峰值限幅（`-1.0 dBFS` ≈ `0.8913`）**防削波，以及**裁剪尾部超 `0.3s` 纯静音**（勿动句中停顿）。
- **避免盲目高轮次 GPT，按有效更新步数与听感选型**：切勿在所有角色上死锁 `epoch=4`。在 `batch_size=4` 下，较小规模的敬体语料（约 `1.86h / 1,321` 条，GPT 过滤后 `1,314` 条，约 `329` 步/轮）在 **`e4`（约 `1,316` 步）** 达到最佳，`e8/e12` 会记忆平均腔并抵抗情绪参考；而较大规模的常体语料（约 `3.56h / 2,620` 条，`654` 步/轮）在 **`e4`（`2,616` 步）** 略欠火候，**`e6`（`3,924` 步）** 节奏与情绪张力明显更优。建议每 `1–2` 轮保存权重（如留 `e4`/`e6`），并用**符合角色语体**的台词盲测选定。

---

## 4. 训练经验（8 GB 显存预算）

- **一键体检**：训练或启动 `tts_api_server.py`（读取 `characters/*.yaml`）前，先运行 `python scripts/check_env.py --gsv-root ./GPT-SoVITS` 核查 Python、Blackwell `sm_120` + `CUDAGraph=0`、核心依赖与底模完整性。
- **GPT (`s1v3`)**：通过 `scripts/launch_s1_single_gpu.py` 单卡运行，`batch_size=4, if_dpo=False`。建议每 `1–2` 轮保存权重（如 `epochs=6, save_every_epoch=2`），按**有效更新步数 + 符合人设的盲测听感**选型而非固定 epoch；`2,620` 条语料跑 6 轮耗时约 `8.0 min`，峰值显存约 `5.7 GiB`。
- **`v4` SoVITS LoRA**：`batch_size=2, lora_rank=32, epochs=4, save_every_epoch=2, grad_ckpt=True, fp16_run=True`，峰值显存约 `5.2–5.5 GiB`（8 GB 显存安全；`~1.85h / 1,321` 条约 `18 min`，`~3.56h / 2,620` 条约 `46.9 min`）。
- **数据集长尾与语体规律**：剧本文本情绪标签常错漏高能/高音片段；可使用 `scripts/mine_ref_audio.py` 基于 `RMS`、峰值、首尾静音与 `pyin` 基频统计初筛 `4–8s` 参考音频，并使用 `scripts/analyze_style_card.py` 生成本地文风卡草稿，确保盲测台词符合角色语体（敬体/常体）。
