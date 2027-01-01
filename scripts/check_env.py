"""Environment & pretrained model health checker for GPT-SoVITS v4 LoRA + v5 Vocoder."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path
from typing import List, Tuple

RECOMMENDED_ENV = {
    "CUDAGraph": "0",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "NLTK_DATA": None,
}

REQUIRED_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchaudio", "TorchAudio"),
    ("numpy", "NumPy"),
    ("soundfile", "soundfile"),
    ("librosa", "librosa"),
    ("yaml", "PyYAML"),
    ("fastapi", "FastAPI"),
    ("uvicorn", "uvicorn"),
    ("httpx", "httpx"),
]

REQUIRED_PRETRAINED = [
    ("chinese-hubert-base/pytorch_model.bin", "CNHuBERT weights (required)"),
    ("chinese-roberta-wwm-ext-large/pytorch_model.bin", "RoBERTa weights (required)"),
    ("fast_langdetect/lid.176.bin", "fast_langdetect bin (required)"),
    ("fast_langdetect/lid.176.ftz", "fast_langdetect ftz (required)"),
    ("gsv-v4-pretrained/s2Gv4.pth", "SoVITS v4 base model (required)"),
    ("gsv-v4-pretrained/vocoder.pth", "v4 vocoder.pth (required on disk for TTS.__init__)"),
    ("gsv-v5-pretrained/vocoder.pth", "v5 48 kHz vocoder.pth (recommended runtime swap)"),
    ("s1v3.ckpt", "GPT s1v3 base checkpoint (required for training)"),
]


def check_python_and_torch() -> Tuple[List[str], List[str]]:
    oks, warns = [], []
    py_ver = platform.python_version()
    if sys.version_info[:2] == (3, 10):
        oks.append(f"Python {py_ver} (recommended 3.10)")
    else:
        warns.append(f"Python {py_ver} (3.10 is strongly recommended for GPT-SoVITS wheels)")

    try:
        import torch

        oks.append(f"PyTorch {torch.__version__} (CUDA build: {torch.version.cuda})")
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            oks.append(f"GPU: {name} | sm_{major}{minor} | {vram_gb:.2f} GiB VRAM")
            if (major, minor) >= (12, 0):
                cg = os.environ.get("CUDAGraph")
                if cg == "0":
                    oks.append("Blackwell (sm_120+) detected with CUDAGraph=0 set")
                else:
                    warns.append(
                        f"Blackwell (sm_{major}{minor}) detected but CUDAGraph={cg!r}! "
                        "Set CUDAGraph=0 to avoid ~18s inference stalls."
                    )
        else:
            warns.append("CUDA is not available (CPU-only mode will be very slow)")
    except Exception as exc:
        warns.append(f"Failed to import torch: {exc}")
    return oks, warns


def check_packages() -> Tuple[List[str], List[str]]:
    oks, missing = [], []
    for mod, label in REQUIRED_PACKAGES:
        try:
            __import__(mod)
            oks.append(label)
        except Exception:
            missing.append(f"{label} (import {mod})")
    return oks, missing


def check_env_vars() -> Tuple[List[str], List[str]]:
    oks, warns = [], []
    for key, expected in RECOMMENDED_ENV.items():
        val = os.environ.get(key)
        if not val:
            hint = f" (recommended: {expected})" if expected else " (set path to nltk_data if needed)"
            warns.append(f"Env {key} is not set{hint}")
        elif expected is not None and val != expected:
            warns.append(f"Env {key}={val!r} (recommended: {expected!r})")
        else:
            oks.append(f"Env {key}={val}")
    return oks, warns


def check_pretrained(gsv_root: Path) -> Tuple[List[str], List[str]]:
    pm_dir = gsv_root / "GPT_SoVITS" / "pretrained_models"
    oks, missing = [], []
    if not pm_dir.is_dir():
        return [], [f"Pretrained directory not found: {pm_dir}"]
    for rel, desc in REQUIRED_PRETRAINED:
        p = pm_dir / rel
        if p.is_file():
            sz_mb = p.stat().st_size / (1024 * 1024)
            oks.append(f"{rel} ({sz_mb:.1f} MB)")
        else:
            missing.append(f"{rel} -- {desc}")
    return oks, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check Python, GPU (sm_120 CUDAGraph), env vars, packages, and GPT-SoVITS pretrained models."
    )
    parser.add_argument(
        "--gsv-root",
        default="./GPT-SoVITS",
        help="Path to upstream GPT-SoVITS repository root (default: ./GPT-SoVITS)",
    )
    args = parser.parse_args()
    gsv_root = Path(args.gsv_root).resolve()

    print("=== GPT-SoVITS Environment & Model Check ===")
    print(f"OS: {platform.platform()}")
    print(f"GPT-SoVITS root: {gsv_root}\n")

    py_ok, py_warn = check_python_and_torch()
    print("[Python / GPU]")
    for m in py_ok:
        print(f"  [OK]   {m}")
    for m in py_warn:
        print(f"  [WARN] {m}")

    pkg_ok, pkg_miss = check_packages()
    print(f"\n[Packages] {len(pkg_ok)}/{len(REQUIRED_PACKAGES)} present")
    if pkg_miss:
        for m in pkg_miss:
            print(f"  [MISS] {m}")
    else:
        print("  [OK]   All core inference & API packages importable")

    env_ok, env_warn = check_env_vars()
    print("\n[Environment Variables]")
    for m in env_ok:
        print(f"  [OK]   {m}")
    for m in env_warn:
        print(f"  [WARN] {m}")

    pm_ok, pm_miss = check_pretrained(gsv_root)
    print(f"\n[Pretrained Models] {len(pm_ok)}/{len(REQUIRED_PRETRAINED)} present")
    for m in pm_ok:
        print(f"  [OK]   {m}")
    for m in pm_miss:
        print(f"  [MISS] {m}")

    has_blocker = bool(pkg_miss or pm_miss)
    print("\nResult:", "MISSING ITEMS FOUND (see above)" if has_blocker else "READY")
    return 1 if has_blocker else 0


if __name__ == "__main__":
    raise SystemExit(main())
