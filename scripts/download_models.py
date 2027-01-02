"""One-click model downloader for GPT-SoVITS (v4 LoRA + runtime v5 Vocoder).

Fetches required official base weights into `<gsv-root>/GPT_SoVITS/pretrained_models/`
and optionally downloads public demo character weights from Hugging Face
(`WhiteSpirit/sinsemilla-gptsovits-v4`, subdirs `sakuya/` and `ginko/`).

Features:
  - Respects `HF_ENDPOINT` environment variable for mirrors (e.g. `https://hf-mirror.com`).
  - Automatically skips files that already exist locally (non-empty).
  - Supports `--dry-run` preflight without downloading large binaries.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Tuple

BASE_MODELS_REPO = "lj1995/GPT-SoVITS"
DEMO_WEIGHTS_REPO = "WhiteSpirit/sinsemilla-gptsovits-v4"

OFFICIAL_BASE_FILES: List[Tuple[str, str, str, bool]] = [
    (BASE_MODELS_REPO, "gsv-v4-pretrained/s2Gv4.pth", "gsv-v4-pretrained/s2Gv4.pth", True),
    (BASE_MODELS_REPO, "gsv-v4-pretrained/vocoder.pth", "gsv-v4-pretrained/vocoder.pth", True),
    (BASE_MODELS_REPO, "gsv-v5-pretrained/vocoder.pth", "gsv-v5-pretrained/vocoder.pth", True),
    (BASE_MODELS_REPO, "s1v3.ckpt", "s1v3.ckpt", False),
    (BASE_MODELS_REPO, "chinese-hubert-base/config.json", "chinese-hubert-base/config.json", True),
    (BASE_MODELS_REPO, "chinese-hubert-base/preprocessor_config.json", "chinese-hubert-base/preprocessor_config.json", True),
    (BASE_MODELS_REPO, "chinese-hubert-base/pytorch_model.bin", "chinese-hubert-base/pytorch_model.bin", True),
    (BASE_MODELS_REPO, "chinese-roberta-wwm-ext-large/config.json", "chinese-roberta-wwm-ext-large/config.json", True),
    (BASE_MODELS_REPO, "chinese-roberta-wwm-ext-large/tokenizer.json", "chinese-roberta-wwm-ext-large/tokenizer.json", True),
    (BASE_MODELS_REPO, "chinese-roberta-wwm-ext-large/pytorch_model.bin", "chinese-roberta-wwm-ext-large/pytorch_model.bin", True),
]

DEMO_SUBDIRS = ("sakuya", "ginko")


def _hf_resolve_url(endpoint: str, repo_id: str, filename: str) -> str:
    base = endpoint.rstrip("/")
    return f"{base}/{repo_id}/resolve/main/{filename}"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "gptsovits-v4lora-v5voc-kit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  downloading {dest.name}: {done / (1024*1024):.1f}/{total / (1024*1024):.1f} MB ({pct:.1f}%)", end="", flush=True)
    print("")
    tmp.replace(dest)


def _download_demo_subdir(subdir: str, models_dir: Path, endpoint: str, dry_run: bool) -> int:
    target_dir = models_dir / "characters" / subdir
    if dry_run:
        print(f"[DRY-RUN] Demo repo '{DEMO_WEIGHTS_REPO}' subdir '{subdir}/' -> {target_dir}")
        return 0
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            f"[ERROR] 'huggingface_hub' is required to download demo folder '{subdir}/'. "
            "Install it via: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    os.environ["HF_ENDPOINT"] = endpoint
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DEMO] Fetching {DEMO_WEIGHTS_REPO}/{subdir}/ -> {target_dir}")
    snapshot_download(
        repo_id=DEMO_WEIGHTS_REPO,
        allow_patterns=[f"{subdir}/*"],
        local_dir=str(models_dir / "characters"),
        endpoint=endpoint,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download official GPT-SoVITS v4/v5 base models and optional public demo weights."
    )
    parser.add_argument(
        "--gsv-root",
        default="./GPT-SoVITS",
        help="Path to upstream GPT-SoVITS directory (default: ./GPT-SoVITS)",
    )
    parser.add_argument(
        "--models-dir",
        default="./models",
        help="Local directory for character weights (default: ./models -> models/characters/<id>/)",
    )
    parser.add_argument(
        "--infer-only",
        action="store_true",
        help="Skip training-only checkpoints (e.g. s1v3.ckpt)",
    )
    parser.add_argument(
        "--with-demo",
        default="",
        help="Optional comma-separated demo weights to fetch from WhiteSpirit/sinsemilla-gptsovits-v4 (sakuya,ginko or all)",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="Hugging Face endpoint / mirror URL (defaults to $HF_ENDPOINT or https://huggingface.co)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect local existence and print planned downloads without downloading files",
    )
    args = parser.parse_args()

    gsv_root = Path(args.gsv_root).resolve()
    pretrained_dir = gsv_root / "GPT_SoVITS" / "pretrained_models"
    models_dir = Path(args.models_dir).resolve()
    endpoint = args.endpoint.rstrip("/")

    print(f"Endpoint       : {endpoint}")
    print(f"Pretrained dir : {pretrained_dir}")
    print(f"Characters dir : {models_dir / 'characters'}")
    print(f"Mode           : {'DRY-RUN' if args.dry_run else 'DOWNLOAD'}")
    print("")

    missing = 0
    skipped = 0
    for repo_id, repo_file, rel_dest, infer_req in OFFICIAL_BASE_FILES:
        if args.infer_only and not infer_req:
            continue
        dest = pretrained_dir / rel_dest
        if dest.is_file() and dest.stat().st_size > 0:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP]   {rel_dest} ({size_mb:.1f} MB exists)")
            skipped += 1
            continue
        missing += 1
        url = _hf_resolve_url(endpoint, repo_id, repo_file)
        if args.dry_run:
            print(f"[PLAN]   {rel_dest} <- {url}")
        else:
            print(f"[FETCH]  {rel_dest}")
            _download_file(url, dest)

    demo_raw = args.with_demo.strip().lower()
    if demo_raw:
        chosen = list(DEMO_SUBDIRS) if demo_raw == "all" else [x.strip() for x in demo_raw.split(",") if x.strip()]
        for sub in chosen:
            if sub not in DEMO_SUBDIRS:
                print(f"[WARN] Unknown demo subdir '{sub}'. Valid: {', '.join(DEMO_SUBDIRS)}", file=sys.stderr)
                continue
            rc = _download_demo_subdir(sub, models_dir, endpoint, args.dry_run)
            if rc != 0:
                return rc

    print(f"\nSummary: {skipped} already present, {missing} {'planned' if args.dry_run else 'downloaded'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
