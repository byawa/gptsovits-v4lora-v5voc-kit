"""Acoustic reference audio candidate screener for GPT-SoVITS .list datasets.

Reads a standard GPT-SoVITS annotation `.list` (`wav_path|speaker|lang|text`),
filters clean clips by duration, peak headroom, RMS loudness, edge silence, and
speaking rate, computes voiced F0 statistics via `librosa.pyin`, and exports
ranked candidate lists across emotion buckets (calm / warm / intense) in JSON or TSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

CORE_STRIP = re.compile(r"[\s。、．，！？!?「」『』（）()\[\]【】〔〕…‥ー〜～~・：:；;,\.\-—―\"'’”♪]+")
WARM_KW = re.compile(r"(ありがと|大丈夫|一緒|嬉し|幸せ|優し|安心|おやすみ|おはよう|おかえり)")
INTENSE_KW = re.compile(r"(やめ|ダメ|だめ|違う|許|危な|逃げ|いい加減|うるさ|黙|本気|言った|何|どう|知ら|絶対|馬鹿|バカ)")


def calc_rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * float(np.log10(max(rms, 1e-12)))


def edge_silences(y: np.ndarray, sr: int, thresh_db: float = -42.0) -> Tuple[float, float]:
    win = max(1, int(round(sr * 0.02)))
    n_frames = len(y) // win
    if n_frames == 0:
        return 99.0, 99.0
    frames = y[: n_frames * win].reshape(n_frames, win)
    db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(np.square(frames), axis=1)), 1e-12))
    voiced = np.where(db >= thresh_db)[0]
    if voiced.size == 0:
        return 99.0, 99.0
    lead = float(voiced[0] * win) / sr
    trail = float((n_frames - 1 - voiced[-1]) * win) / sr
    return lead, trail


def voiced_f0_stats(y: np.ndarray, sr: int, fmin: float = 100.0, fmax: float = 580.0) -> Tuple[float, float]:
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    f0, vf, _ = librosa.pyin(y16, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=320)
    valid = f0[vf & ~np.isnan(f0)]
    if valid.size < 10:
        return 0.0, 0.0
    return float(np.median(valid)), float(np.std(valid))


def parse_list(list_path: Path, wav_root: Path | None) -> List[Dict[str, str]]:
    items = []
    for raw in list_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 4:
            continue
        wav_str, spk, lang = parts[0].strip(), parts[1].strip(), parts[2].strip()
        text = "|".join(parts[3:]).strip()
        p = Path(wav_str)
        if not p.is_file() and wav_root is not None:
            p = wav_root / p.name
        items.append({"wav_path": str(p), "speaker": spk, "lang": lang, "text": text})
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Screen clean 4-8s emotion reference audio candidates from a GPT-SoVITS .list file."
    )
    parser.add_argument("--list", required=True, help="Input GPT-SoVITS annotation .list file")
    parser.add_argument("--wav-root", default=None, help="Optional fallback directory for audio filenames")
    parser.add_argument("--out", required=True, help="Output manifest path (.json or .tsv)")
    parser.add_argument("--min-dur", type=float, default=4.0, help="Minimum duration in seconds (default: 4.0)")
    parser.add_argument("--max-dur", type=float, default=8.0, help="Maximum duration in seconds (default: 8.0)")
    parser.add_argument("--max-peak", type=float, default=0.96, help="Maximum absolute peak (default: 0.96)")
    parser.add_argument("--min-rms-db", type=float, default=-24.0, help="Minimum RMS dBFS (default: -24.0)")
    parser.add_argument("--max-rms-db", type=float, default=-10.5, help="Maximum RMS dBFS (default: -10.5)")
    parser.add_argument("--max-edge-sil", type=float, default=0.5, help="Max leading/trailing silence in s (default: 0.5)")
    parser.add_argument("--top-k", type=int, default=5, help="Top candidates per emotion bucket (default: 5)")
    parser.add_argument("--max-f0-eval", type=int, default=150, help="Max pre-filtered clips to run pyin on per bucket")
    args = parser.parse_args()

    list_path = Path(args.list).resolve()
    wav_root = Path(args.wav_root).resolve() if args.wav_root else None
    out_path = Path(args.out).resolve()

    records = parse_list(list_path, wav_root)
    screened = []
    for r in records:
        p = Path(r["wav_path"])
        if not p.is_file():
            continue
        txt = r["text"]
        core = CORE_STRIP.sub("", txt)
        if len(core) < 12:
            continue
        if txt.endswith(("……", "……』", "……。」", "……っ」", "――」")):
            continue
        try:
            y, sr = sf.read(str(p), dtype="float32")
        except Exception:
            continue
        if y.ndim > 1:
            y = y.mean(axis=1)
        dur = len(y) / float(sr) if sr > 0 else 0.0
        if not (args.min_dur <= dur <= args.max_dur):
            continue
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak >= args.max_peak:
            continue
        rms_db = calc_rms_dbfs(y)
        if not (args.min_rms_db <= rms_db <= args.max_rms_db):
            continue
        rate = len(core) / dur
        if not (3.0 <= rate <= 8.0):
            continue
        lead, trail = edge_silences(y, sr)
        if lead > args.max_edge_sil or trail > args.max_edge_sil:
            continue
        screened.append({
            "wav_path": str(p),
            "speaker": r["speaker"],
            "lang": r["lang"],
            "text": txt,
            "dur_s": round(dur, 3),
            "rms_db": round(rms_db, 2),
            "peak": round(peak, 4),
            "lead_sil_s": round(lead, 2),
            "trail_sil_s": round(trail, 2),
            "chars_per_s": round(rate, 2),
        })

    # Pre-rank buckets before running pyin for fast execution on large corpora
    calm_raw = [
        c for c in screened
        if not any(ch in c["text"] for ch in "！!？?…") and -21.0 <= c["rms_db"] <= -16.0
    ]
    calm_raw.sort(key=lambda c: abs(c["dur_s"] - 6.0) + abs(c["rms_db"] + 18.2) * 0.3)

    warm_raw = [
        c for c in screened
        if WARM_KW.search(c["text"]) and not any(ch in c["text"] for ch in "！!") and -21.0 <= c["rms_db"] <= -15.0
    ]
    warm_raw.sort(key=lambda c: abs(c["dur_s"] - 5.8) + abs(c["rms_db"] + 17.5) * 0.25)

    intense_raw = [
        c for c in screened
        if ("！" in c["text"] or "!" in c["text"]) and c["rms_db"] >= -15.5
    ]
    intense_raw.sort(key=lambda c: (0 if INTENSE_KW.search(c["text"]) else 1, -c["rms_db"] * 0.6 + abs(c["dur_s"] - 5.8) * 0.4))

    buckets: Dict[str, List[Dict[str, object]]] = {}
    used = set()
    for name, pool in (("calm", calm_raw), ("warm", warm_raw), ("intense", intense_raw)):
        evaluated = []
        for c in pool[: max(args.top_k, args.max_f0_eval)]:
            if c["wav_path"] in used:
                continue
            y, sr = sf.read(c["wav_path"], dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            f0_med, f0_std = voiced_f0_stats(y, sr)
            evaluated.append({**c, "f0_median_hz": round(f0_med, 1), "f0_std_hz": round(f0_std, 1)})
        if name == "calm":
            evaluated.sort(key=lambda c: (float(c["f0_std_hz"]) / 25.0 + abs(float(c["dur_s"]) - 6.0) * 0.5))
        elif name == "intense":
            evaluated.sort(key=lambda c: (-float(c["rms_db"]) * 0.5 - float(c["f0_std_hz"]) / 50.0))
        picks = evaluated[: args.top_k]
        for p in picks:
            used.add(p["wav_path"])
        buckets[name] = picks

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".tsv":
        cols = [
            "bucket", "wav_path", "dur_s", "rms_db", "peak",
            "f0_median_hz", "f0_std_hz", "chars_per_s", "lead_sil_s", "trail_sil_s", "text",
        ]
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
            writer.writeheader()
            for bucket, rows in buckets.items():
                for row in rows:
                    writer.writerow({"bucket": bucket, **{k: row[k] for k in cols[1:]}})
    else:
        payload = {
            "source_list": str(list_path),
            "total_records": len(records),
            "screened_clean": len(screened),
            "candidates": buckets,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Screened {len(screened)}/{len(records)} clean clips -> wrote "
        + ", ".join(f"{k}={len(v)}" for k, v in buckets.items())
        + f" to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
