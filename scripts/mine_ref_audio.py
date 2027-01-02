"""Semi-automatic emotion-bucketed reference audio miner for GPT-SoVITS.

Supports both `.list` annotation manifests (`wav_path|speaker|lang|text`) and
plain audio directories. Filters clean clips with acoustic quality gates, assigns
emotion buckets via optional external labels (`--emotion-map`, Priority 1) or
text + acoustic heuristics (Priority 2), exports Top-N audition folders
(`<out_dir>/<emotion>/`), writes a summary table (TSV + JSON), and outputs a
ready-to-paste `emotions:` YAML snippet for `characters/*.yaml`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

AUDIO_EXTS = {".wav", ".ogg", ".flac", ".mp3"}
DEFAULT_BUCKETS = ("calm", "warm", "angry", "cold", "sad")

CORE_STRIP = re.compile(r"[\s。、．，！？!?「」『』（）()\[\]【】〔〕…‥ー〜～~・：:；;,\.\-—―\"'’”♪]+")
WARM_KW = re.compile(r"(ありがと|大丈夫|一緒|嬉し|幸せ|優し|安心|おやすみ|おはよう|おかえり|気をつけて|心配|休んで|よかったら|お疲れ)")
ANGRY_KW = re.compile(r"(やめ|ダメ|だめ|許さ|いい加減|うるさ|黙れ|何を見て|ふざけ|怒|ひどい|最低|馬鹿|バカ|言わないで)")
COLD_KW = re.compile(r"(もういい|結構です|関係ない|嘘です|呆れ|何度|わけない|訳ない|勝手|知りません|別に|つまらない)")
SAD_KW = re.compile(r"(ごめん|すみません|寂し|悲し|辛|つら|苦し|疲れ|無理|泣|もうダメ|仕方ない|ため息|一人)")


def calc_rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * float(np.log10(max(rms, 1e-12)))


def silence_profile(
    y: np.ndarray,
    sr: int,
    win_ms: float = 20.0,
    thresh_db: float = -42.0,
) -> Tuple[float, float, float, float]:
    """Return (lead_sil_s, trail_sil_s, max_internal_sil_s, voiced_ratio)."""
    win = max(1, int(round(sr * (win_ms / 1000.0))))
    n_frames = len(y) // win
    if n_frames == 0:
        return 99.0, 99.0, 99.0, 0.0
    frames = y[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    voiced_mask = db >= thresh_db
    voiced_idx = np.where(voiced_mask)[0]
    if voiced_idx.size == 0:
        return 99.0, 99.0, 99.0, 0.0

    first_v, last_v = int(voiced_idx[0]), int(voiced_idx[-1])
    lead = float(first_v * win) / sr
    trail = float((n_frames - 1 - last_v) * win) / sr
    voiced_ratio = float(np.mean(voiced_mask))

    max_internal_frames = 0
    cur = 0
    for is_v in voiced_mask[first_v : last_v + 1]:
        if not is_v:
            cur += 1
            if cur > max_internal_frames:
                max_internal_frames = cur
        else:
            cur = 0
    max_internal_s = float(max_internal_frames * win) / sr
    return lead, trail, max_internal_s, voiced_ratio


def voiced_f0_stats(y: np.ndarray, sr: int, fmin: float = 100.0, fmax: float = 580.0) -> Tuple[float, float]:
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    f0, vf, _ = librosa.pyin(y16, fmin=fmin, fmax=fmax, sr=16000, frame_length=1024, hop_length=320)
    valid = f0[vf & ~np.isnan(f0)]
    if valid.size < 8:
        return 0.0, 0.0
    return float(np.median(valid)), float(np.std(valid))


def parse_list(list_path: Path, wav_root: Optional[Path]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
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


def scan_audio_dir(audio_dir: Path) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for p in sorted(audio_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            items.append({"wav_path": str(p), "speaker": "", "lang": "ja", "text": ""})
    return items


def load_emotion_map(map_path: Path) -> Tuple[Dict[str, str], List[Tuple[re.Pattern[str], str]]]:
    """Load optional external emotion labels from CSV/TSV or JSON.

    Supported formats:
      - CSV/TSV: columns like `file`/`filename`/`wav_path`/`stem` and `emotion`/`bucket`/`label`
      - JSON exact map: `{"clip_01.wav": "angry", "clip_02": "calm"}`
      - JSON rule map: `{"exact": {...}, "regex": [{"pattern": ".*_ang_.*", "emotion": "angry"}]}`
        or `{"angry": ["_ang_", "shout"], "warm": ["smile"]}`
    """
    exact: Dict[str, str] = {}
    regex_rules: List[Tuple[re.Pattern[str], str]] = []
    suffix = map_path.suffix.lower()

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with map_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            if not reader.fieldnames:
                return exact, regex_rules
            lower_fields = {fn.lower().strip(): fn for fn in reader.fieldnames}
            key_col = next(
                (lower_fields[k] for k in ("wav_path", "filename", "file", "stem", "name", "id") if k in lower_fields),
                reader.fieldnames[0],
            )
            emo_col = next(
                (lower_fields[k] for k in ("emotion", "bucket", "label", "facet", "tag") if k in lower_fields),
                reader.fieldnames[1] if len(reader.fieldnames) > 1 else reader.fieldnames[0],
            )
            for row in reader:
                k = (row.get(key_col) or "").strip()
                v = (row.get(emo_col) or "").strip().lower()
                if not k or not v:
                    continue
                exact[k] = v
                exact[Path(k).name] = v
                exact[Path(k).stem] = v
        return exact, regex_rules

    data = json.loads(map_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Unsupported emotion-map JSON root type: {type(data).__name__}")

    if "exact" in data and isinstance(data["exact"], dict):
        for k, v in data["exact"].items():
            emo = str(v).strip().lower()
            if emo:
                exact[str(k)] = emo
                exact[Path(str(k)).name] = emo
                exact[Path(str(k)).stem] = emo
    if "regex" in data and isinstance(data["regex"], list):
        for rule in data["regex"]:
            if isinstance(rule, dict) and rule.get("pattern") and rule.get("emotion"):
                regex_rules.append((re.compile(str(rule["pattern"]), re.IGNORECASE), str(rule["emotion"]).strip().lower()))

    if "exact" not in data and "regex" not in data:
        for k, v in data.items():
            if isinstance(v, list):
                emo = str(k).strip().lower()
                for pat in v:
                    regex_rules.append((re.compile(str(pat), re.IGNORECASE), emo))
            elif isinstance(v, str):
                emo = v.strip().lower()
                exact[str(k)] = emo
                exact[Path(str(k)).name] = emo
                exact[Path(str(k)).stem] = emo
    return exact, regex_rules


def match_external_emotion(
    wav_path: str,
    exact: Dict[str, str],
    regex_rules: List[Tuple[re.Pattern[str], str]],
) -> Optional[str]:
    p = Path(wav_path)
    for key in (wav_path, p.name, p.stem):
        if key in exact:
            return exact[key]
    for pat, emo in regex_rules:
        if pat.search(wav_path) or pat.search(p.name):
            return emo
    return None


def export_clip(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(str(src), str(dst))
    elif mode == "hardlink":
        os.link(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))


def score_heuristic_bucket(bucket: str, c: Dict[str, object]) -> float:
    """Compute a lower-is-better rank score for heuristic bucket assignment."""
    txt = str(c["text"])
    dur = float(c["dur_s"])
    rms = float(c["rms_db"])
    rate = float(c["chars_per_s"])
    f0_med = float(c.get("f0_median_hz") or 0.0)
    f0_std = float(c.get("f0_std_hz") or 0.0)
    has_bang = ("！" in txt or "!" in txt)
    has_q = ("？" in txt or "?" in txt)
    has_ell = ("……" in txt or "…" in txt)

    if bucket == "calm":
        pen = 2.5 if has_bang else 0.0
        pen += 1.0 if has_q else 0.0
        pen += 0.8 if has_ell else 0.0
        return pen + abs(rms + 18.5) * 0.35 + (f0_std / 30.0) + abs(dur - 5.8) * 0.35
    if bucket == "warm":
        kw = 0.0 if WARM_KW.search(txt) else 2.0
        pen = 2.0 if has_bang else 0.0
        return kw + pen + abs(rms + 17.8) * 0.3 + abs(dur - 5.6) * 0.35
    if bucket == "angry":
        kw = 0.0 if ANGRY_KW.search(txt) else 2.0
        bang = 0.0 if has_bang else 2.2
        return kw + bang + (-rms) * 0.45 - (f0_std / 55.0) - max(0.0, rate - 4.0) * 0.2
    if bucket == "cold":
        kw = 0.0 if COLD_KW.search(txt) else 2.0
        pen = 1.8 if has_bang else 0.0
        low_f0 = (f0_med / 180.0) if f0_med > 0 else 1.2
        return kw + pen + low_f0 + (f0_std / 40.0) + abs(rms + 16.5) * 0.25
    if bucket == "sad":
        kw = 0.0 if SAD_KW.search(txt) else 2.2
        ell = 0.0 if has_ell else 0.8
        pen = 2.5 if has_bang else 0.0
        return kw + ell + pen + max(0.0, rms + 19.5) * 0.45 + max(0.0, rate - 4.2) * 0.4
    return abs(dur - 5.8) + abs(rms + 17.5) * 0.3


def build_yaml_snippet(buckets: Dict[str, List[Dict[str, object]]]) -> str:
    lines = [
        "# Auto-generated emotion reference snippet (paste into characters/<id>.yaml)",
        "# Review & audition each exported clip before locking production presets.",
        "emotions:",
    ]
    for emo, rows in buckets.items():
        if not rows:
            continue
        top = rows[0]
        exp_path = str(top["exported_path"]).replace("\\", "/")
        prompt_text = str(top["text"]).replace('"', '\\"')
        lines.append(f"  {emo}:")
        lines.append(f'    label: "{emo}"')
        lines.append(f'    ref_wav: "{exp_path}"')
        lines.append(f'    prompt_text: "{prompt_text}"')
        lines.append(f'    hint: ""')
        if len(rows) > 1:
            alts = ", ".join(Path(str(r["exported_path"])).name for r in rows[1:])
            lines.append(f"    # alternates: {alts}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Semi-automatic emotion-bucketed reference audio miner for GPT-SoVITS."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--list", help="Input GPT-SoVITS annotation .list file (wav|speaker|lang|text)")
    src_group.add_argument("--audio-dir", help="Input directory of audio files (used when no .list is available)")

    parser.add_argument("--wav-root", default=None, help="Optional fallback directory for filenames in --list")
    parser.add_argument("--out-dir", default=None, help="Output directory for <emotion>/ clips, TSV/JSON & YAML snippet")
    parser.add_argument("--out", default=None, help="Optional standalone manifest path (.json or .tsv)")
    parser.add_argument(
        "--emotion-map",
        default=None,
        help="Optional CSV/TSV/JSON mapping external filenames or regex rules to emotion buckets (Priority 1)",
    )
    parser.add_argument(
        "--buckets",
        default=",".join(DEFAULT_BUCKETS),
        help=f"Comma-separated target emotion buckets (default: {','.join(DEFAULT_BUCKETS)})",
    )
    parser.add_argument("--min-dur", type=float, default=3.5, help="Minimum duration in seconds (default: 3.5)")
    parser.add_argument("--max-dur", type=float, default=8.0, help="Maximum duration in seconds (default: 8.0)")
    parser.add_argument("--max-peak", type=float, default=0.97, help="Maximum abs peak before clipping (default: 0.97)")
    parser.add_argument("--min-rms-db", type=float, default=-26.0, help="Minimum RMS dBFS (default: -26.0)")
    parser.add_argument("--max-rms-db", type=float, default=-10.0, help="Maximum RMS dBFS (default: -10.0)")
    parser.add_argument("--min-voiced-ratio", type=float, default=0.55, help="Minimum voiced ratio (default: 0.55)")
    parser.add_argument("--max-edge-sil", type=float, default=0.55, help="Max leading/trailing silence s (default: 0.55)")
    parser.add_argument("--max-internal-sil", type=float, default=1.2, help="Max internal silence run s (default: 1.2)")
    parser.add_argument("--top-k", type=int, default=5, help="Top N candidates per emotion bucket (default: 5)")
    parser.add_argument("--max-f0-eval", type=int, default=120, help="Max pre-ranked clips to run pyin per bucket")
    parser.add_argument(
        "--link-mode",
        choices=("copy", "symlink", "hardlink"),
        default="copy",
        help="How to place clips into <out-dir>/<emotion>/ (default: copy)",
    )
    parser.add_argument("--no-export", action="store_true", help="Skip copying/linking audio files into <out-dir>")
    args = parser.parse_args()

    if not args.out_dir and not args.out:
        parser.error("Provide at least one of --out-dir or --out.")

    target_buckets = [b.strip().lower() for b in args.buckets.split(",") if b.strip()]
    if not target_buckets:
        parser.error("--buckets must contain at least one emotion name.")

    if args.list:
        list_path = Path(args.list).resolve()
        wav_root = Path(args.wav_root).resolve() if args.wav_root else None
        records = parse_list(list_path, wav_root)
        source_desc = str(list_path)
    else:
        audio_dir = Path(args.audio_dir).resolve()
        records = scan_audio_dir(audio_dir)
        source_desc = str(audio_dir)

    exact_map: Dict[str, str] = {}
    regex_rules: List[Tuple[re.Pattern[str], str]] = []
    if args.emotion_map:
        exact_map, regex_rules = load_emotion_map(Path(args.emotion_map).resolve())

    screened: List[Dict[str, object]] = []
    for r in records:
        p = Path(r["wav_path"])
        if not p.is_file():
            continue
        txt = r["text"]
        core = CORE_STRIP.sub("", txt) if txt else ""
        if txt and len(core) < 10:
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
        rate = (len(core) / dur) if (txt and dur > 0) else 0.0
        if txt and not (2.2 <= rate <= 8.8):
            continue
        lead, trail, max_internal, voiced_ratio = silence_profile(y, sr)
        if lead > args.max_edge_sil or trail > args.max_edge_sil:
            continue
        if max_internal > args.max_internal_sil or voiced_ratio < args.min_voiced_ratio:
            continue

        ext_label = match_external_emotion(str(p), exact_map, regex_rules) if (exact_map or regex_rules) else None
        screened.append({
            "source_path": str(p),
            "speaker": r["speaker"],
            "lang": r["lang"],
            "text": txt,
            "dur_s": round(dur, 3),
            "rms_db": round(rms_db, 2),
            "peak": round(peak, 4),
            "voiced_ratio": round(voiced_ratio, 3),
            "lead_sil_s": round(lead, 2),
            "trail_sil_s": round(trail, 2),
            "max_internal_sil_s": round(max_internal, 2),
            "chars_per_s": round(rate, 2),
            "ext_emotion": ext_label,
            "f0_median_hz": 0.0,
            "f0_std_hz": 0.0,
        })

    # Priority 1: clips matched by --emotion-map go directly into their labeled bucket
    ext_pools: Dict[str, List[Dict[str, object]]] = {b: [] for b in target_buckets}
    unlabeled: List[Dict[str, object]] = []
    for c in screened:
        lbl = c["ext_emotion"]
        if isinstance(lbl, str) and lbl in ext_pools:
            ext_pools[lbl].append({**c, "label_source": "emotion_map"})
        else:
            unlabeled.append(c)

    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    buckets: Dict[str, List[Dict[str, object]]] = {}
    used_paths = set()

    for b in target_buckets:
        picks: List[Dict[str, object]] = []
        ext_list = list(ext_pools[b])
        if ext_list:
            ext_list.sort(key=lambda c: (abs(float(c["dur_s"]) - 5.8) - float(c["voiced_ratio"]) * 2.0))
            for c in ext_list[: max(args.top_k, args.max_f0_eval)]:
                if len(picks) >= args.top_k or c["source_path"] in used_paths:
                    continue
                y, sr = sf.read(str(c["source_path"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                f0_med, f0_std = voiced_f0_stats(y, sr)
                picks.append({**c, "f0_median_hz": round(f0_med, 1), "f0_std_hz": round(f0_std, 1)})
                used_paths.add(c["source_path"])

        need = args.top_k - len(picks)
        if need > 0:
            avail = [c for c in unlabeled if c["source_path"] not in used_paths]
            avail.sort(key=lambda c: score_heuristic_bucket(b, c))
            evaluated = []
            for c in avail[: max(need, args.max_f0_eval)]:
                y, sr = sf.read(str(c["source_path"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                f0_med, f0_std = voiced_f0_stats(y, sr)
                item = {
                    **c,
                    "label_source": "heuristic",
                    "f0_median_hz": round(f0_med, 1),
                    "f0_std_hz": round(f0_std, 1),
                }
                item["_score"] = score_heuristic_bucket(b, item)
                evaluated.append(item)
            evaluated.sort(key=lambda c: float(c["_score"]))
            for c in evaluated[:need]:
                c.pop("_score", None)
                picks.append(c)
                used_paths.add(c["source_path"])

        final_picks: List[Dict[str, object]] = []
        for rank, c in enumerate(picks, 1):
            src_p = Path(str(c["source_path"]))
            exported_path = str(src_p)
            if out_dir is not None and not args.no_export:
                dst_p = out_dir / b / f"{rank:02d}_{src_p.name}"
                export_clip(src_p, dst_p, args.link_mode)
                exported_path = str(dst_p)
            final_picks.append({"rank": rank, "bucket": b, "exported_path": exported_path, **c})
        buckets[b] = final_picks

    cols = [
        "bucket", "rank", "label_source", "exported_path", "source_path",
        "dur_s", "rms_db", "peak", "voiced_ratio", "max_internal_sil_s",
        "f0_median_hz", "f0_std_hz", "chars_per_s", "text",
    ]

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tsv_path = out_dir / "candidates_summary.tsv"
        with tsv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
            writer.writeheader()
            for b in target_buckets:
                for row in buckets[b]:
                    writer.writerow({k: row.get(k, "") for k in cols})
        json_path = out_dir / "candidates_summary.json"
        json_path.write_text(
            json.dumps(
                {
                    "source": source_desc,
                    "total_records": len(records),
                    "screened_clean": len(screened),
                    "buckets": target_buckets,
                    "candidates": buckets,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        yaml_path = out_dir / "emotions_snippet.yaml"
        yaml_path.write_text(build_yaml_snippet(buckets), encoding="utf-8")

    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".tsv":
            with out_p.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
                writer.writeheader()
                for b in target_buckets:
                    for row in buckets[b]:
                        writer.writerow({k: row.get(k, "") for k in cols})
        else:
            out_p.write_text(
                json.dumps(
                    {
                        "source": source_desc,
                        "total_records": len(records),
                        "screened_clean": len(screened),
                        "buckets": target_buckets,
                        "candidates": buckets,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    summary = ", ".join(
        f"{b}={len(buckets[b])}(map:{sum(1 for r in buckets[b] if r['label_source']=='emotion_map')})"
        for b in target_buckets
    )
    print(f"Screened {len(screened)}/{len(records)} clean clips -> {summary}")
    if out_dir is not None:
        print(f"Exported audition dir: {out_dir}")
    if args.out:
        print(f"Wrote manifest: {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
