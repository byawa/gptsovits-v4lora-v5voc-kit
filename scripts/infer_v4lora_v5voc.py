"""Generic Japanese TTS inference wrapper for GPT-SoVITS (v4 LoRA + v5 Vocoder).

Key features:
  - Initializes GPT-SoVITS v4 base weights first, then merges v4 LoRA weights.
  - Swaps in v5 48 kHz vocoder.pth (strict=True, 194 keys) at runtime.
  - Sets CUDAGraph=0 and parallel_infer=False / use_cuda_graph=False for Blackwell sm_120.
  - Dynamic T2S early-stop cap + pre-vocoder abort guard + 4-tier silence-loop retry.
  - Downward-only anti-clipping peak ceiling (-1.0 dBFS) + 0.3s trailing silence trim.
    Never boosts output gain positively and never attenuates input reference WAVs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("CUDAGraph", "0")

import numpy as np
import soundfile as sf
import torch


class _TokenLimitExceeded(RuntimeError):
    def __init__(self, n_tokens: int, limit_tokens: int):
        self.n_tokens = n_tokens
        self.limit_tokens = limit_tokens
        super().__init__(f"semantic_tokens={n_tokens} > limit={limit_tokens}")


def count_effective_chars(text: str) -> int:
    cleaned = re.sub(r"[\s。、．，！？!?「」『』（）()…―—ー・\.,:;\"']+", "", text)
    return max(1, len(cleaned))


def calc_max_allowed_dur(text: str) -> float:
    return max(12.0, count_effective_chars(text) * 0.45)


def analyze_silence(
    audio: np.ndarray,
    sr: int,
    text: str,
    win_ms: float = 50.0,
    silence_thresh_db: float = -45.0,
    max_consec_silence_s: float = 1.5,
    max_silence_ratio: float = 0.45,
) -> Dict[str, object]:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    n_samples = audio.shape[0]
    dur = n_samples / float(sr) if sr > 0 else 0.0
    if n_samples == 0 or sr <= 0:
        return {
            "passed": False,
            "reasons": ["empty_audio"],
            "dur_s": 0.0,
            "rms": 0.0,
            "rms_db": -120.0,
            "peak": 0.0,
            "max_consec_silence_s": 0.0,
            "max_silence_sec": 0.0,
            "silence_ratio": 1.0,
            "max_allowed_dur_s": 0.0,
        }

    overall_rms = float(np.sqrt(np.mean(np.square(audio))))
    overall_rms_db = 20.0 * float(np.log10(max(overall_rms, 1e-12)))
    peak = float(np.max(np.abs(audio)))

    win = max(1, int(round(sr * (win_ms / 1000.0))))
    n_frames = max(1, n_samples // win)
    usable = audio[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(np.square(usable), axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    is_silent = frame_db < silence_thresh_db

    max_run = 0
    cur_run = 0
    for s in is_silent:
        if s:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    max_consec_s = max_run * (win / float(sr))
    silence_ratio = float(np.mean(is_silent))
    max_allowed_dur = calc_max_allowed_dur(text)

    reasons = []
    if max_consec_s > max_consec_silence_s:
        reasons.append(f"consec_silence>{max_consec_silence_s:.1f}s ({max_consec_s:.2f}s)")
    if silence_ratio > max_silence_ratio:
        reasons.append(f"silence_ratio>{max_silence_ratio:.2f} ({silence_ratio:.2f})")
    if dur > max_allowed_dur:
        reasons.append(f"dur>{max_allowed_dur:.2f}s ({dur:.2f}s)")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "dur_s": round(dur, 3),
        "rms": round(overall_rms, 4),
        "rms_db": round(overall_rms_db, 2),
        "peak": round(peak, 4),
        "max_consec_silence_s": round(max_consec_s, 3),
        "max_silence_sec": round(max_consec_s, 3),
        "silence_ratio": round(silence_ratio, 4),
        "max_allowed_dur_s": round(max_allowed_dur, 2),
    }


def trim_leading_silence(
    audio: np.ndarray,
    sr: int,
    win_ms: float = 10.0,
    silence_thresh_db: float = -45.0,
    keep_lead_s: float = 0.05,
) -> np.ndarray:
    """Trim dead-air leading silence using short frames while keeping keep_lead_s natural onset."""
    if audio.size == 0 or sr <= 0:
        return audio
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    win = max(1, int(round(sr * (win_ms / 1000.0))))
    n_frames = mono.shape[0] // win
    if n_frames == 0:
        return audio
    usable = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(np.square(usable), axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    voiced = np.where(frame_db >= silence_thresh_db)[0]
    if voiced.size == 0:
        return audio
    first_voiced_start = int(voiced[0] * win)
    keep_samples = int(round(sr * keep_lead_s))
    cut_start = max(0, first_voiced_start - keep_samples)
    if cut_start > 0:
        return audio[cut_start:]
    return audio


def trim_trailing_silence(
    audio: np.ndarray,
    sr: int,
    win_ms: float = 50.0,
    silence_thresh_db: float = -45.0,
    keep_tail_s: float = 0.3,
) -> np.ndarray:
    if audio.size == 0 or sr <= 0:
        return audio
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    win = max(1, int(round(sr * (win_ms / 1000.0))))
    n_frames = mono.shape[0] // win
    if n_frames == 0:
        return audio
    usable = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(np.square(usable), axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    voiced = np.where(frame_db >= silence_thresh_db)[0]
    if voiced.size == 0:
        return audio
    last_voiced_end = int((voiced[-1] + 1) * win)
    keep_samples = int(round(sr * keep_tail_s))
    cut_end = min(audio.shape[0], last_voiced_end + keep_samples)
    return audio[:cut_end] if cut_end < audio.shape[0] else audio


def compress_internal_silence(
    audio: np.ndarray,
    sr: int,
    win_ms: float = 50.0,
    silence_thresh_db: float = -45.0,
    max_internal_silence_s: float = 1.2,
    target_silence_s: float = 0.55,
    fade_ms: float = 10.0,
) -> np.ndarray:
    """Compress abnormal internal dead-air runs (> max_internal_silence_s) with smooth cosine crossfade."""
    if audio.size == 0 or sr <= 0:
        return audio
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    win = max(1, int(round(sr * (win_ms / 1000.0))))
    n_frames = mono.shape[0] // win
    if n_frames < 2:
        return audio
    usable = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(np.square(usable), axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    is_silent = frame_db < silence_thresh_db

    max_frames = int(round(max_internal_silence_s * 1000.0 / win_ms))
    target_frames = max(2, int(round(target_silence_s * 1000.0 / win_ms)))
    fade_samples = max(1, int(round(sr * (fade_ms / 1000.0))))

    segments = []
    i = 0
    changed = False
    while i < n_frames:
        if not is_silent[i]:
            j = i
            while j < n_frames and not is_silent[j]:
                j += 1
            segments.append(audio[i * win : j * win].astype(np.float32, copy=True))
            i = j
        else:
            j = i
            while j < n_frames and is_silent[j]:
                j += 1
            run_len = j - i
            is_internal = (i > 0 and j < n_frames)
            if is_internal and run_len > max_frames:
                half = target_frames // 2
                left_part = audio[i * win : (i + half) * win].astype(np.float32, copy=True)
                right_part = audio[(j - (target_frames - half)) * win : j * win].astype(np.float32, copy=True)
                if left_part.size > fade_samples:
                    ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32))
                    left_part[-fade_samples:] *= ramp
                if right_part.size > fade_samples:
                    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32))
                    right_part[:fade_samples] *= ramp
                segments.append(np.concatenate([left_part, right_part]))
                changed = True
            else:
                segments.append(audio[i * win : j * win].astype(np.float32, copy=True))
            i = j

    if n_frames * win < audio.shape[0]:
        segments.append(audio[n_frames * win :].astype(np.float32, copy=True))
    if not changed:
        return audio
    return np.concatenate(segments)


def apply_peak_ceiling_only(audio: np.ndarray, peak_ceiling_db: float = -1.0) -> tuple[np.ndarray, float]:
    """Downward-only peak limiter (-1.0 dBFS). Never boosts quiet audio."""
    if audio.size == 0:
        return audio, 0.0
    out = audio.astype(np.float32, copy=True)
    peak_ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(out)))
    gain_db = 0.0
    if peak > peak_ceiling and peak > 0.0:
        atten = peak_ceiling / peak
        out = out * atten
        gain_db = round(20.0 * math.log10(atten), 2)
    out = np.clip(out, -peak_ceiling, peak_ceiling)
    return out, gain_db


class V4LoRAV5VocoderTTS:
    TOKENS_PER_SEC = 25

    def __init__(
        self,
        gsv_root: str | Path,
        gpt_weights_path: str | Path,
        v4_base_path: str | Path,
        v4_lora_path: str | Path,
        v5_vocoder_path: str | Path | None = None,
        device: str = "cuda",
        is_half: bool = True,
    ):
        gsv_root = Path(gsv_root).resolve()
        # Capture working directory BEFORE importing TTS_infer_pack.TTS (now_dir trap)
        os.chdir(str(gsv_root))
        for p in (str(gsv_root), str(gsv_root / "GPT_SoVITS"), str(gsv_root / "GPT_SoVITS" / "eres2net")):
            if p not in sys.path:
                sys.path.insert(0, p)

        from TTS_infer_pack.TTS import TTS, TTS_Config

        gpt_weights_path = str(Path(gpt_weights_path).resolve())
        v4_base_path = str(Path(v4_base_path).resolve())
        v4_lora_path = str(Path(v4_lora_path).resolve())

        cfg = TTS_Config({
            "v4": {
                "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
                "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
                "device": device,
                "is_half": is_half,
                "t2s_weights_path": gpt_weights_path,
                "version": "v4",
                "vits_weights_path": v4_base_path,
            }
        })
        cfg.update_version("v4")
        cfg.t2s_weights_path = gpt_weights_path
        cfg.vits_weights_path = v4_base_path
        cfg.device = device
        cfg.is_half = is_half

        self.gpt_weights_path = gpt_weights_path
        self.v4_base_path = v4_base_path
        self.v4_lora_path = v4_lora_path
        self.v5_vocoder_path = str(Path(v5_vocoder_path).resolve()) if v5_vocoder_path is not None else None
        self.device = device
        self.is_half = is_half
        self.vocoder_load_status = "v4_default"

        self.tts = TTS(cfg)
        # Merge LoRA onto base s2Gv4.pth
        self.tts.init_vits_weights(v4_lora_path)

        if self.v5_vocoder_path is not None:
            v5_sd = torch.load(self.v5_vocoder_path, map_location="cpu", weights_only=False)
            load_res = self.tts.vocoder.load_state_dict(v5_sd, strict=True)
            self.tts.vocoder = self.tts.vocoder.eval()
            if is_half and str(device) != "cpu":
                self.tts.vocoder = self.tts.vocoder.half()
            self.tts.vocoder = self.tts.vocoder.to(device)
            self.vocoder_load_status = str(load_res)

        self._orig_hz = self.tts.configs.hz
        self._orig_max_sec = self.tts.configs.max_sec
        self._orig_vocoder_synth = self.tts.using_vocoder_synthesis
        self._active_token_limit: int | None = None
        self._aborted_info: str | None = None

        def _guarded_vocoder_synth(semantic_tokens, phones, speed=1.0, sample_steps=None, cfg_rate=None):
            if self._active_token_limit is not None:
                n_tok = int(semantic_tokens.shape[-1])
                if n_tok > self._active_token_limit:
                    self._aborted_info = f"t2s_early_abort:tokens={n_tok}>{self._active_token_limit}"
                    raise _TokenLimitExceeded(n_tok, self._active_token_limit)
            return self._orig_vocoder_synth(
                semantic_tokens, phones, speed=speed, sample_steps=sample_steps, cfg_rate=cfg_rate
            )

        self.tts.using_vocoder_synthesis = _guarded_vocoder_synth

    def switch_character(self, gpt_weights_path: str | Path, v4_lora_path: str | Path) -> None:
        """Hot-swap GPT + v4 LoRA weights while keeping only one character resident in VRAM."""
        import gc

        gpt_abs = str(Path(gpt_weights_path).resolve())
        lora_abs = str(Path(v4_lora_path).resolve())
        if gpt_abs == self.gpt_weights_path and lora_abs == self.v4_lora_path:
            return

        self.tts.configs.default_configs["v4"]["vits_weights_path"] = self.v4_base_path

        if hasattr(self.tts, "prompt_cache") and isinstance(self.tts.prompt_cache, dict):
            self.tts.prompt_cache.clear()
            self.tts.prompt_cache.update({
                "ref_audio_path": None,
                "prompt_semantic": None,
                "refer_spec": [],
                "prompt_text": None,
                "prompt_lang": None,
                "phones": None,
                "bert_features": None,
                "norm_text": None,
                "aux_ref_audio_paths": [],
            })

        if gpt_abs != self.gpt_weights_path:
            self.tts.init_t2s_weights(gpt_abs)
            self.gpt_weights_path = gpt_abs

        if lora_abs != self.v4_lora_path:
            self.tts.init_vits_weights(lora_abs)
            self.v4_lora_path = lora_abs

        if self.v5_vocoder_path is not None:
            v5_sd = torch.load(self.v5_vocoder_path, map_location="cpu", weights_only=False)
            load_res = self.tts.vocoder.load_state_dict(v5_sd, strict=True)
            self.tts.vocoder = self.tts.vocoder.eval()
            if self.is_half and str(self.device) != "cpu":
                self.tts.vocoder = self.tts.vocoder.half()
            self.tts.vocoder = self.tts.vocoder.to(self.device)
            self.vocoder_load_status = str(load_res)

        self._orig_hz = self.tts.configs.hz
        self._orig_max_sec = self.tts.configs.max_sec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def synthesize(
        self,
        text: str,
        ref_wav: str | Path,
        prompt_text: str,
        out_path: str | Path,
        text_lang: str = "ja",
        prompt_lang: str = "ja",
        seed: int = 42,
        temperature: float = 0.8,
        top_k: int = 10,
        top_p: float = 0.9,
        speed_factor: float = 1.0,
        peak_limiter: bool = True,
    ) -> Dict[str, object]:
        ref_wav_abs = str(Path(ref_wav).resolve())
        out_path_abs = Path(out_path).resolve()

        attempts = [
            {"tier": 1, "text_split_method": "cut0", "repetition_penalty": 1.35, "seed": seed},
            {"tier": 2, "text_split_method": "cut0", "repetition_penalty": 1.50, "seed": seed + 1},
            {"tier": 3, "text_split_method": "cut0", "repetition_penalty": 1.50, "seed": seed + 2},
            {"tier": 4, "text_split_method": "cut5", "repetition_penalty": 1.35, "seed": seed},
        ]

        max_allowed_dur = calc_max_allowed_dur(text)
        token_limit = int(math.ceil(max_allowed_dur * self.TOKENS_PER_SEC))

        t_total_start = time.perf_counter()
        history = []
        chosen_audio = None
        chosen_sr = 48000
        chosen_attempt = None
        chosen_diag = None

        try:
            for att in attempts:
                # Keep early-stop cap active even in Tier 4 (cut5) to prevent runaway silence loops
                self.tts.configs.hz = self.TOKENS_PER_SEC
                self.tts.configs.max_sec = int(math.ceil(max_allowed_dur)) + 1
                self._active_token_limit = token_limit

                req = {
                    "text": text,
                    "text_lang": text_lang,
                    "ref_audio_path": ref_wav_abs,
                    "prompt_text": prompt_text,
                    "prompt_lang": prompt_lang,
                    "top_k": top_k,
                    "top_p": top_p,
                    "temperature": temperature,
                    "repetition_penalty": att["repetition_penalty"],
                    "text_split_method": att["text_split_method"],
                    "batch_size": 1,
                    "speed_factor": speed_factor,
                    "seed": att["seed"],
                    "parallel_infer": False,
                    "use_cuda_graph": False,
                    "return_fragment": False,
                }
                t0 = time.perf_counter()
                self._aborted_info = None
                try:
                    gen = self.tts.run(req)
                    sr, audio_int16 = next(gen)
                except _TokenLimitExceeded as exc:
                    history.append({
                        "tier": att["tier"],
                        "split": att["text_split_method"],
                        "rp": att["repetition_penalty"],
                        "seed": att["seed"],
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "passed": False,
                        "aborted_before_vocoder": True,
                        "reasons": [f"t2s_early_abort:tokens={exc.n_tokens}>{exc.limit_tokens}"],
                    })
                    continue

                if self._aborted_info is not None:
                    history.append({
                        "tier": att["tier"],
                        "split": att["text_split_method"],
                        "rp": att["repetition_penalty"],
                        "seed": att["seed"],
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "passed": False,
                        "aborted_before_vocoder": True,
                        "reasons": [self._aborted_info],
                    })
                    self._aborted_info = None
                    continue

                audio_np = audio_int16.astype(np.float32) / 32768.0
                diag = analyze_silence(audio_np, int(sr), text)
                history.append({
                    "tier": att["tier"],
                    "split": att["text_split_method"],
                    "rp": att["repetition_penalty"],
                    "seed": att["seed"],
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "aborted_before_vocoder": False,
                    **diag,
                })

                if chosen_diag is None or diag["passed"] or (
                    not chosen_diag["passed"]
                    and diag["max_consec_silence_s"] < chosen_diag["max_consec_silence_s"]
                ):
                    chosen_audio = audio_np
                    chosen_sr = int(sr)
                    chosen_attempt = att
                    chosen_diag = diag

                if diag["passed"]:
                    break
        finally:
            self.tts.configs.hz = self._orig_hz
            self.tts.configs.max_sec = self._orig_max_sec
            self._active_token_limit = None

        if chosen_audio is None:
            raise RuntimeError("All synthesis attempts aborted by silence-loop guard.")

        trimmed_audio = trim_leading_silence(chosen_audio, chosen_sr, keep_lead_s=0.05)
        trimmed_audio = trim_trailing_silence(trimmed_audio, chosen_sr, keep_tail_s=0.3)
        trimmed_audio = compress_internal_silence(
            trimmed_audio, chosen_sr, max_internal_silence_s=1.2, target_silence_s=0.55
        )
        gain_db = 0.0
        if peak_limiter:
            trimmed_audio, gain_db = apply_peak_ceiling_only(trimmed_audio, peak_ceiling_db=-1.0)

        final_diag = analyze_silence(trimmed_audio, chosen_sr, text)
        out_path_abs.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path_abs), trimmed_audio, chosen_sr, subtype="PCM_16")

        return {
            "out_path": str(out_path_abs),
            "hit_tier": chosen_attempt["tier"],
            "retries": chosen_attempt["tier"] - 1,
            "hit_split": chosen_attempt["text_split_method"],
            "hit_rp": chosen_attempt["repetition_penalty"],
            "hit_seed": chosen_attempt["seed"],
            "total_elapsed_s": round(time.perf_counter() - t_total_start, 2),
            "sr": chosen_sr,
            "final_dur_s": final_diag["dur_s"],
            "output_gain_db": gain_db,
            "max_consec_silence_s": final_diag["max_consec_silence_s"],
            "max_silence_sec": final_diag["max_silence_sec"],
            "silence_ratio": final_diag["silence_ratio"],
            "rms_db": final_diag["rms_db"],
            "peak": final_diag["peak"],
            "attempts": history,
        }


def main():
    parser = argparse.ArgumentParser(description="GPT-SoVITS v4 LoRA + v5 Vocoder Japanese TTS")
    parser.add_argument("--gsv-root", default="./GPT-SoVITS", help="Path to GPT-SoVITS repository root")
    parser.add_argument("--gpt-weights", required=True, help="Fine-tuned GPT checkpoint (.ckpt)")
    parser.add_argument("--v4-base", required=True, help="Official v4 base SoVITS checkpoint (s2Gv4.pth)")
    parser.add_argument("--v4-lora", required=True, help="Fine-tuned v4 LoRA checkpoint (.pth)")
    parser.add_argument("--v5-vocoder", default=None, help="Optional v5 vocoder.pth for runtime swap")
    parser.add_argument("--ref-wav", required=True, help="Reference audio WAV path")
    parser.add_argument("--prompt-text", required=True, help="Transcript of reference audio")
    parser.add_argument("--text", required=True, help="Target text to synthesize")
    parser.add_argument("--text-lang", default="ja")
    parser.add_argument("--prompt-lang", default="ja")
    parser.add_argument("--out", required=True, help="Output WAV path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-peak-limiter", action="store_true")
    args = parser.parse_args()

    engine = V4LoRAV5VocoderTTS(
        gsv_root=args.gsv_root,
        gpt_weights_path=args.gpt_weights,
        v4_base_path=args.v4_base,
        v4_lora_path=args.v4_lora,
        v5_vocoder_path=args.v5_vocoder,
    )
    res = engine.synthesize(
        text=args.text,
        ref_wav=args.ref_wav,
        prompt_text=args.prompt_text,
        out_path=args.out,
        text_lang=args.text_lang,
        prompt_lang=args.prompt_lang,
        seed=args.seed,
        peak_limiter=not args.no_peak_limiter,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
