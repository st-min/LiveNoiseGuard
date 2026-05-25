#!/usr/bin/env python3
"""
Sample-based structurePersistence tuning aid.

This script mirrors the plugin's explainable feature/recommendation logic closely
enough for calibration, without pretending to be a bit-exact JUCE runtime model.
It is intended for comparing real/sanity WAV samples before choosing C++ threshold
changes.

Known approximations vs. the plugin runtime
--------------------------------------------
1. Non-overlapping frames: Python processes frames with hop == FFT size.  The
   plugin uses a smaller block-size hop (typically 128–512 samples), so the
   plugin's EMA state advances more frames per second of audio.  Statistical
   distributions (mean, p90) should be directionally correct for calibration,
   but exact per-frame trajectories will differ.

2. HF sub-band flatness not computed: `hfMidFlatness` and `hfAirFlatness` (used
   by HissSafe policy in the plugin) are not reproduced here because they are not
   inputs to structurePersistence or the mode recommender.

3. `flatnessDelta` not computed: sFlatnessDelta is an output feature in the
   plugin but is not used in structurePersistence or mode recommendation, so it
   is omitted here without affecting calibration accuracy.

4. Feature inputs to _recommend() are the smoothed EMA states (`s_hum`,
   `s_hiss`, etc.), which correctly mirror the smoothed FeatureState fields
   (`f.humRatio`, `f.hissLevel`, etc.) that ModeRecommender.update() uses in
   the plugin.  The evidence formulas, smoothstep thresholds, resonance/
   transient dampings, and confidence formula all match the C++ exactly.
"""

from __future__ import annotations

import argparse
import csv
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


REFERENCE_HINTS = ("reference", "original", "orig", "input", "clean", "dry", "ref")
KNOWN_MODES = ("bypass", "peg", "humsafe", "hisssafe", "tailsafe", "balanced")


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def ema(prev: float, value: float, alpha: float) -> float:
    return prev + alpha * (value - prev)


def safe_div(a: float, b: float) -> float:
    return a / (b + 1.0e-12)


def load_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        width = fh.getsampwidth()
        sr = fh.getframerate()
        frames = fh.readframes(fh.getnframes())

    if width == 1:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed | ~0xFFFFFF, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {width}: {path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    return sr, data.astype(np.float32)


def hz_to_bin(hz: float, bin_hz: float, nyq: int) -> int:
    return min(nyq - 1, max(0, int(round(hz / max(bin_hz, 1.0e-9)))))


def band_power(mag: np.ndarray, lo: int, hi: int) -> float:
    hi = min(len(mag), max(lo + 1, hi))
    band = mag[lo:hi]
    return float(np.mean(band * band)) if band.size else 0.0


def spectral_crest(mag: np.ndarray, lo: int, hi: int) -> float:
    hi = min(len(mag), max(lo + 1, hi))
    band = mag[lo:hi]
    if band.size == 0:
        return 1.0
    rms = math.sqrt(float(np.mean(band * band)) + 1.0e-20)
    peak = float(np.max(np.abs(band)))
    return max(1.0, peak / max(rms, 1.0e-12))


def zcr_norm(frame: np.ndarray) -> float:
    if frame.size < 2:
        return 0.0
    signs = np.signbit(frame)
    raw = float(np.count_nonzero(signs[1:] != signs[:-1])) / float(frame.size - 1)
    return min(1.0, max(0.0, raw / 0.5))


@dataclass
class FrameFeature:
    hum: float
    hiss: float
    transient: float
    tail_ratio: float
    resonance: float
    flatness: float
    zcr: float
    decay: float
    tail_score: float
    structure: float
    recommended: str
    confidence: float


class FeatureModel:
    def __init__(self, sr: int, fft_size: int) -> None:
        self.sr = float(sr)
        self.fft_size = fft_size
        self.nyq = fft_size // 2
        bin_hz = self.sr / fft_size

        self.hum_lo = hz_to_bin(50.0, bin_hz, self.nyq)
        self.hum_hi = hz_to_bin(200.0, bin_hz, self.nyq)
        self.hum_ref_lo = hz_to_bin(30.0, bin_hz, self.nyq)
        self.hum_ref_hi = hz_to_bin(1200.0, bin_hz, self.nyq)
        self.hiss_lo = hz_to_bin(6000.0, bin_hz, self.nyq)
        self.hiss_mid_lo = hz_to_bin(500.0, bin_hz, self.nyq)
        self.hiss_mid_hi = hz_to_bin(4000.0, bin_hz, self.nyq)
        self.res_lo = hz_to_bin(200.0, bin_hz, self.nyq)
        self.res_hi = hz_to_bin(4000.0, bin_hz, self.nyq)
        self.wide_lo = hz_to_bin(80.0, bin_hz, self.nyq)
        self.wide_hi = self.nyq

        fps = self.sr / fft_size
        self.alpha_fast = 1.0 - math.exp(-1.0 / (fps * 0.25))
        self.alpha_medium = 1.0 - math.exp(-1.0 / (fps * 0.50))
        self.alpha_slow = 1.0 - math.exp(-1.0 / (fps * 1.00))
        self.alpha_very_slow = 1.0 - math.exp(-1.0 / (fps * 1.50))
        self.alpha_evidence = 1.0 - math.exp(-1.0 / (fps * 1.5))
        self.peak_decay = math.exp(-1.0 / (fps * 3.0))

        self.s_hum = 0.0
        self.s_hiss = 0.0
        self.s_transient = 0.0
        self.s_tail_ratio = 0.0
        self.s_res = 0.0
        self.s_flat_fast = 0.5
        self.s_flat = 0.5
        self.s_zcr = 0.0
        log_silence = math.log(1.0e-12)
        self.s_log_fast = log_silence
        self.s_log_slow = log_silence
        self.s_decay = 0.0
        self.s_tail_score = 0.0
        self.s_structure = 0.0
        self.prev_wide = 0.0
        self.peak_energy = 1.0e-10
        self.flux_history = [0.0] * 32
        self.flux_head = 0
        self.flux_filled = 0
        self.e_hum = 0.0
        self.e_hiss = 0.0
        self.e_tail = 0.0
        self.e_bal = 0.25

    def update(self, frame: np.ndarray) -> FrameFeature:
        window = np.hanning(self.fft_size).astype(np.float32)
        mag = np.abs(np.fft.rfft(frame * window))[: self.nyq].astype(np.float32)
        mag /= float(self.fft_size)

        hum_energy = band_power(mag, self.hum_lo, self.hum_hi)
        ref_energy = band_power(mag, self.hum_ref_lo, self.hum_ref_hi)
        raw_hum = safe_div(hum_energy, ref_energy)

        hiss_energy = band_power(mag, self.hiss_lo, len(mag))
        mid_energy = band_power(mag, self.hiss_mid_lo, self.hiss_mid_hi)
        hiss_flat = 1.0 / spectral_crest(mag, self.hiss_lo, len(mag))
        raw_hiss = safe_div(hiss_energy, mid_energy) * hiss_flat

        wide_energy = band_power(mag, self.wide_lo, self.wide_hi)
        rel_flux = max(0.0, safe_div(wide_energy - self.prev_wide, self.prev_wide)) if self.prev_wide > 1.0e-10 else 0.0
        self.prev_wide = wide_energy
        self.flux_history[self.flux_head] = 1.0 if rel_flux > 0.40 else 0.0
        self.flux_head = (self.flux_head + 1) % len(self.flux_history)
        self.flux_filled = min(self.flux_filled + 1, len(self.flux_history))
        raw_transient = sum(self.flux_history[: self.flux_filled]) / max(1, self.flux_filled)

        self.peak_energy = max(wide_energy, self.peak_energy * self.peak_decay)
        raw_tail_ratio = safe_div(wide_energy, self.peak_energy)
        raw_res = safe_div(band_power(mag, self.res_lo, self.res_hi), wide_energy)

        wide = mag[self.wide_lo : self.wide_hi]
        p = np.maximum(wide * wide, 1.0e-20)
        raw_flat = float(np.exp(np.mean(np.log(p))) / (np.mean(p) + 1.0e-20)) if p.size else 0.5
        self.s_flat_fast = ema(self.s_flat_fast, raw_flat, self.alpha_fast)
        self.s_flat = ema(self.s_flat, raw_flat, self.alpha_very_slow)
        self.s_zcr = ema(self.s_zcr, zcr_norm(frame), self.alpha_medium)

        log_e = math.log(wide_energy + 1.0e-12)
        self.s_log_fast = ema(self.s_log_fast, log_e, self.alpha_fast)
        self.s_log_slow = ema(self.s_log_slow, log_e, self.alpha_very_slow)
        self.s_decay = ema(self.s_decay, max(-1.0, min(1.0, (self.s_log_fast - self.s_log_slow) / 2.0)), self.alpha_medium)

        e_gate = smoothstep(0.02, 0.08, self.s_tail_ratio) * (1.0 - smoothstep(0.40, 0.55, self.s_tail_ratio))
        structural = (1.0 - min(1.0, max(0.0, self.s_flat))) * (1.0 - min(1.0, max(0.0, self.s_zcr)))
        decay_conf = 0.5 + 0.5 * min(1.0, max(0.0, -self.s_decay))
        self.s_tail_score = ema(self.s_tail_score, e_gate * structural * decay_conf, self.alpha_medium)

        stable = 1.0 - smoothstep(0.04, 0.22, self.s_decay)
        res_support = 0.35 + 0.65 * min(1.0, max(0.0, raw_res))
        transient_guard = 1.0 - 0.55 * min(1.0, max(0.0, raw_transient))
        hum_guard = 1.0 - 0.75 * smoothstep(0.10, 0.25, raw_hum)
        raw_structure = structural * stable * res_support * transient_guard * hum_guard
        self.s_structure = ema(self.s_structure, raw_structure, self.alpha_medium)

        self.s_hum = ema(self.s_hum, raw_hum, self.alpha_fast)
        self.s_hiss = ema(self.s_hiss, raw_hiss, self.alpha_fast)
        self.s_transient = ema(self.s_transient, raw_transient, self.alpha_slow)
        self.s_tail_ratio = ema(self.s_tail_ratio, raw_tail_ratio, self.alpha_slow)
        self.s_res = ema(self.s_res, raw_res, self.alpha_medium)

        recommended, confidence = self._recommend()
        return FrameFeature(
            hum=min(1.0, max(0.0, self.s_hum)),
            hiss=min(1.0, max(0.0, self.s_hiss)),
            transient=min(1.0, max(0.0, self.s_transient)),
            tail_ratio=min(1.0, max(0.0, self.s_tail_ratio)),
            resonance=min(1.0, max(0.0, self.s_res)),
            flatness=min(1.0, max(0.0, self.s_flat)),
            zcr=min(1.0, max(0.0, self.s_zcr)),
            decay=max(-1.0, min(1.0, self.s_decay)),
            tail_score=min(1.0, max(0.0, self.s_tail_score)),
            structure=min(1.0, max(0.0, self.s_structure)),
            recommended=recommended,
            confidence=confidence,
        )

    def _recommend(self) -> tuple[str, float]:
        flat_factor = 0.3 + 0.7 * self.s_flat
        preserve = max(self.s_tail_score, self.s_structure)
        raw_hum = smoothstep(0.08, 0.22, self.s_hum) * (1.0 - 0.65 * min(1.0, max(0.0, preserve)))
        raw_hiss = smoothstep(0.10, 0.30, self.s_hiss) * flat_factor * (1.0 - 0.5 * preserve)
        res_support = 0.6 + 0.4 * self.s_res
        trans_damping = 1.0 - 0.45 * self.s_transient
        raw_tail = max(
            smoothstep(0.15, 0.60, self.s_tail_score),
            0.70 * smoothstep(0.06, 0.16, self.s_structure),
        ) * res_support * trans_damping
        raw_bal = min(1.0, max(0.0, 0.25
            + 0.5 * max(0.0, smoothstep(0.05, 0.18, self.s_hum) * smoothstep(0.05, 0.15, self.s_hiss))
            + 0.4 * smoothstep(0.10, 0.25, self.s_transient)))

        self.e_hum = ema(self.e_hum, raw_hum, self.alpha_evidence)
        self.e_hiss = ema(self.e_hiss, raw_hiss, self.alpha_evidence)
        self.e_tail = ema(self.e_tail, raw_tail, self.alpha_evidence)
        self.e_bal = ema(self.e_bal, raw_bal, self.alpha_evidence)
        scores = {"humsafe": self.e_hum, "hisssafe": self.e_hiss, "tailsafe": self.e_tail, "balanced": self.e_bal}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        gap = ranked[0][1] - ranked[1][1]
        confidence = min(1.0, max(0.0, gap / (ranked[0][1] + 0.05)))
        return ranked[0][0], confidence


def detect_mode(name: str) -> str:
    stem = Path(name).stem.lower()
    for mode in KNOWN_MODES:
        if mode in stem:
            return mode
    return "unknown"


def choose_reference(wavs: Iterable[Path]) -> Optional[Path]:
    paths = list(wavs)
    for path in paths:
        if any(h in path.stem.lower() for h in REFERENCE_HINTS):
            return path
    return paths[0] if paths else None


def discover_wavs(root: Path, recursive: bool) -> List[Path]:
    if root.is_file():
        return [root]
    if recursive:
        return sorted(root.rglob("*.wav"))
    return sorted(root.glob("*.wav"))


def analyze_wav(path: Path, fft_size: int) -> Dict[str, object]:
    sr, signal = load_wav_mono(path)
    if signal.size < fft_size:
        raise ValueError(f"Too short for analysis: {path}")
    model = FeatureModel(sr, fft_size)
    rows: List[FrameFeature] = []
    for start in range(0, signal.size - fft_size + 1, fft_size):
        rows.append(model.update(signal[start : start + fft_size]))
    if not rows:
        raise ValueError(f"No frames analysed: {path}")

    structures = np.array([r.structure for r in rows], dtype=np.float32)
    tail_scores = np.array([r.tail_score for r in rows], dtype=np.float32)
    tailsafe_share = sum(1 for r in rows if r.recommended == "tailsafe") / len(rows)
    hisssafe_share = sum(1 for r in rows if r.recommended == "hisssafe") / len(rows)
    balanced_share = sum(1 for r in rows if r.recommended == "balanced") / len(rows)
    humsafe_share = sum(1 for r in rows if r.recommended == "humsafe") / len(rows)
    final = rows[-1]

    return {
        "path": str(path),
        "case": path.parent.name,
        "file": path.name,
        "mode_from_name": detect_mode(path.name),
        "duration_sec": round(signal.size / sr, 3),
        "frames": len(rows),
        "structure_mean": round(float(np.mean(structures)), 4),
        "structure_p50": round(float(np.quantile(structures, 0.50)), 4),
        "structure_p75": round(float(np.quantile(structures, 0.75)), 4),
        "structure_p90": round(float(np.quantile(structures, 0.90)), 4),
        "structure_p95": round(float(np.quantile(structures, 0.95)), 4),
        "structure_max": round(float(np.max(structures)), 4),
        "tail_score_p90": round(float(np.quantile(tail_scores, 0.90)), 4),
        "tail_score_max": round(float(np.max(tail_scores)), 4),
        "tail_risk_share_030": round(float(np.mean((tail_scores > 0.25) | (structures > 0.30))), 4),
        "tail_risk_share_035": round(float(np.mean((tail_scores > 0.25) | (structures > 0.35))), 4),
        "tail_risk_share_045": round(float(np.mean((tail_scores > 0.25) | (structures > 0.45))), 4),
        "recommended_final": final.recommended,
        "confidence_final": round(final.confidence, 4),
        "humsafe_share": round(humsafe_share, 4),
        "hisssafe_share": round(hisssafe_share, 4),
        "tailsafe_share": round(tailsafe_share, 4),
        "balanced_share": round(balanced_share, 4),
        "final_hum": round(final.hum, 4),
        "final_hiss": round(final.hiss, 4),
        "final_transient": round(final.transient, 4),
        "final_tail_ratio": round(final.tail_ratio, 4),
        "final_resonance": round(final.resonance, 4),
        "final_flatness": round(final.flatness, 4),
        "final_zcr": round(final.zcr, 4),
        "final_decay": round(final.decay, 4),
        "final_tail_score": round(final.tail_score, 4),
        "final_structure": round(final.structure, 4),
    }


def load_eval_summary(path: Optional[Path]) -> Dict[tuple[str, str], Dict[str, str]]:
    if path is None or not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(r["group_name"], r["processed_file"]): r for r in csv.DictReader(fh)}


def add_objective_listening_flags(row: Dict[str, object], eval_rows: Dict[tuple[str, str], Dict[str, str]]) -> None:
    src = eval_rows.get((str(row["case"]), str(row["file"])))
    if not src:
        row["objective_listening_flags"] = ""
        return

    def f(name: str) -> float:
        try:
            return float(src.get(name, "nan"))
        except ValueError:
            return float("nan")

    flags: List[str] = []
    if f("tail_energy_retention_score") < 90.0 or f("tail_continuity_score") < 95.0:
        flags.append("tail_loss")
    if f("resonance_band_preservation_score") < 80.0:
        flags.append("resonance_loss")
    if f("dulling_protection_score") < 70.0:
        flags.append("dulling")
    if f("transient_retention_score") < 85.0:
        flags.append("transient_softening")
    if f("noise_reduction_db") < 1.0 and str(row["mode_from_name"]) != "bypass":
        flags.append("low_noise_reduction")
    row["objective_listening_flags"] = "|".join(flags)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--eval-summary", type=Path, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--fft-size", type=int, default=1024)
    args = parser.parse_args()

    wavs = discover_wavs(args.input_root, args.recursive)
    if not wavs:
        raise RuntimeError(f"No WAV files found under {args.input_root}")

    eval_rows = load_eval_summary(args.eval_summary)
    rows: List[Dict[str, object]] = []
    for wav in wavs:
        row = analyze_wav(wav, args.fft_size)
        add_objective_listening_flags(row, eval_rows)
        rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output_csv}")
    print("Top structure_p90 samples:")
    for row in sorted(rows, key=lambda r: float(r["structure_p90"]), reverse=True)[:8]:
        print(
            f"- {row['case']}/{row['file']}: structure_p90={row['structure_p90']} "
            f"final={row['recommended_final']} flags={row['objective_listening_flags']}"
        )


if __name__ == "__main__":
    main()
