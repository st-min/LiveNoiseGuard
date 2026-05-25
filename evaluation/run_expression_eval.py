#!/usr/bin/env python3
"""
Expression-preserving evaluation pipeline for paired reference/processed audio files.

Designed for live noise-control systems where attack, sustain, resonance, and
spatial tails matter more than maximum denoising.

v2: alignment reports, Sonic Visualiser SVL annotation import, EDC tail analysis,
HPSS harmonic continuity, dulling index, scorecard, report generation, NPZ output.
v3: JUCE telemetry CSV integration — auto-match per mode, time alignment, overlay plot,
    telemetry-derived correlation metrics, telemetry section in report.md.
"""

from __future__ import annotations

import argparse
import datetime
import math
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import librosa
from scipy.signal import correlate, find_peaks


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFERENCE_HINTS = ("reference", "original", "orig", "input", "clean", "dry", "ref")
PROCESSED_HINTS = ("hum", "hiss", "tail", "balanced", "peg", "processed", "mode", "wet", "out")
SUPPORTED_AUDIO_EXTENSIONS = frozenset({
    ".wav", ".wave",
    ".aif", ".aiff",
    ".flac",
    ".m4a", ".mp4", ".aac",
})

SVL_LABELS = frozenset({
    "tail_intended", "attack", "sustain",
    "hiss_only", "hum_only", "noise_only",
    "musical_noise_artifact", "dulling", "pumping", "bad_cutoff",
})

NOISE_LABELS = frozenset({"hiss_only", "hum_only", "noise_only"})
TAIL_LABELS = frozenset({"tail_intended"})
ATTACK_LABELS = frozenset({"attack"})

KNOWN_MODES = ("bypass", "peg", "humsafe", "hisssafe", "tailsafe", "balanced")
EXPR_SCORE_KEY = "overall_expression_score"

SYNC_MAD_K: float = 2.5
SYNC_DRIFT_THRESHOLD: int = 5
NPZ_MAX_FRAMES_DEFAULT: int = 20_000
_DULLING_INDEX_WORST_CASE: float = 1500.0


# ---------------------------------------------------------------------------
# Warning system
# ---------------------------------------------------------------------------

@dataclass
class EvalWarning:
    code: str
    message: str
    severity: str = "warn"  # "info" | "warn" | "severe"


class WarningCollector:
    def __init__(self) -> None:
        self._warnings: List[EvalWarning] = []

    def add(self, code: str, message: str, severity: str = "warn") -> None:
        self._warnings.append(EvalWarning(code=code, message=message, severity=severity))

    def codes(self) -> str:
        return "|".join(w.code for w in self._warnings) if self._warnings else ""

    def texts(self) -> str:
        return " | ".join(w.message for w in self._warnings) if self._warnings else ""

    def count(self) -> int:
        return len(self._warnings)

    def severe_count(self) -> int:
        return sum(1 for w in self._warnings if w.severity == "severe")

    def has(self, code: str) -> bool:
        return any(w.code == code for w in self._warnings)

    def print_severe(self, prefix: str = "") -> None:
        for w in self._warnings:
            if w.severity == "severe":
                print(f"{prefix}[SEVERE:{w.code}] {w.message}")

    def to_row_fields(self) -> Dict[str, object]:
        return {
            "warning_count": self.count(),
            "warning_codes": self.codes(),
            "warning_text": self.texts(),
            "severe_warning_count": self.severe_count(),
        }


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    sample_rate: int = 32000
    n_fft: int = 2048
    hop_length: int = 256
    win_length: int = 2048
    min_duration_sec: float = 1.0
    max_alignment_sec: float = 0.150
    tail_window_sec: float = 1.50
    transient_guard_sec: float = 0.060
    transient_eval_sec: float = 0.080
    resonance_min_hz: float = 120.0
    resonance_max_hz: float = 6000.0
    resonance_max_bands: int = 6
    output_dpi: int = 150
    pulse_search_sec: float = 1.0


# ---------------------------------------------------------------------------
# Score profiles
# ---------------------------------------------------------------------------

SCORE_PROFILES: Dict[str, Dict[str, float]] = {
    "default": {
        "harmonic_energy_retention_score":   0.20,
        "transient_retention_score":         0.20,
        "tail_energy_retention_score":       0.20,
        "tail_continuity_score":             0.20,
        "resonance_band_preservation_score": 0.20,
    },
    "tail": {
        "edc_tail_score":                    0.30,
        "tail_continuity_score":             0.28,
        "tail_energy_retention_score":       0.22,
        "resonance_band_preservation_score": 0.20,
    },
    "hiss": {
        "noise_reduction_score":             0.30,
        "harmonic_energy_retention_score":   0.30,
        "dulling_protection_score":          0.25,
        "transient_retention_score":         0.15,
    },
    "hum": {
        "noise_reduction_score":             0.25,
        "resonance_band_preservation_score": 0.35,
        "harmonic_energy_retention_score":   0.30,
        "tail_energy_retention_score":       0.10,
    },
    "transient": {
        "transient_retention_score":         0.55,
        "harmonic_energy_retention_score":   0.25,
        "tail_energy_retention_score":       0.10,
        "noise_reduction_score":             0.10,
    },
    "shoegaze": {
        "edc_tail_score":                    0.20,
        "tail_continuity_score":             0.20,
        "harmonic_continuity_score":         0.15,
        "dulling_protection_score":          0.15,
        "resonance_band_preservation_score": 0.15,
        "harmonic_energy_retention_score":   0.10,
        "tail_energy_retention_score":       0.05,
    },
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate expression preservation for paired reference/processed audio files."
    )
    parser.add_argument(
        "--input-root", type=Path, required=True,
        help="Root folder containing one or more group folders with paired audio files.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("evaluation/output"),
        help="Destination for summary CSVs, per-file metrics, plots, and group summaries.",
    )
    parser.add_argument(
        "--reference-name", type=str, default=None,
        help="Optional exact filename to treat as the reference within each group.",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=32000,
        help="Analysis sample rate used for resampling.",
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="Walk subdirectories recursively and treat each directory containing WAVs as a group.",
    )
    parser.add_argument(
        "--annotation-root", type=Path, default=None,
        help=(
            "Folder containing Sonic Visualiser .svl annotation files. "
            "If provided, annotation-derived masks override automatic masks where labels are present."
        ),
    )
    parser.add_argument(
        "--telemetry-csv", type=Path, default=None,
        help=(
            "Single plugin telemetry CSV (legacy). "
            "Reads plugin_reported_latency_samples from the header for alignment."
        ),
    )
    parser.add_argument(
        "--telemetry-root", type=Path, default=None,
        help=(
            "Root folder for per-mode telemetry CSVs. "
            "Expected layout: <telemetry-root>/<case>/<mode>.csv  "
            "matching renders/<case>/<mode>.<audio-extension>. "
            "Matched files are loaded automatically; missing files are skipped silently."
        ),
    )
    parser.add_argument(
        "--pulse-threshold", type=float, default=None,
        help="Manual sync pulse prominence threshold (default: adaptive median + K×MAD).",
    )
    parser.add_argument(
        "--disable-pulse-detection", action="store_true",
        help="Skip sync pulse detection; use onset-envelope cross-correlation only.",
    )
    parser.add_argument(
        "--annotation-sample-rate", type=int, default=None,
        help="Fallback sample rate for SVL annotation files when the model SR field is missing.",
    )
    parser.add_argument(
        "--npz-mode", choices=["none", "light", "full"], default="light",
        help="NPZ output mode: none=skip, light=masks+RMS only, full=full spectrograms (default: light).",
    )
    parser.add_argument(
        "--npz-dtype", choices=["float32", "float16"], default="float32",
        help="Float dtype for spectrogram arrays in NPZ output (default: float32).",
    )
    parser.add_argument(
        "--max-npz-frames", type=int, default=NPZ_MAX_FRAMES_DEFAULT,
        help=f"Maximum spectrogram frames in NPZ; excess is decimated (default: {NPZ_MAX_FRAMES_DEFAULT}).",
    )
    parser.add_argument(
        "--score-profile", choices=list(SCORE_PROFILES.keys()), default="default",
        help="Weighted score profile for overall_expression_score (default: default).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def db_floor(x, floor_db: float = -120.0):
    floor_amp = 10.0 ** (floor_db / 20.0)
    return 20.0 * np.log10(np.maximum(np.asarray(x), floor_amp))


def power_db(x, floor_db: float = -120.0):
    floor_pow = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(np.asarray(x), floor_pow))


def fit_frame_vector(values: np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(values)
    if values.size == size:
        return values
    if values.size > size:
        return values[:size]
    if values.size == 0:
        return np.zeros(size, dtype=np.float32)
    return np.pad(values, (0, size - values.size), constant_values=values[-1])


def symmetric_ratio_score(ratio: float) -> float:
    ratio = float(max(ratio, 1e-6))
    return max(0.0, 100.0 * math.exp(-abs(math.log(ratio)) / math.log(2.0)))


def detect_mode_from_filename(filename: str) -> str:
    stem = Path(filename).stem.lower()
    for mode in KNOWN_MODES:
        if mode in stem:
            return mode
    return "unknown"


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------

def load_audio(path: Path, sr: int) -> np.ndarray:
    signal, _ = librosa.load(path.as_posix(), sr=sr, mono=True)
    if signal.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    peak = np.max(np.abs(signal))
    if peak > 1.0:
        signal = signal / peak
    return signal.astype(np.float32)


def read_original_sr(path: Path) -> Optional[int]:
    """Read native sample rate from an audio file without resampling."""
    try:
        import soundfile as sf
        return int(sf.info(str(path)).samplerate)
    except Exception:
        pass
    try:
        return int(librosa.get_samplerate(str(path)))
    except Exception:
        return None


def read_telemetry_metadata(path: Path, sr: int) -> Dict[str, object]:
    """Read # key: value header lines from a telemetry CSV.

    Returns a dict with all parsed fields; all keys are always present (with
    sensible defaults) so callers can use .get() without existence checks.
    """
    meta: Dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("#"):
                    break
                key, _, value = line[1:].partition(":")
                meta[key.strip()] = value.strip()
    except OSError:
        pass

    lat_ms = float(meta.get("est_latency_ms", 0.0))
    reported_lat = int(meta.get("plugin_reported_latency_samples", 0) or 0)
    plugin_latency_samples: Optional[int] = (
        reported_lat if reported_lat > 0
        else (int(lat_ms * sr / 1000.0) if lat_ms > 0 else None)
    )
    try:
        meta_sr = float(meta.get("sample_rate", sr))
    except (ValueError, TypeError):
        meta_sr = float(sr)

    return {
        "raw": meta,
        "plugin_latency_samples": plugin_latency_samples,
        "sample_rate": meta_sr,
        "block_size": int(meta.get("block_size", 0) or 0),
        "mode_at_start": meta.get("mode_at_start", ""),
        "case_id": meta.get("case_id", ""),
        "sync_pulse_expected": meta.get("sync_pulse_expected", "0") == "1",
    }


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def _detect_sync_pulse(
    signal: np.ndarray,
    sr: int,
    search_sec: float,
    manual_threshold: Optional[float] = None,
) -> Dict:
    """Return pulse detection metadata dict.

    Keys:
      sample           – sample index (int) or None if not found
      threshold_used   – prominence threshold applied (float)
      confidence       – "high" | "low" | "none"
      peak_prominence  – prominence of best peak (float) or None
      warning          – "" | "no_peaks" | "signal_too_short"
    """
    result: Dict = {
        "sample": None,
        "threshold_used": 0.0,
        "confidence": "none",
        "peak_prominence": None,
        "warning": "",
    }
    search_samples = min(signal.size, int(search_sec * sr))
    window = signal[:search_samples]
    rms_env = librosa.feature.rms(y=window, frame_length=256, hop_length=64)[0]
    if rms_env.size < 4:
        result["warning"] = "signal_too_short"
        return result
    if manual_threshold is not None:
        threshold = float(manual_threshold)
    else:
        median = float(np.median(rms_env))
        mad = float(np.median(np.abs(rms_env - median)))
        threshold = median + SYNC_MAD_K * mad
    result["threshold_used"] = threshold
    peaks, props = find_peaks(rms_env, prominence=threshold, distance=4)
    if peaks.size == 0:
        result["warning"] = "no_peaks"
        return result
    best_idx = int(np.argmax(props["prominences"]))
    best = peaks[best_idx]
    prominence = float(props["prominences"][best_idx])
    result["sample"] = int(best * 64)
    result["peak_prominence"] = prominence
    # High confidence: prominence ≥ 3× threshold
    result["confidence"] = "high" if prominence >= 3.0 * max(threshold, 1e-9) else "low"
    return result


def align_and_report(
    reference: np.ndarray,
    processed: np.ndarray,
    sr: int,
    max_shift_sec: float,
    plugin_latency_samples: Optional[int] = None,
    case_id: str = "",
    mode: str = "",
    warnings: Optional[WarningCollector] = None,
    disable_pulse: bool = False,
    manual_pulse_threshold: Optional[float] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Align processed to reference via pulse detection + onset-envelope cross-correlation.

    Decision tree:
      pulse disabled            → use corr; warn PULSE_DISABLED
      pulse + corr, drift < 5  → use pulse; confidence=High
      pulse + corr, drift ≥ 5  → use corr; warn SYNC_DRIFT_HIGH; confidence=Ambiguous; red_flag
      pulse only               → use pulse; warn CORR_UNAVAILABLE; confidence=Medium
      corr only                → use corr; warn PULSE_UNAVAILABLE; confidence=Medium
      neither                  → offset=0; warn ALIGNMENT_UNAVAILABLE; confidence=Low; red_flag

    Returns (aligned_signal, alignment_metadata_dict) with canonical field names.
    """
    if warnings is None:
        warnings = WarningCollector()

    max_shift = int(sr * max_shift_sec)
    # Canonical alignment schema
    meta: Dict = {
        "case_id":                  case_id,
        "mode":                     mode,
        "pulse_threshold_used":     None,
        "pulse_confidence":         "none",
        "pulse_warning":            "",
        "pulse_offset_samples":     None,   # canonical
        "corr_offset_samples":      None,
        "final_offset_samples":     0,
        "plugin_latency_samples":   plugin_latency_samples,
        "alignment_method":         "none",
        "alignment_confidence":     "Low",
        "sync_drift_index_samples": None,   # canonical
        "sync_red_flag":            False,
        # backward-compat aliases
        "detected_pulse_offset_samples": None,
        "sync_drift_samples":            None,
    }

    if max_shift <= 0:
        return processed, meta

    # Pulse detection
    pulse_offset: Optional[int] = None
    if not disable_pulse:
        ref_result = _detect_sync_pulse(reference, sr, 1.0, manual_pulse_threshold)
        proc_result = _detect_sync_pulse(processed, sr, 1.0, manual_pulse_threshold)
        meta["pulse_threshold_used"] = ref_result.get("threshold_used")
        # Combine confidence: both must succeed
        ref_conf = ref_result.get("confidence", "none")
        proc_conf = proc_result.get("confidence", "none")
        meta["pulse_confidence"] = (
            "high" if ref_conf == "high" and proc_conf == "high"
            else ("low" if ref_result["sample"] is not None and proc_result["sample"] is not None
                  else "none")
        )
        ref_warn = ref_result.get("warning", "")
        proc_warn = proc_result.get("warning", "")
        meta["pulse_warning"] = "|".join(w for w in [ref_warn, proc_warn] if w)
        if ref_result["sample"] is not None and proc_result["sample"] is not None:
            pulse_offset = proc_result["sample"] - ref_result["sample"]
            meta["pulse_offset_samples"] = int(pulse_offset)
            meta["detected_pulse_offset_samples"] = int(pulse_offset)   # compat
    else:
        warnings.add("PULSE_DISABLED", "Sync pulse detection disabled.", "info")
        meta["pulse_warning"] = "disabled"

    # Onset-envelope cross-correlation
    hop = 256
    ref_env = librosa.onset.onset_strength(y=reference, sr=sr, hop_length=hop)
    proc_env = librosa.onset.onset_strength(y=processed, sr=sr, hop_length=hop)
    corr_offset: Optional[int] = None
    if ref_env.size >= 8 and proc_env.size >= 8:
        corr = correlate(proc_env - np.mean(proc_env), ref_env - np.mean(ref_env), mode="full")
        lags = np.arange(-len(ref_env) + 1, len(proc_env))
        lag_samples = int(lags[np.argmax(corr)] * hop)
        corr_offset = int(np.clip(lag_samples, -max_shift, max_shift))
        meta["corr_offset_samples"] = corr_offset

    # Decision tree
    if disable_pulse:
        final_offset = corr_offset if corr_offset is not None else 0
        meta["alignment_method"] = "corr" if corr_offset is not None else "none"
        meta["alignment_confidence"] = "Medium" if corr_offset is not None else "Low"
    elif pulse_offset is not None and corr_offset is not None:
        drift = abs(pulse_offset - corr_offset)
        meta["sync_drift_index_samples"] = drift
        meta["sync_drift_samples"] = drift   # compat
        if drift < SYNC_DRIFT_THRESHOLD:
            final_offset = pulse_offset
            meta["alignment_method"] = "pulse+corr"
            meta["alignment_confidence"] = "High"
        else:
            final_offset = corr_offset
            meta["alignment_method"] = "corr"
            meta["alignment_confidence"] = "Ambiguous"
            meta["sync_red_flag"] = True
            warnings.add(
                "SYNC_DRIFT_HIGH",
                f"Pulse/corr offset mismatch: {drift} samples (≥{SYNC_DRIFT_THRESHOLD}). Using corr.",
                "warn",
            )
    elif pulse_offset is not None:
        final_offset = pulse_offset
        meta["alignment_method"] = "pulse"
        meta["alignment_confidence"] = "Medium"
        warnings.add("CORR_UNAVAILABLE", "Cross-correlation unavailable; using pulse only.", "info")
    elif corr_offset is not None:
        final_offset = corr_offset
        meta["alignment_method"] = "corr"
        meta["alignment_confidence"] = "Medium"
        warnings.add("PULSE_UNAVAILABLE", "No sync pulse detected; using cross-correlation only.", "info")
    else:
        final_offset = 0
        meta["alignment_method"] = "none"
        meta["alignment_confidence"] = "Low"
        meta["sync_red_flag"] = True
        warnings.add("ALIGNMENT_UNAVAILABLE", "Neither pulse nor corr succeeded; offset forced to 0.", "severe")

    meta["final_offset_samples"] = int(final_offset)

    if final_offset > 0:
        aligned = processed[final_offset:]
    elif final_offset < 0:
        aligned = np.pad(processed, (abs(final_offset), 0))[: processed.size]
    else:
        aligned = processed

    return aligned, meta


def trim_to_common_length(
    reference: np.ndarray, processed: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    length = min(reference.size, processed.size)
    return reference[:length], processed[:length]


# ---------------------------------------------------------------------------
# SVL annotation parser
# ---------------------------------------------------------------------------

def parse_svl(
    path: Path,
    source_wav_sr: Optional[int] = None,
    annotation_sr_fallback: Optional[int] = None,
    analysis_sr: Optional[int] = None,
    warnings: Optional[WarningCollector] = None,
) -> pd.DataFrame:
    """
    Parse a Sonic Visualiser .svl XML file.
    Returns a DataFrame with columns: label, start_sec, end_sec, comment.
    Only rows whose label appears in SVL_LABELS are kept.

    SR fallback chain (first valid wins):
      1. SVL model sampleRate attribute
      2. source_wav_sr  (native SR of the reference audio file)
      3. annotation_sr_fallback  (--annotation-sample-rate CLI arg)
      4. analysis_sr  (pipeline analysis sample rate) with ANNOTATION_SR_FALLBACK warning
    Never silently falls back to 44100 if any chain member is valid.
    """
    empty = pd.DataFrame(columns=["label", "start_sec", "end_sec", "comment"])
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError) as exc:
        print(f"[warn] SVL parse failed {path}: {exc}")
        return empty

    rows: List[Dict] = []
    root = tree.getroot()
    for model in root.iter("model"):
        sr_str = model.get("sampleRate", "")
        try:
            svl_sr: Optional[int] = int(sr_str) if sr_str else None
        except ValueError:
            svl_sr = None

        if svl_sr and svl_sr > 0:
            sr = svl_sr
        elif source_wav_sr and source_wav_sr > 0:
            sr = source_wav_sr
        elif annotation_sr_fallback and annotation_sr_fallback > 0:
            sr = annotation_sr_fallback
        elif analysis_sr and analysis_sr > 0:
            sr = analysis_sr
            if warnings is not None:
                warnings.add(
                    "ANNOTATION_SR_FALLBACK",
                    f"SVL model has no sampleRate; using analysis_sr={sr}. Annotation timing may be approximate.",
                    "warn",
                )
                warnings.add(
                    "ANNOTATION_TIMING_APPROXIMATE",
                    "SVL annotation times are approximate — verify against a DAW render at native SR.",
                    "info",
                )
        else:
            sr = 44100
            if warnings is not None:
                warnings.add(
                    "ANNOTATION_SR_FALLBACK",
                    "SVL model has no sampleRate and no fallback available; using 44100.",
                    "warn",
                )
                warnings.add("ANNOTATION_TIMING_APPROXIMATE", "SVL annotation times approximate.", "info")

        for point in model.iter("point"):
            raw_label = point.get("label", "").strip().lower().replace(" ", "_")
            if raw_label not in SVL_LABELS:
                continue
            try:
                frame = int(point.get("frame", 0))
                duration = int(point.get("duration", 1))
            except ValueError:
                continue
            rows.append({
                "label": raw_label,
                "start_sec": frame / sr,
                "end_sec": (frame + max(duration, 1)) / sr,
                "comment": point.get("value", ""),
            })

    return pd.DataFrame(rows) if rows else empty


def find_svl(annotation_root: Optional[Path], case_id: str) -> Optional[Path]:
    if annotation_root is None:
        return None
    candidates = [
        annotation_root / f"{case_id}_source.svl",
        annotation_root / f"{case_id}.svl",
        annotation_root / f"{safe_name(case_id)}_source.svl",
        annotation_root / f"{safe_name(case_id)}.svl",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def find_telemetry_csv(
    telemetry_root: Optional[Path], case_id: str, processed_stem: str
) -> Optional[Path]:
    """Return path of matching telemetry CSV or None.

    Matching rule: <telemetry_root>/<case_id>/<processed_stem>.csv
    Falls back to lowercase stem. Case mismatch beyond that is not attempted.
    """
    if telemetry_root is None:
        return None
    base = telemetry_root / case_id
    for candidate in [
        base / f"{processed_stem}.csv",
        base / f"{processed_stem.lower()}.csv",
    ]:
        if candidate.exists():
            return candidate
    return None


def load_telemetry_df(path: Path) -> pd.DataFrame:
    """Load the body of a telemetry CSV (skipping # comment header lines)."""
    try:
        df = pd.read_csv(path, comment="#")
        return df
    except Exception as exc:
        print(f"[warn] telemetry body load failed {path}: {exc}")
        return pd.DataFrame()


def align_telemetry_df(
    df: pd.DataFrame, final_offset_samples: int, sr: int
) -> pd.DataFrame:
    """Add aligned_time_sec column by shifting time_sec by the audio alignment offset.

    final_offset_samples is the value from align_and_report: positive means the
    processed audio started early (trimmed) so telemetry time_sec needs the same
    shift subtracted to map onto the reference audio timeline.
    """
    if df.empty or "time_sec" not in df.columns:
        return df
    df = df.copy()
    df["aligned_time_sec"] = df["time_sec"] - (final_offset_samples / sr)
    return df


def annotations_to_masks(
    annotations: pd.DataFrame,
    times: np.ndarray,
) -> Dict[str, Optional[np.ndarray]]:
    """
    Convert annotation DataFrame to boolean frame masks.
    Returns None for a mask type if no relevant annotations exist.
    """
    result: Dict[str, Optional[np.ndarray]] = {
        "noise_mask": None, "tail_mask": None, "transient_mask": None,
    }
    if annotations.empty or times.size == 0:
        return result

    def label_mask(label_set: frozenset) -> Optional[np.ndarray]:
        subset = annotations[annotations["label"].isin(label_set)]
        if subset.empty:
            return None
        m = np.zeros(times.size, dtype=bool)
        for _, row in subset.iterrows():
            m[(times >= row["start_sec"]) & (times <= row["end_sec"])] = True
        return m if m.any() else None

    result["noise_mask"] = label_mask(NOISE_LABELS)
    result["tail_mask"] = label_mask(TAIL_LABELS)
    result["transient_mask"] = label_mask(ATTACK_LABELS)
    return result


# ---------------------------------------------------------------------------
# STFT / spectral helpers
# ---------------------------------------------------------------------------

def stft_mag(signal: np.ndarray, cfg: EvalConfig) -> np.ndarray:
    return np.abs(librosa.stft(
        signal, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
        win_length=cfg.win_length, window="hann", center=True,
    ))


def frame_rms(signal: np.ndarray, cfg: EvalConfig) -> np.ndarray:
    return librosa.feature.rms(
        y=signal, frame_length=cfg.win_length, hop_length=cfg.hop_length, center=True
    )[0]


def spectral_flatness(magnitude: np.ndarray) -> np.ndarray:
    return librosa.feature.spectral_flatness(S=magnitude ** 2)[0]


# ---------------------------------------------------------------------------
# Mask builders
# ---------------------------------------------------------------------------

def build_noise_mask(rms: np.ndarray) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    floor = np.percentile(rms, 20)
    median = np.median(rms)
    threshold = min(floor * 1.35, median * 0.35)
    return rms <= max(threshold, floor * 1.05)


def build_active_mask(rms: np.ndarray) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    gate = max(np.percentile(rms, 35), np.median(rms) * 0.45)
    return rms >= gate


def detect_transient_frames(
    reference: np.ndarray, cfg: EvalConfig, sr: int
) -> Tuple[np.ndarray, np.ndarray]:
    onset_env = librosa.onset.onset_strength(y=reference, sr=sr, hop_length=cfg.hop_length)
    if onset_env.size == 0:
        return onset_env, np.zeros(0, dtype=int)
    prominence = max(np.percentile(onset_env, 75) * 0.5, np.mean(onset_env))
    distance = max(1, int(0.10 * sr / cfg.hop_length))
    peaks, _ = find_peaks(onset_env, prominence=prominence, distance=distance)
    return onset_env, peaks.astype(int)


def onset_peakedness(onset_env: np.ndarray) -> float:
    if onset_env.size == 0:
        return 0.0
    p72 = float(np.percentile(onset_env, 72))
    p95 = float(np.percentile(onset_env, 95))
    return p95 / (p72 + 1.0e-6)


def bridge_short_false_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    if mask.size == 0:
        return np.zeros(0, dtype=bool)
    bridged = mask.astype(bool).copy()
    max_gap = max(0, int(max_gap))
    i = 0
    while i < bridged.size:
        if not bridged[i]:
            i += 1
            continue
        while i < bridged.size and bridged[i]:
            i += 1
        gap_start = i
        while i < bridged.size and not bridged[i]:
            i += 1
        gap_len = i - gap_start
        if 0 < gap_len <= max_gap and i < bridged.size and bridged[i]:
            bridged[gap_start:i] = True
    return bridged


def keep_tail_runs_with_onset_guard(
    mask: np.ndarray,
    min_run: int,
    onset_env: Optional[np.ndarray] = None,
    *,
    max_onset_fraction: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    kept = np.zeros_like(mask, dtype=bool)
    if mask.size == 0:
        return kept, 0.0

    min_run = max(1, int(min_run))
    onset_active = None
    if onset_env is not None and max_onset_fraction is not None:
        onset_env = fit_frame_vector(onset_env, mask.size)
        onset_active = onset_env > np.percentile(onset_env, 72)

    accepted_lengths: List[int] = []
    accepted_hofs: List[float] = []
    start: Optional[int] = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_run:
                hof = float(np.mean(onset_active[start:i])) if onset_active is not None else 0.0
                if max_onset_fraction is None or hof <= max_onset_fraction:
                    kept[start:i] = True
                    accepted_lengths.append(i - start)
                    accepted_hofs.append(hof)
            start = None
    if start is not None and mask.size - start >= min_run:
        hof = float(np.mean(onset_active[start:mask.size])) if onset_active is not None else 0.0
        if max_onset_fraction is None or hof <= max_onset_fraction:
            kept[start:mask.size] = True
            accepted_lengths.append(mask.size - start)
            accepted_hofs.append(hof)

    if not accepted_lengths:
        return kept, 0.0
    total_len = float(sum(accepted_lengths))
    mean_hof = sum(h * l for h, l in zip(accepted_hofs, accepted_lengths)) / total_len
    if max_onset_fraction is not None and mean_hof > max_onset_fraction:
        return np.zeros_like(mask, dtype=bool), float(mean_hof)
    return kept, float(mean_hof)


def build_tail_mask(
    rms: np.ndarray,
    transient_frames: np.ndarray,
    cfg: EvalConfig,
    sr: int,
    onset_env: Optional[np.ndarray] = None,
) -> np.ndarray:
    tail_mask = np.zeros_like(rms, dtype=bool)
    if rms.size == 0 or transient_frames.size == 0:
        return tail_mask
    onset_env = fit_frame_vector(onset_env, rms.size) if onset_env is not None else None
    peakedness = onset_peakedness(onset_env) if onset_env is not None else 0.0
    if peakedness > 4.5:
        return tail_mask
    tail_span = int(cfg.tail_window_sec * sr / cfg.hop_length)
    transient_guard = int(cfg.transient_guard_sec * sr / cfg.hop_length)
    noise_floor = np.percentile(rms, 20)
    rms_peak = max(float(np.max(rms)), 1.0e-9)
    noise_floor_eff = max(float(noise_floor), rms_peak * 0.010)
    active_floor = np.percentile(rms, 60)
    upper_factor = 0.85
    descent_pct = 88
    upper = max(noise_floor_eff * 1.5, active_floor * upper_factor)
    lower = noise_floor_eff * 1.05
    for peak in transient_frames:
        start = min(rms.size, peak + transient_guard)
        stop = min(rms.size, peak + tail_span)
        if stop - start < 4:
            continue
        segment = rms[start:stop]
        local_mask = (segment >= lower) & (segment <= upper)
        if np.count_nonzero(local_mask) < 3:
            continue
        smoothed = (
            pd.Series(segment).rolling(5, center=True, min_periods=1).mean().to_numpy()
        )
        descent = np.gradient(smoothed)
        local_mask &= descent <= np.percentile(descent, descent_pct)
        tail_mask[start:stop] |= local_mask
    if onset_env is None:
        return tail_mask
    filtered, _ = keep_tail_runs_with_onset_guard(
        tail_mask,
        max(3, int(0.12 * sr / cfg.hop_length)),
        onset_env,
        max_onset_fraction=0.40,
    )
    return filtered


def keep_min_true_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    return keep_tail_runs_with_onset_guard(mask, min_run)[0]


def build_drone_ambient_mask(
    rms: np.ndarray,
    flatness: np.ndarray,
    onset_env: np.ndarray,
    cfg: EvalConfig,
    sr: int,
) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)

    flatness = fit_frame_vector(flatness, rms.size)
    onset_env = fit_frame_vector(onset_env, rms.size)

    noise_floor = np.percentile(rms, 20)
    rms_peak = max(float(np.max(rms)), 1.0e-9)
    active_threshold = max(noise_floor * 2.0, np.percentile(rms, 35), rms_peak * 0.015)
    energy_gate = rms >= active_threshold

    if onset_peakedness(onset_env) > 4.5:
        return np.zeros_like(rms, dtype=bool)

    onset_p72 = np.percentile(onset_env, 72)
    low_onset = onset_env <= onset_p72
    tonal = flatness <= np.percentile(flatness, 65)

    window_frames = max(3, int(0.30 * sr / cfg.hop_length))
    rms_series = pd.Series(rms)
    local_mean = (
        rms_series.rolling(window_frames, center=True, min_periods=1).mean().to_numpy()
    )
    local_std = (
        rms_series.rolling(window_frames, center=True, min_periods=1).std().fillna(0.0).to_numpy()
    )
    local_cv = local_std / (local_mean + 1.0e-12)
    valid_cv = local_cv[np.isfinite(local_cv)]
    if valid_cv.size == 0:
        low_variance = np.zeros_like(rms, dtype=bool)
    else:
        low_variance = local_cv <= np.percentile(valid_cv, 60)

    candidate = energy_gate & low_onset & (tonal | low_variance)
    max_gap = 8
    min_run = max(6, int(0.20 * sr / cfg.hop_length))
    bridged = bridge_short_false_gaps(candidate, max_gap)
    return keep_tail_runs_with_onset_guard(
        bridged,
        min_run,
        onset_env,
        max_onset_fraction=0.40,
    )[0]


def compute_tail_detection_confidence(
    onset_peak_ratio: float,
    onset_rate: float,
    auto_tail_coverage: float,
    phrase_reject: bool,
    num_tail_frames: int,
    tail_region_source: str,
) -> float:
    if num_tail_frames < 6 or phrase_reject:
        return 0.0
    if tail_region_source == "annotation":
        return 1.0

    peak_penalty = float(np.clip((onset_peak_ratio - 1.0) / 3.0, 0.0, 1.0))
    rate_penalty = float(np.clip((onset_rate - 1.0) / 3.0, 0.0, 1.0))
    coverage_boost = float(np.clip(auto_tail_coverage / 0.5, 0.0, 1.0))
    raw = coverage_boost - 0.4 * peak_penalty - 0.3 * rate_penalty
    return float(np.clip(raw, 0.0, 1.0))


def structured_frames_mask(rms: np.ndarray, flatness: np.ndarray) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    energy_gate = np.percentile(rms, 45)
    return (rms >= energy_gate) & (flatness <= np.percentile(flatness, 45))


def harmonic_peak_mask(
    ref_mag: np.ndarray, freqs: np.ndarray, structured_mask: np.ndarray
) -> np.ndarray:
    mask = np.zeros_like(ref_mag, dtype=bool)
    if ref_mag.shape[1] == 0:
        return mask
    band_bins = np.where((freqs >= 80.0) & (freqs <= 8000.0))[0]
    if band_bins.size == 0:
        return mask
    for frame_idx in np.where(structured_mask)[0]:
        spectrum = ref_mag[:, frame_idx]
        band = spectrum[band_bins]
        if np.allclose(band, 0.0):
            continue
        prominence = max(np.percentile(band, 75) * 0.18, np.mean(band) * 0.8)
        peaks, _ = find_peaks(band, prominence=prominence, distance=3)
        for peak in peaks:
            center = band_bins[peak]
            lo = max(0, center - 2)
            hi = min(ref_mag.shape[0], center + 3)
            mask[lo:hi, frame_idx] = True
    return mask


def detect_resonance_bands(
    ref_mag: np.ndarray, freqs: np.ndarray, active_mask: np.ndarray, cfg: EvalConfig
) -> List[Tuple[float, float, float]]:
    if ref_mag.shape[1] == 0:
        return []
    weights = active_mask.astype(np.float32)
    if np.sum(weights) < 1.0:
        weights = np.ones(ref_mag.shape[1], dtype=np.float32)
    mean_spectrum = np.average(ref_mag, axis=1, weights=weights)
    target_bins = np.where((freqs >= cfg.resonance_min_hz) & (freqs <= cfg.resonance_max_hz))[0]
    if target_bins.size == 0:
        return []
    target = mean_spectrum[target_bins]
    prominence = max(np.percentile(target, 75) * 0.15, np.mean(target) * 0.75)
    peaks, _ = find_peaks(target, prominence=prominence, distance=8)
    if peaks.size == 0:
        top = np.argsort(target)[-cfg.resonance_max_bands:]
        peaks = np.sort(top)
    selected = sorted(peaks, key=lambda idx: target[idx], reverse=True)[: cfg.resonance_max_bands]
    bands: List[Tuple[float, float, float]] = []
    for peak in selected:
        center_hz = float(freqs[target_bins[peak]])
        width = max(center_hz / 8.0, 40.0)
        low_hz = max(cfg.resonance_min_hz, center_hz - width)
        high_hz = min(cfg.resonance_max_hz, center_hz + width)
        bands.append((low_hz, center_hz, high_hz))
    bands.sort(key=lambda b: b[1])
    return bands


def band_energy(
    magnitude: np.ndarray, freqs: np.ndarray,
    low_hz: float, high_hz: float, mask: np.ndarray,
) -> float:
    bins = np.where((freqs >= low_hz) & (freqs <= high_hz))[0]
    frames = np.where(mask)[0]
    if bins.size == 0 or frames.size == 0:
        return 0.0
    return float(np.sum(magnitude[np.ix_(bins, frames)] ** 2))


def masked_band_energy(
    magnitude: np.ndarray,
    freqs: np.ndarray,
    low_hz: float,
    high_hz: Optional[float],
    mask: np.ndarray,
) -> float:
    if high_hz is None:
        bins = np.where(freqs >= low_hz)[0]
    else:
        bins = np.where((freqs >= low_hz) & (freqs <= high_hz))[0]
    frames = np.where(mask)[0]
    if bins.size == 0 or frames.size == 0:
        return float("nan")
    return float(np.sum(magnitude[np.ix_(bins, frames)] ** 2))


def band_reduction_db(
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
    freqs: np.ndarray,
    low_hz: float,
    high_hz: Optional[float],
    mask: np.ndarray,
) -> Tuple[float, float]:
    ref_energy = masked_band_energy(ref_mag, freqs, low_hz, high_hz, mask)
    proc_energy = masked_band_energy(proc_mag, freqs, low_hz, high_hz, mask)
    if math.isnan(ref_energy) or math.isnan(proc_energy):
        return float("nan"), float("nan")
    ref_stable = ref_energy + 1.0e-12
    proc_stable = proc_energy + 1.0e-12
    ratio = proc_stable / ref_stable
    reduction_db = 10.0 * math.log10(ref_stable / proc_stable)
    return float(reduction_db), float(ratio)


# ---------------------------------------------------------------------------
# EDC tail analysis
# ---------------------------------------------------------------------------

def _schroeder_edc(segment: np.ndarray) -> np.ndarray:
    """Backward-integrated energy decay curve in dB, normalized to 0 at start."""
    energy = segment ** 2
    backward = np.cumsum(energy[::-1])[::-1]
    backward = np.maximum(backward, 1e-12)
    return 10.0 * np.log10(backward / backward[0])


def compute_edc_metrics(
    reference: np.ndarray,
    processed: np.ndarray,
    tail_mask: np.ndarray,
    times: np.ndarray,
    sr: int,
    cfg: EvalConfig,
) -> Tuple[Dict[str, float], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    Returns (metrics_dict, (ref_edc, proc_edc)) where EDC curves are for plotting.
    Returns zero metrics and None curves if tail region is too short.
    """
    zero = {
        "edc_tail_area_ratio": 0.0,
        "edc_slope_similarity": 0.0,
        "edc_cutoff_penalty": 0.0,
        "edc_tail_score": 0.0,
    }
    if np.count_nonzero(tail_mask) < 6:
        return zero, None

    hop = cfg.hop_length
    sample_mask = np.zeros(reference.size, dtype=bool)
    for i, m in enumerate(tail_mask):
        if m:
            s = i * hop
            e = min(reference.size, s + hop)
            sample_mask[s:e] = True

    ref_seg = reference[sample_mask]
    proc_seg = processed[sample_mask]
    min_samples = max(8, sr // 20)
    if ref_seg.size < min_samples or proc_seg.size < min_samples:
        return zero, None

    ref_edc = _schroeder_edc(ref_seg)
    proc_edc = _schroeder_edc(proc_seg)
    length = min(ref_edc.size, proc_edc.size)
    ref_edc = ref_edc[:length]
    proc_edc = proc_edc[:length]

    ref_area = float(np.sum(np.abs(ref_edc)))
    proc_area = float(np.sum(np.abs(proc_edc)))
    edc_tail_area_ratio = float(np.clip(proc_area / (ref_area + 1e-12), 0.0, 2.0))

    if length >= 4:
        corr_mat = np.corrcoef(ref_edc, proc_edc)
        corr = float(np.nan_to_num(corr_mat[0, 1], nan=0.0))
        edc_slope_similarity = float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))
    else:
        edc_slope_similarity = 0.5

    ref_floor = float(np.percentile(ref_edc, 10))
    edc_cutoff_penalty = float(np.mean(proc_edc < (ref_floor - 6.0)))

    edc_tail_score = float(np.clip(
        100.0 * (
            0.35 * min(edc_tail_area_ratio, 1.0)
            + 0.45 * edc_slope_similarity
            + 0.20 * (1.0 - edc_cutoff_penalty)
        ),
        0.0, 100.0,
    ))

    metrics = {
        "edc_tail_area_ratio": edc_tail_area_ratio,
        "edc_slope_similarity": edc_slope_similarity,
        "edc_cutoff_penalty": edc_cutoff_penalty,
        "edc_tail_score": edc_tail_score,
    }
    return metrics, (ref_edc, proc_edc)


# ---------------------------------------------------------------------------
# HPSS harmonic continuity
# ---------------------------------------------------------------------------

def compute_hpss_metrics(
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
) -> Tuple[Dict[str, float], Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """
    Run HPSS on reference and processed spectrograms.
    Returns (metrics_dict, (freqs_dummy, ref_H_mean, proc_H_mean)) for plotting.
    Treats HPSS as an auxiliary indicator, not ground truth.
    """
    zero = {
        "hpss_harmonic_retention": 0.0,
        "hpss_percussive_retention": 0.0,
        "harmonic_continuity_score": 0.0,
    }
    if ref_mag.shape[1] < 4:
        return zero, None

    try:
        ref_H, ref_P = librosa.decompose.hpss(ref_mag)
        proc_H, proc_P = librosa.decompose.hpss(proc_mag)
    except Exception:
        return zero, None

    ref_h_energy = float(np.sum(ref_H ** 2))
    proc_h_energy = float(np.sum(proc_H ** 2))
    ref_p_energy = float(np.sum(ref_P ** 2))
    proc_p_energy = float(np.sum(proc_P ** 2))

    hpss_harmonic_retention = float(
        np.clip(proc_h_energy / (ref_h_energy + 1e-12), 0.0, 2.0)
    )
    hpss_percussive_retention = float(
        np.clip(proc_p_energy / (ref_p_energy + 1e-12), 0.0, 2.0)
    )

    # Frame-by-frame cosine similarity of harmonic component
    frame_count = min(ref_H.shape[1], proc_H.shape[1])
    cosine_sims: List[float] = []
    for i in range(frame_count):
        r = ref_H[:, i]
        p = proc_H[:, i]
        denom = np.linalg.norm(r) * np.linalg.norm(p)
        if denom < 1e-12:
            continue
        cosine_sims.append(float(np.dot(r, p) / denom))

    harmonic_continuity_score = float(
        np.clip(np.mean(cosine_sims) * 100.0, 0.0, 100.0)
    ) if cosine_sims else 0.0

    metrics = {
        "hpss_harmonic_retention": hpss_harmonic_retention,
        "hpss_percussive_retention": hpss_percussive_retention,
        "harmonic_continuity_score": harmonic_continuity_score,
    }
    ref_H_mean = np.mean(ref_H, axis=1)
    proc_H_mean = np.mean(proc_H, axis=1)
    return metrics, (ref_H_mean, proc_H_mean)


# ---------------------------------------------------------------------------
# Dulling index
# ---------------------------------------------------------------------------

def compute_dulling_metrics(
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
    freqs: np.ndarray,
    active_mask: np.ndarray,
    sr: int,
) -> Dict[str, float]:
    """Spectral dulling metrics. All comparisons on active frames only."""
    zero = {
        "spectral_centroid_delta_hz": 0.0,
        "spectral_centroid_delta_pct": 0.0,
        "rolloff_delta_pct": 0.0,
        "hf_energy_retention": 1.0,
        "spectral_flux_delta": 0.0,
        "dulling_index": 0.0,
    }
    active_frames = np.where(active_mask)[0]
    if active_frames.size < 2 or freqs.size < 2:
        return zero

    ref_active = ref_mag[:, active_frames]
    proc_active = proc_mag[:, active_frames]

    # Spectral centroid
    ref_power = ref_active ** 2
    proc_power = proc_active ** 2
    freq_col = freqs[:, np.newaxis]

    ref_centroid = float(np.mean(
        np.sum(freq_col * ref_power, axis=0) / (np.sum(ref_power, axis=0) + 1e-12)
    ))
    proc_centroid = float(np.mean(
        np.sum(freq_col * proc_power, axis=0) / (np.sum(proc_power, axis=0) + 1e-12)
    ))
    centroid_delta_hz = proc_centroid - ref_centroid
    centroid_delta_pct = centroid_delta_hz / (ref_centroid + 1e-12) * 100.0

    # Spectral rolloff (85th percentile energy)
    def rolloff_hz(mag_col: np.ndarray) -> float:
        cumsum = np.cumsum(mag_col ** 2)
        total = cumsum[-1]
        if total < 1e-12:
            return 0.0
        idx = np.searchsorted(cumsum, 0.85 * total)
        return float(freqs[min(idx, freqs.size - 1)])

    ref_rolloff = float(np.mean([rolloff_hz(ref_active[:, i]) for i in range(ref_active.shape[1])]))
    proc_rolloff = float(np.mean([rolloff_hz(proc_active[:, i]) for i in range(proc_active.shape[1])]))
    rolloff_delta_pct = (proc_rolloff - ref_rolloff) / (ref_rolloff + 1e-12) * 100.0

    # HF energy retention (above 4 kHz)
    hf_bins = np.where(freqs >= 4000.0)[0]
    if hf_bins.size > 0:
        ref_hf = float(np.sum(ref_active[hf_bins, :] ** 2))
        proc_hf = float(np.sum(proc_active[hf_bins, :] ** 2))
        hf_energy_retention = float(np.clip(proc_hf / (ref_hf + 1e-12), 0.0, 2.0))
    else:
        hf_energy_retention = 1.0

    # Spectral flux delta (mean absolute frame-to-frame difference)
    ref_flux = float(np.mean(np.abs(np.diff(np.sum(ref_power, axis=0)))))
    proc_flux = float(np.mean(np.abs(np.diff(np.sum(proc_power, axis=0)))))
    spectral_flux_delta = float(abs(proc_flux - ref_flux) / (ref_flux + 1e-12))

    # Dulling index: positive = dulling, 0 = neutral
    # Weighted from centroid drop, rolloff drop, HF retention loss
    centroid_component = float(np.clip(-centroid_delta_hz, 0.0, 4000.0))
    hf_component = float(np.clip((1.0 - hf_energy_retention) * 2000.0, 0.0, 4000.0))
    rolloff_component = float(np.clip(-rolloff_delta_pct * 20.0, 0.0, 2000.0))
    dulling_index = float(
        0.40 * centroid_component + 0.40 * hf_component + 0.20 * rolloff_component
    )

    return {
        "spectral_centroid_delta_hz": centroid_delta_hz,
        "spectral_centroid_delta_pct": centroid_delta_pct,
        "rolloff_delta_pct": rolloff_delta_pct,
        "hf_energy_retention": hf_energy_retention,
        "spectral_flux_delta": spectral_flux_delta,
        "dulling_index": dulling_index,
    }


# ---------------------------------------------------------------------------
# Core metrics (v1 logic preserved; optional mask overrides added)
# ---------------------------------------------------------------------------

def compute_metrics(
    reference: np.ndarray,
    processed: np.ndarray,
    cfg: EvalConfig,
    sr: int,
    *,
    noise_mask_override: Optional[np.ndarray] = None,
    tail_mask_override: Optional[np.ndarray] = None,
    warnings: Optional[WarningCollector] = None,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    ref_mag = stft_mag(reference, cfg)
    proc_mag = stft_mag(processed, cfg)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    times = librosa.frames_to_time(np.arange(ref_mag.shape[1]), sr=sr, hop_length=cfg.hop_length)
    frame_count = ref_mag.shape[1]

    ref_rms = fit_frame_vector(frame_rms(reference, cfg), frame_count)
    proc_rms = fit_frame_vector(frame_rms(processed, cfg), frame_count)
    flatness = fit_frame_vector(spectral_flatness(ref_mag), frame_count)

    noise_mask = (
        fit_frame_vector(noise_mask_override, frame_count).astype(bool)
        if noise_mask_override is not None
        else build_noise_mask(ref_rms)
    )
    active_mask = build_active_mask(ref_rms)
    structured_mask = structured_frames_mask(ref_rms, flatness)
    onset_env, transient_frames = detect_transient_frames(reference, cfg, sr)
    onset_env = fit_frame_vector(onset_env, frame_count)

    onset_peak_ratio = onset_peakedness(onset_env)
    classic_tail_mask = build_tail_mask(ref_rms, transient_frames, cfg, sr, onset_env)
    drone_tail_mask = build_drone_ambient_mask(ref_rms, flatness, onset_env, cfg, sr)
    auto_tail_mask = classic_tail_mask | drone_tail_mask
    onset_rate = float(transient_frames.size) / max(float(reference.size) / float(sr), 1.0e-9)
    auto_tail_coverage = (
        float(np.count_nonzero(auto_tail_mask)) / float(frame_count)
        if frame_count > 0
        else 0.0
    )
    transient_phrase_reject = onset_rate > 3.0 and auto_tail_coverage < 0.38
    if transient_phrase_reject:
        classic_tail_mask = np.zeros_like(classic_tail_mask, dtype=bool)
        drone_tail_mask = np.zeros_like(drone_tail_mask, dtype=bool)
        auto_tail_mask = np.zeros_like(auto_tail_mask, dtype=bool)
    if tail_mask_override is not None:
        tail_mask = fit_frame_vector(tail_mask_override, frame_count).astype(bool)
        tail_region_source = "annotation"
    else:
        tail_mask = auto_tail_mask
        has_classic = bool(np.any(classic_tail_mask))
        has_drone = bool(np.any(drone_tail_mask))
        if has_classic and has_drone:
            tail_region_source = "classic_plus_drone"
        elif has_classic:
            tail_region_source = "classic_decay"
        elif has_drone:
            tail_region_source = "drone_ambient"
        else:
            tail_region_source = "none"
    num_classic_tail_frames = int(np.count_nonzero(classic_tail_mask))
    num_drone_tail_frames = int(np.count_nonzero(drone_tail_mask))
    num_tail_frames = int(np.count_nonzero(tail_mask))
    tail_detection_confidence = compute_tail_detection_confidence(
        onset_peak_ratio,
        onset_rate,
        auto_tail_coverage,
        transient_phrase_reject,
        num_tail_frames,
        tail_region_source,
    )
    tail_detection_warning = (
        "no_confident_tail_region"
        if num_tail_frames < 6
        else ""
    )
    if num_tail_frames >= 6 and "drone" in tail_region_source:
        tail_detection_warning = (
            "heuristic_drone_ambient_tail"
            if not tail_detection_warning
            else f"{tail_detection_warning}|heuristic_drone_ambient_tail"
        )

    harmonic_mask = harmonic_peak_mask(ref_mag, freqs, structured_mask)
    resonance_bands = detect_resonance_bands(ref_mag, freqs, active_mask, cfg)

    # Noise reduction
    if np.any(noise_mask):
        ref_noise_energy = float(np.mean(ref_rms[noise_mask] ** 2))
        proc_noise_energy = float(np.mean(proc_rms[noise_mask] ** 2))
        noise_reduction_db = 10.0 * math.log10((ref_noise_energy + 1e-12) / (proc_noise_energy + 1e-12))
        noise_reduction_score = float(np.clip((noise_reduction_db + 3.0) / 15.0 * 100.0, 0.0, 100.0))
    else:
        noise_reduction_db = float("nan")
        noise_reduction_score = float("nan")
        if warnings is not None:
            warnings.add("NO_NOISE_REGION", "No noise-dominant frames detected; noise_reduction_db = NaN.", "info")

    # Hiss/noise band diagnostics. These are descriptive metrics, not score inputs yet.
    # Noise-mask values answer "did the processor reduce noise in low-energy regions?"
    # Active-mask values answer "did it also change hiss while musical content is present?"
    hf_hiss_reduction_db, hf_hiss_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 4000.0, None, noise_mask,
    )
    hf_mid_reduction_db, hf_mid_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 4000.0, 8000.0, noise_mask,
    )
    hf_air_reduction_db, hf_air_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 8000.0, None, noise_mask,
    )
    hf_hiss_active_reduction_db, hf_hiss_active_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 4000.0, None, active_mask,
    )
    low_mid_noise_reduction_db, low_mid_noise_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 130.0, 350.0, noise_mask,
    )
    low_mid_active_reduction_db, low_mid_active_energy_ratio = band_reduction_db(
        ref_mag, proc_mag, freqs, 130.0, 350.0, active_mask,
    )

    # Harmonic retention
    harmonic_ref = float(np.sum(ref_mag[harmonic_mask] ** 2))
    harmonic_proc = float(np.sum(proc_mag[harmonic_mask] ** 2))
    harmonic_ratio = harmonic_proc / (harmonic_ref + 1e-12)
    harmonic_score = symmetric_ratio_score(harmonic_ratio)

    # Transient retention
    transient_span = max(1, int(cfg.transient_eval_sec * sr / cfg.hop_length))
    transient_ratios: List[float] = []
    attack_shape: List[float] = []
    proc_onset_env = fit_frame_vector(
        librosa.onset.onset_strength(y=processed, sr=sr, hop_length=cfg.hop_length),
        frame_count,
    )
    for frame in transient_frames:
        stop = min(ref_rms.size, frame + transient_span)
        if stop - frame < 2:
            continue
        ref_energy = float(np.sum(ref_rms[frame:stop] ** 2))
        proc_energy = float(np.sum(proc_rms[frame:stop] ** 2))
        transient_ratios.append(proc_energy / (ref_energy + 1e-12))
        ref_peak = float(np.max(onset_env[frame:stop])) if onset_env.size > frame else 0.0
        proc_peak = float(np.max(proc_onset_env[frame:stop])) if proc_onset_env.size > frame else 0.0
        attack_shape.append(proc_peak / (ref_peak + 1e-12))

    transient_score = float("nan")
    transient_ratio = float("nan")
    if transient_ratios:
        transient_ratio = float(np.median(transient_ratios))
        transient_shape_ratio = float(np.median(attack_shape)) if attack_shape else transient_ratio
        transient_score = 0.6 * symmetric_ratio_score(transient_ratio) + 0.4 * symmetric_ratio_score(transient_shape_ratio)
    elif warnings is not None:
        warnings.add("NO_TRANSIENT_REGION", "No transient onset frames detected; transient scores = NaN.", "info")

    # Tail energy + continuity
    if np.any(tail_mask):
        tail_ref_energy = float(np.mean(ref_rms[tail_mask] ** 2))
        tail_proc_energy = float(np.mean(proc_rms[tail_mask] ** 2))
        tail_energy_ratio = tail_proc_energy / (tail_ref_energy + 1e-12)
        tail_energy_score = symmetric_ratio_score(tail_energy_ratio)
    else:
        tail_energy_ratio = float("nan")
        tail_energy_score = float("nan")
        if warnings is not None:
            warnings.add("NO_TAIL_REGION", "No tail frames detected; tail energy/continuity scores = NaN.", "info")

    continuity_score = float("nan")
    cutoff_ratio = float("nan")
    flatten_ratio = float("nan")
    if np.count_nonzero(tail_mask) >= 6:
        ref_tail_db = power_db(ref_rms[tail_mask] ** 2)
        proc_tail_db = power_db(proc_rms[tail_mask] ** 2)
        contour_corr = float(np.corrcoef(ref_tail_db, proc_tail_db)[0, 1]) if ref_tail_db.size >= 2 else 0.0
        contour_corr = float(np.nan_to_num(contour_corr))
        ref_floor = np.percentile(ref_tail_db, 15)
        proc_floor = np.percentile(proc_tail_db, 15)
        cutoff_ratio = float(np.mean(proc_tail_db < (ref_floor - 6.0)))
        ref_slope_std = float(np.std(np.gradient(ref_tail_db)))
        proc_slope_std = float(np.std(np.gradient(proc_tail_db)))
        flatten_ratio = proc_slope_std / (ref_slope_std + 1e-12)
        continuity_score = float(np.clip(
            100.0 * (
                0.55 * max(0.0, contour_corr)
                + 0.25 * np.clip(1.0 - cutoff_ratio, 0.0, 1.0)
                + 0.20 * np.clip(min(flatten_ratio, 1.0 / max(flatten_ratio, 1e-6)), 0.0, 1.0)
            ),
            0.0, 100.0,
        ))

    # Resonance bands
    resonance_rows: List[Dict[str, float]] = []
    resonance_scores: List[float] = []
    for low_hz, center_hz, high_hz in resonance_bands:
        ref_band = band_energy(ref_mag, freqs, low_hz, high_hz, active_mask)
        proc_band = band_energy(proc_mag, freqs, low_hz, high_hz, active_mask)
        ratio = proc_band / (ref_band + 1e-12)
        score = symmetric_ratio_score(ratio)
        resonance_scores.append(score)
        resonance_rows.append({
            "band_low_hz": low_hz, "band_center_hz": center_hz,
            "band_high_hz": high_hz, "reference_energy": ref_band,
            "processed_energy": proc_band, "energy_ratio": ratio, "band_score": score,
        })
    resonance_score = float(np.mean(resonance_scores)) if resonance_scores else 0.0

    _components = [harmonic_score, transient_score, tail_energy_score, continuity_score, resonance_score]
    _valid_components = [c for c in _components if not math.isnan(c)]
    overall_score = float(np.mean(_valid_components)) if _valid_components else float("nan")

    frame_df = pd.DataFrame({
        "time_sec": times,
        "reference_rms": ref_rms,
        "processed_rms": proc_rms,
        "reference_rms_db": db_floor(ref_rms),
        "processed_rms_db": db_floor(proc_rms),
        "reference_onset": onset_env[: times.size],
        "processed_onset": proc_onset_env[: times.size],
        "noise_mask": noise_mask.astype(int),
        "active_mask": active_mask.astype(int),
        "structured_mask": structured_mask.astype(int),
        "tail_mask": tail_mask.astype(int),
        "classic_tail_mask": classic_tail_mask.astype(int),
        "drone_tail_mask": drone_tail_mask.astype(int),
    })
    bands_df = pd.DataFrame(resonance_rows)

    summary = {
        "noise_reduction_db": noise_reduction_db,
        "noise_reduction_score": noise_reduction_score,
        "hf_hiss_reduction_db": hf_hiss_reduction_db,
        "hf_hiss_energy_ratio": hf_hiss_energy_ratio,
        "hf_mid_reduction_db": hf_mid_reduction_db,
        "hf_mid_energy_ratio": hf_mid_energy_ratio,
        "hf_air_reduction_db": hf_air_reduction_db,
        "hf_air_energy_ratio": hf_air_energy_ratio,
        "hf_hiss_active_reduction_db": hf_hiss_active_reduction_db,
        "hf_hiss_active_energy_ratio": hf_hiss_active_energy_ratio,
        "low_mid_noise_reduction_db": low_mid_noise_reduction_db,
        "low_mid_noise_energy_ratio": low_mid_noise_energy_ratio,
        "low_mid_active_reduction_db": low_mid_active_reduction_db,
        "low_mid_active_energy_ratio": low_mid_active_energy_ratio,
        "harmonic_energy_ratio": harmonic_ratio,
        "harmonic_energy_retention_score": harmonic_score,
        "transient_energy_ratio": transient_ratio,
        "transient_retention_score": transient_score,
        "tail_energy_ratio": tail_energy_ratio,
        "tail_energy_retention_score": tail_energy_score,
        "tail_cutoff_ratio": cutoff_ratio,
        "tail_flatten_ratio": flatten_ratio,
        "tail_continuity_score": continuity_score,
        "resonance_band_preservation_score": resonance_score,
        "overall_expression_score": overall_score,
        "num_transients": int(transient_frames.size),
        "num_tail_frames": num_tail_frames,
        "num_classic_tail_frames": num_classic_tail_frames,
        "num_drone_tail_frames": num_drone_tail_frames,
        "tail_region_source": tail_region_source,
        "tail_detection_confidence": tail_detection_confidence,
        "tail_detection_warning": tail_detection_warning,
        "tail_onset_peakedness": onset_peak_ratio,
        "tail_onset_rate": onset_rate,
        "tail_auto_coverage": auto_tail_coverage,
        "tail_transient_phrase_reject": int(transient_phrase_reject),
        "num_noise_frames": int(np.count_nonzero(noise_mask)),
        "num_resonance_bands": int(len(resonance_bands)),
    }
    aux = {
        "freqs": freqs,
        "ref_mag": ref_mag,
        "proc_mag": proc_mag,
        "times": times,
        "ref_rms": ref_rms,
        "proc_rms": proc_rms,
        "active_mask": active_mask,
        "tail_mask": tail_mask,
        "classic_tail_mask": classic_tail_mask,
        "drone_tail_mask": drone_tail_mask,
        "noise_mask": noise_mask,
        "transient_frames": transient_frames,
        "resonance_bands": (
            np.asarray(resonance_bands, dtype=float)
            if resonance_bands
            else np.empty((0, 3))
        ),
    }
    return summary, frame_df, bands_df, aux


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def compute_dulling_protection_score(dulling_index: float) -> float:
    """Convert dulling_index (0=perfect, higher=worse) to a 0–100 protection score."""
    if math.isnan(dulling_index):
        return float("nan")
    return float(max(0.0, 100.0 * (1.0 - dulling_index / _DULLING_INDEX_WORST_CASE)))


def compute_weighted_score(metrics: Dict[str, float], profile: Dict[str, float]) -> float:
    """NaN-safe weighted score using a profile dict.

    Drops NaN components, renormalizes remaining weights. Returns NaN if all NaN.
    """
    valid: List[Tuple[float, float]] = []
    for key, weight in profile.items():
        v = metrics.get(key)
        if v is None or math.isnan(float(v)):
            continue
        valid.append((float(v), weight))
    if not valid:
        return float("nan")
    total_weight = sum(w for _, w in valid)
    if total_weight < 1e-9:
        return float("nan")
    return sum(v * w for v, w in valid) / total_weight


def apply_profile_penalties(
    score: float, metrics: Dict[str, float], profile_name: str
) -> Dict[str, object]:
    """Apply profile-specific expression-preserving penalties.

    Returns dict with: weighted_overall_score, penalty_total, penalty_codes, penalty_text.
    Each profile only applies its relevant penalty set; penalties are not shared globally.
    """
    if math.isnan(score):
        return {"weighted_overall_score": score, "penalty_total": 0.0,
                "penalty_codes": "", "penalty_text": ""}

    penalty_total = 0.0
    penalty_codes: List[str] = []
    penalty_parts: List[str] = []

    def _fv(key: str) -> Optional[float]:
        v = metrics.get(key)
        if v is None:
            return None
        try:
            fv = float(v)
            return None if math.isnan(fv) else fv
        except (TypeError, ValueError):
            return None

    def _deduct(amount: float, code: str, detail: str) -> None:
        nonlocal penalty_total
        penalty_total += amount
        penalty_codes.append(code)
        penalty_parts.append(f"{code}({detail},-{amount:.1f})")

    # tail / shoegaze: tail continuity cap + EDC cutoff penalty
    if profile_name in ("tail", "shoegaze"):
        tc = _fv("tail_continuity_score")
        if tc is not None and tc < 60.0:
            amount = min(10.0, (60.0 - tc) * 0.4)
            _deduct(amount, "TAIL_CONT_LOW", f"tc={tc:.1f}")
        edc = _fv("edc_cutoff_penalty")
        if edc is not None and edc > 0.5:
            _deduct(5.0, "EDC_CUTOFF", f"edc_cutoff={edc:.2f}")

    # shoegaze: high NR must not compensate for dulling
    if profile_name == "shoegaze":
        nr = _fv("noise_reduction_score")
        di = _fv("dulling_index")
        if nr is not None and nr > 80.0 and di is not None and di > 600.0:
            _deduct(5.0, "SHOEGAZE_NR_MASK", f"nr={nr:.0f},dulling={di:.0f}")

    # hiss / shoegaze: dulling penalty
    if profile_name in ("hiss", "shoegaze"):
        dp = _fv("dulling_protection_score")
        di = _fv("dulling_index")
        if dp is not None and dp < 50.0:
            amount = min(8.0, (50.0 - dp) * 0.2)
            _deduct(amount, "DULLING_HIGH", f"dp={dp:.1f}")
        elif di is not None and di > 800.0:
            _deduct(5.0, "DULLING_INDEX_HIGH", f"di={di:.0f}")

    # transient: penalize low transient retention
    if profile_name == "transient":
        tr = _fv("transient_retention_score")
        if tr is not None and tr < 60.0:
            amount = min(10.0, (60.0 - tr) * 0.3)
            _deduct(amount, "TRANSIENT_LOW", f"tr={tr:.1f}")

    # hum: penalize poor resonance / body preservation
    if profile_name == "hum":
        res = _fv("resonance_band_preservation_score")
        if res is not None and res < 50.0:
            amount = min(8.0, (50.0 - res) * 0.2)
            _deduct(amount, "RESONANCE_LOW", f"res={res:.1f}")

    final_score = float(np.clip(score - penalty_total, 0.0, 100.0))
    return {
        "weighted_overall_score": final_score,
        "penalty_total": round(penalty_total, 3),
        "penalty_codes": "|".join(penalty_codes),
        "penalty_text": " | ".join(penalty_parts),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_comparison(
    reference: np.ndarray,
    processed: np.ndarray,
    frame_df: pd.DataFrame,
    aux: Dict[str, np.ndarray],
    output_path: Path,
    sr: int,
    cfg: EvalConfig,
    title: str,
) -> None:
    freqs = aux["freqs"]
    ref_mag = aux["ref_mag"]
    proc_mag = aux["proc_mag"]
    active_mask = aux["active_mask"]
    resonance_bands = aux["resonance_bands"]
    transient_frames = aux["transient_frames"]

    time_wave = np.arange(reference.size) / sr
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)

    axes[0].plot(time_wave, reference, label="Reference", alpha=0.8, linewidth=0.8)
    axes[0].plot(time_wave, processed, label="Processed", alpha=0.7, linewidth=0.8)
    axes[0].set_title(title)
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")

    axes[1].plot(frame_df["time_sec"], frame_df["reference_rms_db"], label="Reference RMS", linewidth=1.2)
    axes[1].plot(frame_df["time_sec"], frame_df["processed_rms_db"], label="Processed RMS", linewidth=1.2)
    axes[1].fill_between(
        frame_df["time_sec"], -120, 0,
        where=frame_df["tail_mask"].astype(bool),
        color="tab:green", alpha=0.12, label="Tail frames",
    )
    axes[1].fill_between(
        frame_df["time_sec"], -120, 0,
        where=frame_df["noise_mask"].astype(bool),
        color="tab:gray", alpha=0.10, label="Noise-dominant frames",
    )
    for frame in transient_frames:
        if frame < frame_df.shape[0]:
            axes[1].axvline(frame_df["time_sec"].iat[frame], color="tab:red", alpha=0.15, linewidth=0.8)
    axes[1].set_ylabel("Frame level (dB)")
    axes[1].legend(loc="lower right")

    weights = active_mask.astype(np.float32)
    if np.sum(weights) < 1.0:
        weights = np.ones(ref_mag.shape[1], dtype=np.float32)
    ref_spec = np.average(ref_mag, axis=1, weights=weights)
    proc_spec = np.average(proc_mag, axis=1, weights=weights)
    axes[2].semilogx(freqs[1:], db_floor(ref_spec[1:]), label="Reference spectrum", linewidth=1.2)
    axes[2].semilogx(freqs[1:], db_floor(proc_spec[1:]), label="Processed spectrum", linewidth=1.2)
    for band in resonance_bands:
        axes[2].axvspan(band[0], band[2], color="tab:orange", alpha=0.12)
    axes[2].set_xlim(40, sr / 2)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude (dB)")
    axes[2].legend(loc="lower left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


def plot_spectrogram_comparison(
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    ref_db = db_floor(ref_mag)
    proc_db = db_floor(proc_mag)
    vmin = float(np.percentile(ref_db, 5))
    vmax = float(np.percentile(ref_db, 99))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, data, label in zip(axes, [ref_db, proc_db], ["Reference", "Processed"]):
        img = ax.imshow(
            data, origin="lower", aspect="auto",
            extent=[times[0], times[-1], freqs[0], freqs[-1]],
            vmin=vmin, vmax=vmax, cmap="magma",
        )
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{title} — {label}")
        fig.colorbar(img, ax=ax, label="dB")
    axes[-1].set_xlabel("Time (s)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


def plot_diff_spectrogram(
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    diff_db = db_floor(proc_mag) - db_floor(ref_mag)
    limit = float(np.percentile(np.abs(diff_db), 97))

    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    img = ax.imshow(
        diff_db, origin="lower", aspect="auto",
        extent=[times[0], times[-1], freqs[0], freqs[-1]],
        vmin=-limit, vmax=limit, cmap="RdBu_r",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"{title} — Difference (Processed − Reference, dB)")
    fig.colorbar(img, ax=ax, label="ΔdB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


def plot_edc(
    edc_curves: Optional[Tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if edc_curves is None:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.text(0.5, 0.5, "Insufficient tail data for EDC", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{title} — EDC Tail Decay")
        fig.savefig(output_path, dpi=cfg.output_dpi)
        plt.close(fig)
        return

    ref_edc, proc_edc = edc_curves
    t = np.linspace(0.0, 1.0, min(ref_edc.size, proc_edc.size))
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(t, ref_edc[: t.size], label="Reference EDC", linewidth=1.4)
    ax.plot(t, proc_edc[: t.size], label="Processed EDC", linewidth=1.4, linestyle="--")
    ax.set_xlabel("Normalized tail time")
    ax.set_ylabel("Energy (dB)")
    ax.set_title(f"{title} — EDC Tail Decay")
    ax.legend()
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


def plot_hpss(
    hpss_data: Optional[Tuple[np.ndarray, np.ndarray]],
    freqs: np.ndarray,
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hpss_data is None:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.text(0.5, 0.5, "HPSS unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{title} — HPSS Harmonic Continuity")
        fig.savefig(output_path, dpi=cfg.output_dpi)
        plt.close(fig)
        return

    ref_H_mean, proc_H_mean = hpss_data
    n = min(ref_H_mean.size, proc_H_mean.size, freqs.size)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.semilogx(freqs[1:n], db_floor(ref_H_mean[1:n]), label="Reference harmonic component", linewidth=1.3)
    ax.semilogx(freqs[1:n], db_floor(proc_H_mean[1:n]), label="Processed harmonic component",
                linewidth=1.3, linestyle="--")
    ax.set_xlim(40, freqs[-1])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean magnitude (dB)")
    ax.set_title(f"{title} — HPSS Harmonic Continuity")
    ax.legend()
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


def plot_dulling(
    frame_df: pd.DataFrame,
    dulling_metrics: Dict[str, float],
    ref_mag: np.ndarray,
    proc_mag: np.ndarray,
    freqs: np.ndarray,
    sr: int,
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    times = frame_df["time_sec"].to_numpy()
    active = frame_df["active_mask"].to_numpy().astype(bool)
    n = min(ref_mag.shape[1], proc_mag.shape[1], times.size)

    ref_power = ref_mag[:, :n] ** 2
    proc_power = proc_mag[:, :n] ** 2
    freq_col = freqs[:, np.newaxis]
    ref_centroid = np.sum(freq_col * ref_power, axis=0) / (np.sum(ref_power, axis=0) + 1e-12)
    proc_centroid = np.sum(freq_col * proc_power, axis=0) / (np.sum(proc_power, axis=0) + 1e-12)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)

    axes[0].plot(times[:n], ref_centroid, label="Reference centroid", linewidth=1.2, alpha=0.8)
    axes[0].plot(times[:n], proc_centroid, label="Processed centroid", linewidth=1.2, linestyle="--", alpha=0.8)
    axes[0].fill_between(times[:n], 0, 1, where=active[:n],
                         transform=axes[0].get_xaxis_transform(),
                         color="tab:blue", alpha=0.06, label="Active frames")
    axes[0].set_ylabel("Spectral centroid (Hz)")
    axes[0].set_title(f"{title} — Dulling Index  "
                      f"(Δ centroid {dulling_metrics['spectral_centroid_delta_hz']:+.0f} Hz, "
                      f"HF ret {dulling_metrics['hf_energy_retention']:.2f})")
    axes[0].legend(loc="upper right")

    hf_bins = np.where(freqs >= 4000.0)[0]
    if hf_bins.size > 0:
        ref_hf = np.sum(ref_power[hf_bins, :n], axis=0)
        proc_hf = np.sum(proc_power[hf_bins, :n], axis=0)
        hf_ratio = proc_hf / (ref_hf + 1e-12)
        axes[1].plot(times[:n], hf_ratio, linewidth=1.2, color="tab:orange")
        axes[1].axhline(1.0, linestyle="--", linewidth=0.8, color="gray")
        axes[1].set_ylim(0.0, min(2.0, float(np.percentile(hf_ratio, 99)) * 1.1))
        axes[1].set_ylabel("HF energy ratio (proc / ref)")
    else:
        axes[1].text(0.5, 0.5, "No HF bins above 4 kHz", ha="center", va="center",
                     transform=axes[1].transAxes)

    axes[1].set_xlabel("Time (s)")
    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Telemetry overlay plot
# ---------------------------------------------------------------------------

_MODE_COLORS = {
    "Bypass":      "#888888",
    "PEGBaseline": "#4477cc",
    "HumSafe":     "#8b8b00",
    "HissSafe":    "#cc4444",
    "TailSafe":    "#228b22",
    "Balanced":    "#8b008b",
    "Unknown":     "#cccccc",
}


def _shade_mode_blocks(
    ax: "plt.Axes",
    times: np.ndarray,
    modes: "pd.Series",
    alpha: float = 0.12,
) -> None:
    """Draw colored background blocks for each contiguous mode region."""
    if times.size == 0 or modes.empty:
        return
    prev_mode = None
    seg_start = float(times[0])
    for t, m in zip(times, modes):
        if m != prev_mode:
            if prev_mode is not None:
                ax.axvspan(seg_start, float(t), color=_MODE_COLORS.get(str(prev_mode), "#cccccc"), alpha=alpha)
            seg_start = float(t)
            prev_mode = m
    if prev_mode is not None:
        ax.axvspan(seg_start, float(times[-1]), color=_MODE_COLORS.get(str(prev_mode), "#cccccc"), alpha=alpha)


def plot_telemetry_overlay(
    telem_df: pd.DataFrame,
    frame_df: pd.DataFrame,
    output_path: Path,
    cfg: EvalConfig,
    title: str,
) -> None:
    """Generate a 4-panel telemetry overlay plot.

    Panel 0: Processed RMS (dB) + mode background shading
    Panel 1: recommendation_confidence + tail_score + structure_persistence + hiss_level + hum_ratio
    Panel 2: v2_mean_gain (left axis) + v2_seed_weight (right axis)
    Panel 3: Risk flags + v2_onset_active as stacked step traces
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    time_col = "aligned_time_sec" if "aligned_time_sec" in telem_df.columns else "time_sec"
    t = telem_df[time_col].to_numpy() if not telem_df.empty else np.array([])

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 2, 1.5, 1.5]})
    fig.suptitle(f"{title} — Telemetry Overlay", fontsize=11)

    # ── Panel 0: RMS envelope + mode shading ──────────────────────────────────
    ax0 = axes[0]
    if not frame_df.empty and "time_sec" in frame_df.columns and "processed_rms_db" in frame_df.columns:
        ax0.plot(frame_df["time_sec"], frame_df["processed_rms_db"],
                 linewidth=0.9, color="tab:blue", label="Processed RMS (dB)")
    ax0.set_ylabel("Level (dB)")
    ax0.set_title("Audio level + mode timeline")
    if not telem_df.empty and "selected_mode" in telem_df.columns and t.size > 0:
        _shade_mode_blocks(ax0, t, telem_df["selected_mode"])
        # Legend patches for mode colors
        from matplotlib.patches import Patch
        seen = telem_df["selected_mode"].unique()
        patches = [Patch(color=_MODE_COLORS.get(m, "#cccccc"), label=m, alpha=0.5) for m in seen]
        ax0.legend(handles=patches, loc="lower right", fontsize=7, ncol=min(len(patches), 4))
    ax0.set_xticklabels([])

    # ── Panel 1: confidence + feature lines ───────────────────────────────────
    ax1 = axes[1]
    ax1.set_ylabel("Score / level")
    ax1.set_title("Recommendation confidence + feature signals")
    _plotline = lambda col, label, ls="-", lw=1.1: (
        ax1.plot(t, telem_df[col].to_numpy(), label=label, linewidth=lw, linestyle=ls)
        if col in telem_df.columns and t.size > 0 else None
    )
    _plotline("recommendation_confidence", "conf", lw=1.4)
    _plotline("tail_score",  "tail_score",  "--")
    _plotline("structure_persistence", "structure", "--", 0.95)
    _plotline("hiss_level",  "hiss_level",  ":")
    _plotline("hum_ratio",   "hum_ratio",   "-.")
    if not telem_df.empty and "recommended_mode" in telem_df.columns and t.size > 0:
        _shade_mode_blocks(ax1, t, telem_df["recommended_mode"], alpha=0.07)
    ax1.set_ylim(-0.05, 1.25)
    ax1.legend(loc="upper right", fontsize=7, ncol=4)
    ax1.set_xticklabels([])

    # ── Panel 2: v2_mean_gain + v2_seed_weight ────────────────────────────────
    ax2 = axes[2]
    ax2.set_ylabel("v2_mean_gain", color="tab:blue")
    ax2.set_title("V2 backend: mean gain + seed weight")
    ax2r = ax2.twinx()
    ax2r.set_ylabel("v2_seed_weight", color="tab:orange")
    if not telem_df.empty and t.size > 0:
        if "v2_mean_gain" in telem_df.columns:
            ax2.plot(t, telem_df["v2_mean_gain"].to_numpy(),
                     color="tab:blue", linewidth=1.0, label="mean_gain")
            ax2.tick_params(axis="y", labelcolor="tab:blue")
        if "v2_seed_weight" in telem_df.columns:
            ax2r.plot(t, telem_df["v2_seed_weight"].to_numpy(),
                      color="tab:orange", linewidth=1.0, linestyle="--", label="seed_weight")
            ax2r.tick_params(axis="y", labelcolor="tab:orange")
    ax2.set_xticklabels([])

    # ── Panel 3: risk flags + onset_active ────────────────────────────────────
    ax3 = axes[3]
    ax3.set_ylabel("Flag (0/1)")
    ax3.set_title("Risk flags + onset active")
    ax3.set_xlabel("Time (s)")
    risk_cols = [
        ("tail_risk",      "tail_risk",      "tab:green"),
        ("hiss_risk",      "hiss_risk",      "tab:red"),
        ("hum_risk",       "hum_risk",       "tab:olive"),
        ("transient_risk", "transient_risk", "tab:purple"),
        ("v2_onset_active","onset_active",   "tab:cyan"),
        ("do_not_overclean","no_overclean",  "tab:pink"),
    ]
    offsets = np.linspace(0.0, len(risk_cols) - 1, len(risk_cols))
    if not telem_df.empty and t.size > 0:
        for (col, label, color), offset in zip(risk_cols, offsets):
            if col in telem_df.columns:
                vals = telem_df[col].to_numpy().astype(float) * 0.7 + offset
                ax3.fill_between(t, offset, vals, step="post",
                                 color=color, alpha=0.55, label=label)
    ax3.set_yticks([])
    ax3.legend(loc="upper right", fontsize=7, ncol=3)

    fig.savefig(output_path, dpi=cfg.output_dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NPZ output
# ---------------------------------------------------------------------------

def save_npz(
    output_path: Path,
    aux: Dict[str, np.ndarray],
    mode: str = "light",
    dtype_str: str = "float32",
    max_frames: int = NPZ_MAX_FRAMES_DEFAULT,
    warnings: Optional[WarningCollector] = None,
) -> None:
    """Save evaluation arrays to NPZ.

    mode='none'  : skip entirely (NPZ_SKIPPED warning).
    mode='light' : times, freqs, RMS vectors, masks, transient_frames.
    mode='full'  : also saves ref_mag, proc_mag, diff_mag_db.
                   Decimated when frames exceed max_frames (NPZ_DECIMATED warning).
                   Falls back to light if full save raises MemoryError (NPZ_FALLBACK_TO_LIGHT).
    NPZ_DOWNCAST is emitted when dtype_str == 'float16'.
    """
    def _warn(code: str, msg: str, sev: str = "info") -> None:
        if warnings is not None:
            warnings.add(code, msg, sev)

    if mode == "none":
        _warn("NPZ_SKIPPED", "NPZ output skipped (--npz-mode none).", "info")
        return

    dtype = np.float16 if dtype_str == "float16" else np.float32
    if dtype_str == "float16":
        _warn("NPZ_DOWNCAST", "Spectrogram arrays downcast to float16 (--npz-dtype float16).", "info")

    light_arrays: Dict[str, np.ndarray] = {
        "times": aux["times"],
        "freqs": aux["freqs"],
        "ref_rms": aux["ref_rms"].astype(np.float32),
        "proc_rms": aux["proc_rms"].astype(np.float32),
        "noise_mask": aux["noise_mask"].astype(np.uint8),
        "active_mask": aux["active_mask"].astype(np.uint8),
        "tail_mask": aux["tail_mask"].astype(np.uint8),
        "transient_frames": aux["transient_frames"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "full":
        ref_mag = aux["ref_mag"]
        proc_mag = aux["proc_mag"]
        n_frames = ref_mag.shape[1]
        decimated = False
        if n_frames > max_frames:
            idx = np.round(np.linspace(0, n_frames - 1, max_frames)).astype(int)
            ref_mag = ref_mag[:, idx]
            proc_mag = proc_mag[:, idx]
            decimated = True
            _warn("NPZ_DECIMATED",
                  f"Spectrogram decimated from {n_frames} to {max_frames} frames (--max-npz-frames).",
                  "info")
        diff_mag_db = db_floor(proc_mag) - db_floor(ref_mag)
        full_arrays = {
            **light_arrays,
            "ref_mag": ref_mag.astype(dtype),
            "proc_mag": proc_mag.astype(dtype),
            "diff_mag_db": diff_mag_db.astype(dtype),
        }
        try:
            np.savez_compressed(output_path, **full_arrays)
            return
        except MemoryError:
            _warn("NPZ_FALLBACK_TO_LIGHT",
                  "MemoryError saving full NPZ; falling back to light mode.", "warn")

    np.savez_compressed(output_path, **light_arrays)


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

def build_scorecard(
    group_rows: List[Dict],
    warnings: Optional[WarningCollector] = None,
) -> pd.DataFrame:
    if not group_rows:
        return pd.DataFrame()

    rows = []
    for r in group_rows:
        rows.append({
            "mode": detect_mode_from_filename(str(r.get("processed_file", ""))),
            "noise_reduction_score": r.get("noise_reduction_score", 0.0),
            "noise_reduction_db": r.get("noise_reduction_db", 0.0),
            "tone_retention_score": r.get("harmonic_energy_retention_score", 0.0),
            "dulling_index": r.get("dulling_index", 0.0),
            "tail_energy_retention_score": r.get("tail_energy_retention_score", 0.0),
            "tail_continuity_score": r.get("tail_continuity_score", 0.0),
            "edc_tail_score": r.get("edc_tail_score", 0.0),
            "transient_retention_score": r.get("transient_retention_score", 0.0),
            "resonance_preservation_score": r.get("resonance_band_preservation_score", 0.0),
            "harmonic_continuity_score": r.get("harmonic_continuity_score", 0.0),
            "legacy_overall_expression_score": r.get("legacy_overall_expression_score"),
            "weighted_overall_score_before_penalty": r.get("weighted_overall_score_before_penalty"),
            "weighted_overall_score": r.get("weighted_overall_score"),
            "overall_expression_score": r.get("overall_expression_score", 0.0),
            "score_profile": r.get("score_profile", "default"),
            "score_status": r.get("score_status", ""),
            "penalty_total": r.get("penalty_total", 0.0),
            "penalty_codes": r.get("penalty_codes", ""),
            "penalty_text": r.get("penalty_text", ""),
            "num_tail_frames": r.get("num_tail_frames", 0),
            "tail_region_source": r.get("tail_region_source", ""),
            "tail_detection_confidence": r.get("tail_detection_confidence", 0.0),
            "warning_codes": r.get("warning_codes", ""),
            "processed_file": r.get("processed_file", ""),
        })

    df = pd.DataFrame(rows)

    # Hardened baseline: try bypass first, then peg, then BASELINE_MISSING
    bypass_expr = df.loc[df["mode"] == "bypass", "overall_expression_score"]
    peg_expr = df.loc[df["mode"] == "peg", "overall_expression_score"]

    peg_val: Optional[float] = float(peg_expr.iloc[0]) if not peg_expr.empty else None
    bypass_val: Optional[float] = float(bypass_expr.iloc[0]) if not bypass_expr.empty else None

    baseline_val: Optional[float] = bypass_val if bypass_val is not None else peg_val
    baseline_source = (
        "bypass" if bypass_val is not None
        else ("peg" if peg_val is not None else "BASELINE_MISSING")
    )
    df["baseline_source"] = baseline_source

    def _safe_delta(v: float, ref: Optional[float]) -> Optional[float]:
        if ref is None or v is None:
            return None
        try:
            fv = float(v)
            return None if math.isnan(fv) else round(fv - ref, 2)
        except (TypeError, ValueError):
            return None

    df["delta_vs_peg"] = df["overall_expression_score"].apply(lambda v: _safe_delta(v, peg_val))
    df["delta_vs_bypass"] = df["overall_expression_score"].apply(lambda v: _safe_delta(v, bypass_val))
    df["delta_vs_baseline"] = df["overall_expression_score"].apply(lambda v: _safe_delta(v, baseline_val))

    if baseline_source == "BASELINE_MISSING" and warnings is not None:
        warnings.add(
            "BASELINE_MISSING",
            "No bypass or PEG row found in this group; delta_vs_baseline is unavailable.",
            "warn",
        )

    return df


# ---------------------------------------------------------------------------
# Telemetry metrics
# ---------------------------------------------------------------------------

def compute_telemetry_metrics(
    df: pd.DataFrame,
    warnings: Optional[WarningCollector] = None,
) -> Dict[str, float]:
    """Summarise a telemetry DataFrame into scalar metrics.

    Returns an empty dict if the DataFrame is empty or lacks expected columns.
    All values are floats or ints; booleans are stored as 0/1.

    When *warnings* is provided, integrity checks (dropped frames, time gaps,
    sample-index gaps, dynamic latency/FFT size, mode changes) emit warning
    codes that propagate into summary.csv and report.md.
    """
    if df.empty:
        return {}

    active_df = df
    if "v2_dry_path_rms" in df.columns:
        dry_rms = pd.to_numeric(df["v2_dry_path_rms"], errors="coerce")
        filtered = df[dry_rms > 0.001]
        if not filtered.empty:
            active_df = filtered

    result: Dict[str, object] = {
        "telemetry_metric_frame_count": int(len(active_df)),
    }

    def _col_mean(col: str) -> Optional[float]:
        if col in active_df.columns:
            return float(active_df[col].mean())
        return None

    def _col_min(col: str) -> Optional[float]:
        if col in active_df.columns:
            return float(active_df[col].min())
        return None

    # Recommendation quality
    v = _col_mean("recommendation_confidence")
    if v is not None:
        result["recommendation_confidence_mean"] = v

    # Mode agreement (selected == recommended)
    if "selected_mode" in df.columns and "recommended_mode" in df.columns:
        result["mode_agreement_rate"] = float(
            (df["selected_mode"] == df["recommended_mode"]).mean()
        )

    # Overclean / risk rates
    for col, key in [
        ("do_not_overclean", "overclean_warning_rate"),
        ("tail_risk",        "tail_risk_rate"),
        ("hiss_risk",        "hiss_risk_rate"),
        ("hum_risk",         "hum_risk_rate"),
        ("transient_risk",   "transient_risk_rate"),
        ("v2_onset_active",  "onset_active_rate"),
    ]:
        v = _col_mean(col)
        if v is not None:
            result[key] = v

    v = _col_mean("structure_persistence")
    if v is not None:
        result["structure_persistence_mean"] = v

    for col, key in [
        ("hiss_level", "hiss_level_mean"),
        ("hiss_level_alt", "hiss_level_alt_mean"),
        ("hf_mid_flatness", "hf_mid_flatness_mean"),
        ("hf_air_flatness", "hf_air_flatness_mean"),
    ]:
        v = _col_mean(col)
        if v is not None:
            result[key] = v

    # V2 backend gain
    for col, key in [
        ("v2_mean_gain", "mean_v2_gain"),
        ("v2_mean_gain_low", "mean_v2_gain_low"),
        ("v2_mean_gain_hf_mid", "mean_v2_gain_hf_mid"),
        ("v2_mean_gain_hf_air", "mean_v2_gain_hf_air"),
        ("v2_floor_dominated_fraction", "v2_floor_dominated_fraction_mean"),
    ]:
        v = _col_mean(col)
        if v is not None:
            result[key] = v
    v = _col_min("v2_mean_gain")
    if v is not None:
        result["min_v2_gain"] = v

    # Seed-weight decay: does the tracker gain independence from the seed prior?
    if "v2_seed_weight" in df.columns and len(df) >= 4:
        half = len(df) // 2
        first_half_mean = float(df["v2_seed_weight"].iloc[:half].mean())
        second_half_mean = float(df["v2_seed_weight"].iloc[half:].mean())
        result["seed_decay_observed"] = int(second_half_mean < first_half_mean * 0.85)

    # ── Telemetry integrity checks ────────────────────────────────────────────

    # A. Dropped-frame detection
    if "dropped_frames_count" in df.columns:
        total_dropped = int(df["dropped_frames_count"].sum())
        drop_events = int((df["dropped_frames_count"] > 0).sum())
        result["telemetry_dropped_frames_total"] = total_dropped
        result["telemetry_dropped_frame_events"] = drop_events
        result["telemetry_has_dropped_frames"] = int(total_dropped > 0)
        if total_dropped > 0 and warnings is not None:
            warnings.add(
                "TELEMETRY_DROPPED_FRAMES",
                f"Dropped frames: {total_dropped} total across {drop_events} event(s). "
                "Telemetry has gaps; evaluation trust is reduced.",
                "warn",
            )

    # B. Timestamp jump detection
    if "time_sec" in df.columns and len(df) >= 3:
        dt = df["time_sec"].diff()
        valid_dt = dt[(dt > 0) & np.isfinite(dt)].dropna()
        if len(valid_dt) >= 2:
            expected_dt = float(valid_dt.median())
            gap_threshold = max(expected_dt * 2.5, expected_dt + 0.050)
            abnormal = dt[dt > gap_threshold].dropna()
            result["telemetry_expected_dt_sec"] = round(expected_dt, 6)
            if len(abnormal) > 0:
                result["telemetry_time_gap_count"] = int(len(abnormal))
                result["telemetry_max_time_gap_sec"] = round(float(abnormal.max()), 4)
                if warnings is not None:
                    warnings.add(
                        "TELEMETRY_TIME_GAP",
                        f"{len(abnormal)} timestamp gap(s) detected "
                        f"(max {result['telemetry_max_time_gap_sec']:.3f}s, "
                        f"expected {expected_dt:.4f}s). "
                        "May indicate dropped telemetry frames or processing interruption.",
                        "warn",
                    )

    # C. Sample-index jump detection
    if "sample_index" in df.columns and len(df) >= 3:
        si_diff = df["sample_index"].diff()
        valid_si = si_diff[(si_diff > 0) & np.isfinite(si_diff)].dropna()
        if len(valid_si) >= 2:
            expected_step = float(valid_si.median())
            si_jumps = si_diff[si_diff > expected_step * 2.5].dropna()
            if len(si_jumps) > 0:
                result["telemetry_sample_gap_count"] = int(len(si_jumps))
                result["telemetry_max_sample_gap"] = int(si_jumps.max())
                if warnings is not None:
                    warnings.add(
                        "TELEMETRY_SAMPLE_GAP",
                        f"{len(si_jumps)} sample-index gap(s) detected "
                        f"(max {result['telemetry_max_sample_gap']} samples, "
                        f"expected step {int(expected_step)}). "
                        "May indicate audio buffer discontinuity.",
                        "warn",
                    )

    # D. Dynamic FFT size / latency change detection
    if "v2_fft_size" in df.columns:
        nonzero_sizes = df.loc[df["v2_fft_size"] > 0, "v2_fft_size"].dropna()
        unique_sizes = sorted(nonzero_sizes.unique().tolist())
        if len(unique_sizes) > 1:
            result["telemetry_v2_fft_size_changed"] = 1
            if warnings is not None:
                warnings.add(
                    "TELEMETRY_FFT_SIZE_CHANGED",
                    f"v2_fft_size changed during session: {unique_sizes}. "
                    "Latency and frame alignment may be inconsistent.",
                    "warn",
                )

    if "est_latency_ms" in df.columns:
        finite_lat = (
            df["est_latency_ms"]
            .replace([float("inf"), -float("inf")], float("nan"))
            .dropna()
        )
        if len(finite_lat) >= 2:
            lat_min = float(finite_lat.min())
            lat_max = float(finite_lat.max())
            lat_range = lat_max - lat_min
            result["telemetry_latency_min_ms"] = round(lat_min, 3)
            result["telemetry_latency_max_ms"] = round(lat_max, 3)
            result["telemetry_latency_range_ms"] = round(lat_range, 3)
            if lat_range > 1.0 and warnings is not None:
                warnings.add(
                    "TELEMETRY_LATENCY_CHANGED",
                    f"Reported latency changed by {lat_range:.2f} ms "
                    f"(min {lat_min:.2f} ms, max {lat_max:.2f} ms). "
                    "Alignment accuracy may be reduced.",
                    "warn",
                )

    # E. Mode-change detection
    if "selected_mode" in df.columns:
        unique_modes = sorted(df["selected_mode"].dropna().astype(str).unique().tolist())
        if len(unique_modes) > 1:
            result["telemetry_mode_changed"] = 1
            if warnings is not None:
                warnings.add(
                    "TELEMETRY_MODE_CHANGED",
                    f"selected_mode changed during session: {unique_modes}. "
                    "Multi-mode segments should be interpreted with caution.",
                    "warn",
                )

    return {k: v for k, v in result.items() if v is not None}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(value, precision: int = 1) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return str(value)


def generate_report(
    group_name: str,
    scorecard: pd.DataFrame,
    group_rows: List[Dict],
    plots_dir: Path,
    output_path: Path,
    telemetry_stems: Optional[set] = None,
    settings: Optional[Dict] = None,
    group_warnings: Optional[WarningCollector] = None,
) -> None:
    date_str = datetime.date.today().isoformat()
    lines: List[str] = [
        f"# Evaluation Report — {group_name}",
        "",
        f"**Date:** {date_str}  ",
        f"**Group:** {group_name}  ",
        "",
    ]

    if settings:
        lines += ["## Settings", ""]
        for k, v in settings.items():
            lines.append(f"- **{k}:** {v}")
        lines += ["", "---", ""]

    # Group-level warnings (e.g. BASELINE_MISSING)
    if group_warnings is not None and group_warnings.count() > 0:
        lines += ["## Group Warnings", ""]
        for w in group_warnings._warnings:
            sev_tag = " ⚠️" if w.severity == "severe" else (" ℹ️" if w.severity == "info" else "")
            lines.append(f"- `{w.code}`{sev_tag}: {w.message}")
        lines += ["", "---", ""]

    # Collect per-file warnings
    warn_rows = [r for r in group_rows if r.get("warning_count", 0) > 0]
    severe_rows = [r for r in group_rows if r.get("severe_warning_count", 0) > 0]
    if severe_rows or warn_rows:
        lines += ["## Warnings", ""]
        for r in warn_rows:
            proc = r.get("processed_file", "?")
            codes = r.get("warning_codes", "")
            count = r.get("warning_count", 0)
            sev = r.get("severe_warning_count", 0)
            sev_tag = " ⚠️ SEVERE" if sev > 0 else ""
            lines.append(f"- `{proc}` — {count} warning(s){sev_tag}: `{codes}`")
        lines += ["", "---", ""]

    # Alignment confidence summary
    conf_rows = [(r.get("processed_file", "?"), r.get("alignment_confidence", "?"),
                  r.get("sync_red_flag", False)) for r in group_rows]
    if conf_rows:
        lines += ["## Alignment Confidence", ""]
        for proc, conf, red_flag in conf_rows:
            flag = " 🔴" if red_flag else ""
            lines.append(f"- `{proc}`: {conf}{flag}")
        lines += ["", "---", ""]

    lines += [
        "## Scorecard",
        "",
    ]

    if not scorecard.empty:
        header = (
            "| Mode | NR dB | HFHiss dB | ToneRet | Dulling | TailRet | TailCont | EDC | "
            "TailSrc | TailN | TailConf | TransRet | ResPres | ExprScore | Δ PEG | Δ Bypass |"
        )
        divider = "|" + "|".join(["---"] * 16) + "|"
        lines += [header, divider]
        for _, row in scorecard.iterrows():
            lines.append(
                f"| {row.get('mode', '?')} "
                f"| {_fmt(row.get('noise_reduction_db'), 2)} "
                f"| {_fmt(row.get('hf_hiss_reduction_db'), 2)} "
                f"| {_fmt(row.get('tone_retention_score'))} "
                f"| {_fmt(row.get('dulling_index', 0.0), 0)} Hz "
                f"| {_fmt(row.get('tail_energy_retention_score'))} "
                f"| {_fmt(row.get('tail_continuity_score'))} "
                f"| {_fmt(row.get('edc_tail_score'))} "
                f"| {row.get('tail_region_source', '') or 'none'} "
                f"| {int(row.get('num_tail_frames', 0) or 0)} "
                f"| {_fmt(row.get('tail_detection_confidence'), 2)} "
                f"| {_fmt(row.get('transient_retention_score'))} "
                f"| {_fmt(row.get('resonance_preservation_score'))} "
                f"| **{_fmt(row.get('overall_expression_score'))}** "
                f"| {_fmt(row.get('delta_vs_peg', None), 2)} "
                f"| {_fmt(row.get('delta_vs_bypass', None), 2)} |"
            )
    else:
        lines.append("_No scorecard data._")

    lines += ["", "---", "", "## Per-Mode Plots", ""]

    telemetry_stems = telemetry_stems or set()

    for r in group_rows:
        proc_file = str(r.get("processed_file", ""))
        mode = detect_mode_from_filename(proc_file)
        stem = safe_name(f"{group_name}__{Path(proc_file).stem}")
        proc_stem = Path(proc_file).stem
        has_telem = proc_stem in telemetry_stems

        lines += [
            f"### {mode} (`{proc_file}`)",
            "",
            f"![Waveform comparison]({plots_dir.name}/{stem}.png)",
            f"![Spectrogram]({plots_dir.name}/{stem}_spectrogram.png)",
            f"![Difference spectrogram]({plots_dir.name}/{stem}_diff.png)",
            f"![EDC tail decay]({plots_dir.name}/{stem}_edc.png)",
            f"![HPSS harmonic continuity]({plots_dir.name}/{stem}_hpss.png)",
            f"![Dulling index]({plots_dir.name}/{stem}_dulling.png)",
            "",
        ]
        if has_telem:
            lines += [
                f"![Telemetry overlay]({plots_dir.name}/{stem}_telemetry.png)",
                "",
            ]
        else:
            lines += [
                "> _No telemetry CSV matched for this mode._",
                "",
            ]

    # Telemetry summary table (all rows that have telemetry metrics)
    telem_metric_keys = [
        "recommendation_confidence_mean", "mode_agreement_rate",
        "overclean_warning_rate", "tail_risk_rate", "hiss_risk_rate",
        "hum_risk_rate", "onset_active_rate", "mean_v2_gain", "min_v2_gain",
        "seed_decay_observed",
    ]
    telem_rows = [r for r in group_rows if any(k in r for k in telem_metric_keys)]
    if telem_rows:
        lines += ["---", "", "## Telemetry Summary", ""]
        header_keys = [k for k in telem_metric_keys if any(k in r for r in telem_rows)]
        col_headers = ["mode"] + header_keys
        lines.append("| " + " | ".join(col_headers) + " |")
        lines.append("|" + "|".join(["---"] * len(col_headers)) + "|")
        for r in telem_rows:
            mode_name = detect_mode_from_filename(str(r.get("processed_file", "")))
            cells = [mode_name]
            for k in header_keys:
                cells.append(_fmt(r.get(k), 3))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # Telemetry integrity section (per-file integrity flags)
    integrity_keys = [
        "telemetry_dropped_frames_total",
        "telemetry_time_gap_count",
        "telemetry_latency_range_ms",
        "telemetry_mode_changed",
    ]
    integrity_rows = [r for r in group_rows if any(k in r for k in integrity_keys)]
    if integrity_rows:
        lines += ["---", "", "## Telemetry Integrity", ""]
        lines.append(
            "| mode | dropped_frames | time_gap_count"
            " | latency_range_ms | mode_changed |"
        )
        lines.append("|---|---|---|---|---|")
        for r in integrity_rows:
            mode_name = detect_mode_from_filename(str(r.get("processed_file", "")))
            dropped   = r.get("telemetry_dropped_frames_total", "—")
            gaps      = r.get("telemetry_time_gap_count", "—")
            lat_range = r.get("telemetry_latency_range_ms")
            lat_str   = f"{lat_range:.2f}" if isinstance(lat_range, float) else "—"
            changed   = "yes" if r.get("telemetry_mode_changed", 0) else "—"
            lines.append(f"| {mode_name} | {dropped} | {gaps} | {lat_str} | {changed} |")
        lines.append("")

    lines += [
        "---",
        "",
        "## Listening Notes",
        "",
        "_Complete `listening_notes/<clip>_notes.md` using the template in docs/EVALUATION_PROTOCOL.md._",
        "",
        "### Artifact Checklist",
        "",
        "| Artifact | bypass | peg | humsafe | hisssafe | tailsafe | balanced |",
        "|----------|--------|-----|---------|----------|----------|----------|",
        "| Tail truncation | | | | | | |",
        "| Residual noise | | | | | | |",
        "| Musical noise | | | | | | |",
        "| Dulling | | | | | | |",
        "| Pumping | | | | | | |",
        "| Latency feel | | | | | | |",
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Group discovery / reference selection
# ---------------------------------------------------------------------------

def is_supported_audio_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def audio_files_in_dir(directory: Path) -> List[Path]:
    return sorted(p for p in directory.iterdir() if is_supported_audio_file(p))


def choose_reference(audio_files: Sequence[Path], explicit_name: Optional[str]) -> Optional[Path]:
    if explicit_name:
        matches = [p for p in audio_files if p.name == explicit_name]
        return matches[0] if matches else None

    def score(path: Path) -> Tuple[int, int]:
        stem = path.stem.lower()
        hint_score = sum(1 for hint in REFERENCE_HINTS if hint in stem)
        processed_penalty = sum(1 for hint in PROCESSED_HINTS if hint in stem)
        return (hint_score, -processed_penalty)

    ranked = sorted(audio_files, key=score, reverse=True)
    if ranked and score(ranked[0])[0] > 0:
        return ranked[0]
    return audio_files[0] if len(audio_files) >= 2 else None


def discover_groups(input_root: Path, recursive: bool) -> List[Path]:
    if recursive:
        directories = sorted({p.parent for p in input_root.rglob("*") if is_supported_audio_file(p)})
    else:
        directories = [input_root]
        directories.extend(sorted(p for p in input_root.iterdir() if p.is_dir()))
    result = []
    for d in directories:
        audio_files = audio_files_in_dir(d)
        if len(audio_files) == 1:
            print(
                f"[warn] {d}: only 1 supported audio file found ({audio_files[0].name}) — "
                f"need at least reference + one processed file; skipping"
            )
        elif len(audio_files) >= 2:
            result.append(d)
    return result


def summarize_group(group_name: str, rows: pd.DataFrame) -> str:
    if rows.empty:
        return f"{group_name}: no processed files were evaluated."
    best_expression = rows.sort_values("overall_expression_score", ascending=False).iloc[0]
    best_noise = rows.sort_values("noise_reduction_db", ascending=False).iloc[0]
    weakest_tail = rows.sort_values("tail_continuity_score", ascending=True).iloc[0]
    return textwrap.dedent(f"""\
        Group: {group_name}
        Reference: {rows['reference_file'].iloc[0]}
        Processed files: {len(rows)}

        Best overall expression preservation:
        - {best_expression['processed_file']} ({best_expression['overall_expression_score']:.1f}/100)

        Strongest measured noise reduction:
        - {best_noise['processed_file']} ({best_noise['noise_reduction_db']:.2f} dB)

        Tail continuity risk to inspect first:
        - {weakest_tail['processed_file']} ({weakest_tail['tail_continuity_score']:.1f}/100)
        """).strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    cfg = EvalConfig(sample_rate=args.sample_rate)
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    groups = discover_groups(input_root, args.recursive)
    if not groups:
        exts = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise RuntimeError(
            f"No directories with paired supported audio files found under {input_root} "
            f"(extensions: {exts})"
        )

    # Global latency hint from legacy --telemetry-csv (single-file mode)
    global_latency_samples: Optional[int] = None
    if args.telemetry_csv and args.telemetry_csv.exists():
        telem_meta = read_telemetry_metadata(args.telemetry_csv, cfg.sample_rate)
        global_latency_samples = telem_meta.get("plugin_latency_samples")

    metrics_dir = output_root / "metrics"
    plots_dir = output_root / "plots"
    summaries_dir = output_root / "group_summaries"
    npz_dir = output_root / "npz"
    for d in [metrics_dir, plots_dir, summaries_dir, npz_dir]:
        d.mkdir(parents=True, exist_ok=True)

    score_profile = SCORE_PROFILES[args.score_profile]
    report_settings = {
        "sample_rate": cfg.sample_rate,
        "score_profile": args.score_profile,
        "npz_mode": args.npz_mode,
        "npz_dtype": args.npz_dtype,
        "max_npz_frames": args.max_npz_frames,
        "pulse_detection": "disabled" if args.disable_pulse_detection else "adaptive-MAD",
    }

    summary_rows: List[Dict] = []
    alignment_rows: List[Dict] = []

    for group_dir in groups:
        audio_files = audio_files_in_dir(group_dir)
        reference_path = choose_reference(audio_files, args.reference_name)
        if reference_path is None:
            print(f"[skip] {group_dir}: could not determine reference file")
            continue

        processed_paths = [p for p in audio_files if p != reference_path]
        if not processed_paths:
            print(f"[skip] {group_dir}: no processed files besides {reference_path.name}")
            continue

        reference = load_audio(reference_path, cfg.sample_rate)
        if reference.size < int(cfg.min_duration_sec * cfg.sample_rate):
            print(f"[skip] {group_dir}: reference too short")
            continue

        # Read native SR of reference audio for SVL fallback chain
        source_wav_sr = read_original_sr(reference_path)

        # Group-level warning collector (for baseline, annotations, etc.)
        group_warnings = WarningCollector()

        # Load SVL annotations for this group
        svl_path = find_svl(args.annotation_root, group_dir.name)
        annotations: pd.DataFrame = pd.DataFrame()
        if svl_path is not None:
            annotations = parse_svl(
                svl_path,
                source_wav_sr=source_wav_sr,
                annotation_sr_fallback=args.annotation_sample_rate,
                analysis_sr=cfg.sample_rate,
                warnings=group_warnings,
            )
            if not annotations.empty:
                print(f"[annot] {group_dir.name}: loaded {len(annotations)} regions from {svl_path.name}")

        group_rows: List[Dict] = []
        group_telemetry_stems: set = set()


        for processed_path in processed_paths:
            file_warnings = WarningCollector()
            processed_raw = load_audio(processed_path, cfg.sample_rate)
            mode = detect_mode_from_filename(processed_path.name)
            case_id = group_dir.name

            # Per-mode telemetry: find and load matching CSV if --telemetry-root given
            telem_csv_path = find_telemetry_csv(
                getattr(args, "telemetry_root", None), case_id, processed_path.stem
            )
            telem_df: pd.DataFrame = pd.DataFrame()
            per_file_latency: Optional[int] = None
            per_file_telem_meta: Dict = {}
            if telem_csv_path is not None:
                try:
                    per_file_telem_meta = read_telemetry_metadata(telem_csv_path, cfg.sample_rate)
                    per_file_latency = per_file_telem_meta.get("plugin_latency_samples")
                    telem_df = load_telemetry_df(telem_csv_path)
                    if not telem_df.empty:
                        print(f"  [telem] {processed_path.name}: {len(telem_df)} frames from {telem_csv_path.name}")
                    else:
                        file_warnings.add("TELEMETRY_LOAD_FAILED", f"Telemetry CSV loaded empty: {telem_csv_path.name}", "warn")
                except Exception as exc:
                    file_warnings.add("TELEMETRY_LOAD_FAILED", f"Telemetry CSV load error: {exc}", "warn")
            elif args.telemetry_root is not None:
                file_warnings.add("TELEMETRY_MISSING", f"No telemetry CSV found for {processed_path.name}", "info")

            # Latency for alignment: per-file CSV takes priority over global legacy hint
            latency_for_alignment = (
                per_file_latency if per_file_latency is not None else global_latency_samples
            )

            aligned, align_meta = align_and_report(
                reference, processed_raw, cfg.sample_rate, cfg.max_alignment_sec,
                plugin_latency_samples=latency_for_alignment,
                case_id=case_id, mode=mode,
                warnings=file_warnings,
                disable_pulse=args.disable_pulse_detection,
                manual_pulse_threshold=args.pulse_threshold,
            )
            # Store alignment confidence in the row for report
            align_confidence = align_meta.get("alignment_confidence", "Unknown")
            align_red_flag = align_meta.get("sync_red_flag", False)
            alignment_rows.append(align_meta)

            # Align telemetry timeline to the reference WAV
            if not telem_df.empty:
                telem_df = align_telemetry_df(
                    telem_df, align_meta["final_offset_samples"], cfg.sample_rate
                )

            ref_sig, proc_sig = trim_to_common_length(reference, aligned)
            if ref_sig.size < int(cfg.min_duration_sec * cfg.sample_rate):
                print(f"[skip] {processed_path.name}: aligned duration too short")
                continue

            # Build annotation masks if available
            frame_count_est = 1 + ref_sig.size // cfg.hop_length
            times_est = librosa.frames_to_time(
                np.arange(frame_count_est), sr=cfg.sample_rate, hop_length=cfg.hop_length
            )
            ann_masks = annotations_to_masks(annotations, times_est)

            summary, frame_df, bands_df, aux = compute_metrics(
                ref_sig, proc_sig, cfg, cfg.sample_rate,
                noise_mask_override=ann_masks["noise_mask"],
                tail_mask_override=ann_masks["tail_mask"],
                warnings=file_warnings,
            )

            # EDC
            edc_metrics, edc_curves = compute_edc_metrics(
                ref_sig, proc_sig, aux["tail_mask"], aux["times"], cfg.sample_rate, cfg
            )

            # HPSS
            hpss_metrics, hpss_data = compute_hpss_metrics(aux["ref_mag"], aux["proc_mag"])

            # Dulling
            dulling_metrics = compute_dulling_metrics(
                aux["ref_mag"], aux["proc_mag"], aux["freqs"],
                aux["active_mask"], cfg.sample_rate,
            )

            summary.update(edc_metrics)
            summary.update(hpss_metrics)
            summary.update(dulling_metrics)

            # Dulling protection score (used by hiss/shoegaze profiles)
            summary["dulling_protection_score"] = compute_dulling_protection_score(
                summary.get("dulling_index", 0.0)
            )

            # Preserve legacy score before profile override
            legacy_score = summary.get("overall_expression_score", float("nan"))
            summary["legacy_overall_expression_score"] = legacy_score

            critical_tail_missing = (
                args.score_profile in ("tail", "shoegaze")
                and int(summary.get("num_tail_frames", 0) or 0) < 6
            )
            if critical_tail_missing:
                file_warnings.add(
                    "CRITICAL_TAIL_METRIC_MISSING",
                    (
                        f"{args.score_profile} profile requires >=6 tail frames; "
                        "overall_expression_score marked incomplete."
                    ),
                    "severe",
                )

            # Profile-weighted score before penalties. Tail-critical profiles must
            # not silently renormalize around missing tail metrics.
            weighted_before = (
                float("nan") if critical_tail_missing
                else compute_weighted_score(summary, score_profile)
            )
            summary["weighted_overall_score_before_penalty"] = weighted_before

            # Profile-specific penalties → dict result
            penalty_result = apply_profile_penalties(weighted_before, summary, args.score_profile)
            summary["weighted_overall_score"] = penalty_result["weighted_overall_score"]
            summary["penalty_total"] = penalty_result["penalty_total"]
            summary["penalty_codes"] = penalty_result["penalty_codes"]
            summary["penalty_text"] = penalty_result["penalty_text"]
            summary["score_profile"] = args.score_profile
            summary["score_status"] = (
                "incomplete_critical_tail_metric" if critical_tail_missing
                else ("ok" if not math.isnan(penalty_result["weighted_overall_score"]) else "nan")
            )
            # Keep overall_expression_score as the authoritative final score
            summary["overall_expression_score"] = penalty_result["weighted_overall_score"]

            # Telemetry correlation metrics (optional)
            if not telem_df.empty:
                telem_metrics = compute_telemetry_metrics(telem_df, warnings=file_warnings)
                summary.update(telem_metrics)

            # Print severe warnings
            file_warnings.print_severe(prefix=f"  [{processed_path.name}] ")

            row: Dict = {
                "group_name": group_dir.name,
                "reference_file": reference_path.name,
                "processed_file": processed_path.name,
                "duration_sec": ref_sig.size / cfg.sample_rate,
                "alignment_confidence": align_confidence,
                "sync_red_flag": align_red_flag,
                "pulse_threshold_used": align_meta.get("pulse_threshold_used"),
                "pulse_confidence": align_meta.get("pulse_confidence", "none"),
                "pulse_warning": align_meta.get("pulse_warning", ""),
                "pulse_offset_samples": align_meta.get("pulse_offset_samples"),
                "sync_drift_index_samples": align_meta.get("sync_drift_index_samples"),
            }
            row.update(summary)

            stem = safe_name(f"{group_dir.name}__{processed_path.stem}")

            # Per-file CSVs
            frame_df.to_csv(metrics_dir / f"{stem}_frames.csv", index=False)
            if not bands_df.empty:
                bands_df.to_csv(metrics_dir / f"{stem}_resonance_bands.csv", index=False)

            # Plots
            plot_comparison(
                ref_sig, proc_sig, frame_df, aux,
                plots_dir / f"{stem}.png",
                cfg.sample_rate, cfg,
                title=f"{group_dir.name}: {processed_path.name}",
            )
            plot_spectrogram_comparison(
                aux["ref_mag"], aux["proc_mag"], aux["times"], aux["freqs"],
                plots_dir / f"{stem}_spectrogram.png", cfg,
                title=f"{group_dir.name}: {processed_path.name}",
            )
            plot_diff_spectrogram(
                aux["ref_mag"], aux["proc_mag"], aux["times"], aux["freqs"],
                plots_dir / f"{stem}_diff.png", cfg,
                title=f"{group_dir.name}: {processed_path.name}",
            )
            plot_edc(edc_curves, plots_dir / f"{stem}_edc.png", cfg,
                     title=f"{group_dir.name}: {processed_path.name}")
            plot_hpss(hpss_data, aux["freqs"], plots_dir / f"{stem}_hpss.png", cfg,
                      title=f"{group_dir.name}: {processed_path.name}")
            plot_dulling(
                frame_df, dulling_metrics, aux["ref_mag"], aux["proc_mag"], aux["freqs"],
                cfg.sample_rate, plots_dir / f"{stem}_dulling.png", cfg,
                title=f"{group_dir.name}: {processed_path.name}",
            )

            # NPZ — must run before to_row_fields() so NPZ warnings are captured
            save_npz(
                npz_dir / f"{stem}.npz", aux,
                mode=args.npz_mode,
                dtype_str=args.npz_dtype,
                max_frames=args.max_npz_frames,
                warnings=file_warnings,
            )

            # Snapshot warnings after all per-file operations (including NPZ)
            row.update(file_warnings.to_row_fields())
            summary_rows.append(row)
            group_rows.append(row)

            # Telemetry overlay plot (only when telemetry loaded)
            if not telem_df.empty:
                plot_telemetry_overlay(
                    telem_df, frame_df,
                    plots_dir / f"{stem}_telemetry.png",
                    cfg,
                    title=f"{group_dir.name}: {processed_path.name}",
                )
                group_telemetry_stems.add(processed_path.stem)

        # Group-level outputs
        group_df = pd.DataFrame(group_rows)
        if not group_df.empty:
            summary_text = summarize_group(group_dir.name, group_df)
            (summaries_dir / f"{safe_name(group_dir.name)}.txt").write_text(
                summary_text + "\n", encoding="utf-8"
            )
            print(summary_text)
            print()

            scorecard = build_scorecard(group_rows, warnings=group_warnings)
            scorecard_path = output_root / f"{safe_name(group_dir.name)}_scorecard.csv"
            scorecard.to_csv(scorecard_path, index=False)
            print(f"  Scorecard → {scorecard_path.name}")

            report_path = output_root / f"{safe_name(group_dir.name)}_report.md"
            generate_report(
                group_dir.name, scorecard, group_rows, plots_dir, report_path,
                telemetry_stems=group_telemetry_stems,
                settings=report_settings,
                group_warnings=group_warnings,
            )
            print(f"  Report   → {report_path.name}")

    if not summary_rows:
        raise RuntimeError("No processed files were evaluated successfully.")

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["group_name", "processed_file"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_root / "summary.csv", index=False)
    print(f"\nWrote summary to {output_root / 'summary.csv'}")

    # Alignment report
    if alignment_rows:
        align_df = pd.DataFrame(alignment_rows)
        align_path = output_root / "alignment_report.csv"
        align_df.to_csv(align_path, index=False)
        print(f"Wrote alignment report to {align_path.name}")


if __name__ == "__main__":
    main()
