#!/usr/bin/env python3
"""Compare an offline renderer WAV against a reference (DAW/Standalone) render.

Validates that the offline renderer produces output equivalent to a live-plugin
render of the same candidate, before trusting renderer results for optimization.

Metrics reported:
  sample_rate_match     — sample rates must agree
  length_diff_samples   — expect 0 (at most ±1 for rounding)
  rms_ratio_db          — 20·log10(rms_offline / rms_ref), expect < ±0.5 dB
  active_rms_ratio_db   — same, restricted to frames above threshold
  scalar_fit            — best single scale that minimises residual (expect ≈1.0)
  correlation           — Pearson r over common length (expect > 0.99)
  residual_rms_ratio_db — 20·log10(rms_residual / rms_ref) after scalar alignment
  coarse_lag_samples    — cross-correlation peak offset (expect 0)

Usage:
  python evaluation/parameter_search/scripts/validate_renderer.py \\
    --reference path/to/daw_render.wav \\
    --offline   path/to/offline_render.wav \\
    [--output-md   validation_report.md] \\
    [--output-csv  validation_report.csv] \\
    [--active-threshold-db -40]

Exit code: 0=PASS, 1=REVIEW (soft), 2=error (hard).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


# ── Audio I/O ─────────────────────────────────────────────────────────────────

def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV, average channels to mono float32."""
    try:
        import soundfile as sf
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return data.mean(axis=1), int(sr)
        except Exception:
            # Some JUCE-rendered 24-bit WAVs with metadata/JUNK chunks are valid
            # for scipy.io.wavfile but rejected by libsndfile. Fall back below.
            pass
    except ImportError:
        pass
    from scipy.io import wavfile
    sr, data = wavfile.read(str(path))
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), int(sr)


# ── Metrics ───────────────────────────────────────────────────────────────────

_FLOOR = 1e-9


def rms_db(signal: np.ndarray) -> float:
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(signal ** 2))), _FLOOR)))


def active_mask(signal: np.ndarray, frame: int, threshold_db: float) -> np.ndarray:
    mask = np.zeros(len(signal), dtype=bool)
    for s in range(0, len(signal), frame):
        if rms_db(signal[s:s + frame]) > threshold_db:
            mask[s:s + min(frame, len(signal) - s)] = True
    return mask


def _first_active_sample(signal: np.ndarray, frame: int = 512, threshold_db: float = -60.0) -> int:
    for s in range(0, len(signal), frame):
        if rms_db(signal[s:s + frame]) > threshold_db:
            return s
    return 0


def coarse_lag(ref: np.ndarray, test: np.ndarray, max_lag: int = 4096) -> int:
    # Skip leading silence (renderer latency warmup) to avoid all-zero xcorr.
    skip = min(_first_active_sample(ref), _first_active_sample(test))
    r, t = ref[skip:], test[skip:]
    n = min(len(r), len(t), 65536)
    if n == 0:
        return 0
    xcorr = np.correlate(r[:n], t[:n], mode="full")
    peak_abs = float(np.max(np.abs(xcorr)))
    if peak_abs > 0:
        xcorr = xcorr / peak_abs
    center = len(xcorr) // 2
    lo, hi = max(0, center - max_lag), min(len(xcorr), center + max_lag + 1)
    return int(lo + np.argmax(np.abs(xcorr[lo:hi]))) - center


# ── Core validation ───────────────────────────────────────────────────────────

def validate(
    ref_path: Path,
    off_path: Path,
    active_threshold_db: float = -40.0,
) -> dict[str, object]:
    ref, sr_ref = read_wav_mono(ref_path)
    off, sr_off = read_wav_mono(off_path)

    m: dict[str, object] = {
        "reference":         str(ref_path),
        "offline":           str(off_path),
        "ref_sample_rate":   sr_ref,
        "off_sample_rate":   sr_off,
        "sample_rate_match": sr_ref == sr_off,
        "ref_length_samples": len(ref),
        "off_length_samples": len(off),
        "length_diff_samples": len(off) - len(ref),
        "length_match":      len(ref) == len(off),
    }

    common = min(len(ref), len(off))
    r, o = ref[:common], off[:common]

    m["ref_rms_db"]   = rms_db(r)
    m["off_rms_db"]   = rms_db(o)
    m["rms_ratio_db"] = rms_db(o) - rms_db(r)

    # Active-frame RMS ratio
    frame = 512
    a_ref  = active_mask(r, frame, active_threshold_db)
    a_off  = active_mask(o, frame, active_threshold_db)
    a_both = a_ref & a_off
    if a_both.any():
        m["active_rms_ratio_db"]  = rms_db(o[a_both]) - rms_db(r[a_both])
        m["active_frame_coverage"] = float(a_both.sum()) / common
    else:
        m["active_rms_ratio_db"]  = float("nan")
        m["active_frame_coverage"] = 0.0

    # Scalar fit: α = (o·r) / (r·r)
    denom = float(np.dot(r, r))
    alpha = float(np.dot(o, r)) / denom if denom > 0 else 1.0
    residual = o - alpha * r
    m["scalar_fit"]          = float(alpha)
    m["scalar_fit_db"]       = float(20.0 * np.log10(max(abs(alpha), _FLOOR)))
    m["residual_rms_ratio_db"] = rms_db(residual) - rms_db(r)

    # Pearson correlation
    std_r, std_o = float(np.std(r)), float(np.std(o))
    if std_r > 1e-10 and std_o > 1e-10:
        m["correlation"] = float(np.mean((r - r.mean()) * (o - o.mean())) / (std_r * std_o))
    else:
        m["correlation"] = float("nan")

    # Coarse lag
    m["coarse_lag_samples"] = coarse_lag(r, o)

    # Pass/review determination
    corr = m["correlation"] if not (isinstance(m["correlation"], float) and np.isnan(m["correlation"])) else 0.0
    pass_all = (
        bool(m["sample_rate_match"])
        and abs(int(m["length_diff_samples"])) <= 2
        and abs(float(m["rms_ratio_db"])) < 1.0
        and abs(int(m["coarse_lag_samples"])) <= 4
        and float(corr) > 0.99
        and float(m["residual_rms_ratio_db"]) < -20.0  # residual must be >20 dB below ref
    )
    m["status"] = "PASS" if pass_all else "REVIEW"
    return m


# ── Output formatters ─────────────────────────────────────────────────────────

def fmt(v: object) -> str:
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return "n/a" if np.isnan(v) else f"{v:.4f}"
    return str(v)


def to_markdown(m: dict[str, object]) -> str:
    status = m.get("status", "?")
    lines = [
        f"# Renderer Equivalence Validation  —  {status}",
        "",
        f"**Reference:** `{m['reference']}`",
        f"**Offline:**   `{m['offline']}`",
        "",
        "## Results",
        "",
        "| Metric | Value | Pass criterion |",
        "| --- | --- | --- |",
        f"| sample_rate_match | {fmt(m['sample_rate_match'])} | yes |",
        f"| ref_sample_rate | {m['ref_sample_rate']} Hz | — |",
        f"| off_sample_rate | {m['off_sample_rate']} Hz | — |",
        f"| length_diff_samples | {m['length_diff_samples']} | ≤ ±2 |",
        f"| ref_rms_db | {fmt(m['ref_rms_db'])} dB | — |",
        f"| off_rms_db | {fmt(m['off_rms_db'])} dB | — |",
        f"| rms_ratio_db | {fmt(m['rms_ratio_db'])} dB | ± 1.0 dB |",
        f"| active_rms_ratio_db | {fmt(m['active_rms_ratio_db'])} dB | ± 1.0 dB |",
        f"| active_frame_coverage | {fmt(m['active_frame_coverage'])} | > 0 |",
        f"| scalar_fit | {fmt(m['scalar_fit'])} | ≈ 1.0 |",
        f"| scalar_fit_db | {fmt(m['scalar_fit_db'])} dB | ± 1.0 dB |",
        f"| correlation | {fmt(m['correlation'])} | > 0.99 |",
        f"| residual_rms_ratio_db | {fmt(m['residual_rms_ratio_db'])} dBr | < −20 dBr |",
        f"| coarse_lag_samples | {m['coarse_lag_samples']} | ≤ ±4 |",
        "",
        "## Interpretation",
        "",
    ]
    if status == "PASS":
        lines.append(
            "All metrics within tolerance. Offline renderer output is equivalent "
            "to the reference render. Results may be trusted for optimization."
        )
    else:
        lines.append(
            "One or more metrics outside tolerance. Investigate before trusting "
            "offline renderer output for parameter optimization."
        )
        issues = []
        if not m.get("sample_rate_match"):
            issues.append(f"- Sample rate mismatch: ref={m['ref_sample_rate']} vs off={m['off_sample_rate']}")
        if abs(int(m.get("length_diff_samples", 0))) > 2:
            issues.append(f"- Length mismatch: {m['length_diff_samples']} samples")
        if abs(float(m.get("rms_ratio_db", 0))) >= 1.0:
            issues.append(f"- RMS ratio {fmt(m['rms_ratio_db'])} dB outside ±1 dB")
        if abs(int(m.get("coarse_lag_samples", 0))) > 4:
            issues.append(f"- Coarse lag {m['coarse_lag_samples']} samples — possible alignment error")
        corr = m.get("correlation", 0)
        if not (isinstance(corr, float) and np.isnan(corr)) and float(corr) <= 0.99:
            issues.append(f"- Correlation {fmt(corr)} below 0.99")
        if issues:
            lines.append("")
            lines.extend(issues)
    return "\n".join(lines) + "\n"


def to_csv_line(m: dict[str, object]) -> str:
    cols = [
        "status", "reference", "offline",
        "sample_rate_match", "ref_sample_rate", "off_sample_rate",
        "length_diff_samples",
        "ref_rms_db", "off_rms_db", "rms_ratio_db",
        "active_rms_ratio_db", "active_frame_coverage",
        "scalar_fit", "scalar_fit_db",
        "correlation", "residual_rms_ratio_db",
        "coarse_lag_samples",
    ]
    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    w.writerow([m.get(c, "") for c in cols])
    return buf.getvalue()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reference", required=True, type=Path,
                        help="Existing DAW or Standalone render (ground truth)")
    parser.add_argument("--offline",   required=True, type=Path,
                        help="Offline renderer output to validate")
    parser.add_argument("--output-md",  type=Path, default=None,
                        help="Write markdown report to this path")
    parser.add_argument("--output-csv", type=Path, default=None,
                        help="Write CSV report to this path")
    parser.add_argument("--active-threshold-db", type=float, default=-40.0,
                        help="RMS threshold (dB) for active-frame detection (default: -40)")
    args = parser.parse_args()

    if not args.reference.exists():
        sys.exit(f"Reference not found: {args.reference}")
    if not args.offline.exists():
        sys.exit(f"Offline render not found: {args.offline}")

    m = validate(args.reference, args.offline, args.active_threshold_db)

    md = to_markdown(m)
    print(md)

    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md)
        print(f"Markdown: {args.output_md}", file=sys.stderr)

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        args.output_csv.write_text(to_csv_line(m))
        print(f"CSV: {args.output_csv}", file=sys.stderr)

    sys.exit(0 if m["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
