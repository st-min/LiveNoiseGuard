#!/usr/bin/env python3
"""
Optional Essentia descriptor extraction for tone-damage / dulling analysis.

Complements run_expression_eval.py but is NOT required for the main pipeline.
The main pipeline has its own dulling index and spectral centroid computation
using librosa. This script provides an independent cross-check using Essentia's
spectral descriptors.

Install Essentia before running:
    pip install essentia
    # Apple Silicon / arm64:
    pip install essentia-tensorflow   # includes essentia core

Usage:
    python evaluation/extract_essentia_descriptors.py \\
        --input-root evaluation/round_01/renders \\
        --output evaluation/round_01/results/essentia_descriptors.csv

Integration:
    The output CSV can be merged into the scorecard manually or by a later
    pipeline pass. run_expression_eval.py does not read or require this file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Essentia availability check — fail early with a helpful message
# ---------------------------------------------------------------------------

def _require_essentia():
    try:
        import essentia  # noqa: F401
        import essentia.standard  # noqa: F401
    except ImportError:
        print(
            "\n[error] Essentia is not installed.\n"
            "\nInstall it with:\n"
            "    pip install essentia\n"
            "\nOn Apple Silicon (arm64) the PyPI wheel may not be available.\n"
            "Use the TensorFlow variant instead:\n"
            "    pip install essentia-tensorflow\n"
            "\nThis script is OPTIONAL — the main pipeline (run_expression_eval.py)\n"
            "does not require Essentia and will continue to work without it.\n",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Essentia spectral descriptors from renders for dulling / "
            "tone-damage cross-check. Essentia must be installed separately. "
            "This script is optional and does not affect run_expression_eval.py."
        )
    )
    parser.add_argument(
        "--input-root", type=Path, required=True,
        help=(
            "Root folder containing case subfolders with WAV files. "
            "Expected layout: <input-root>/<case_id>/<mode>.wav"
        ),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("evaluation/round_01/results/essentia_descriptors.csv"),
        help="Destination CSV for extracted descriptors.",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=44100,
        help="Sample rate for Essentia MonoLoader (default 44100).",
    )
    parser.add_argument(
        "--frame-size", type=int, default=2048,
        help="FFT frame size in samples (default 2048).",
    )
    parser.add_argument(
        "--hop-size", type=int, default=1024,
        help="Hop size in samples (default 1024).",
    )
    parser.add_argument(
        "--reference-hints", type=str,
        default="reference,original,orig,input,clean,dry,ref",
        help="Comma-separated filename substrings that identify reference files (skipped).",
    )
    parser.add_argument(
        "--skip-inharmonicity", action="store_true",
        help="Skip the inharmonicity pipeline (faster; no pitch detection).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_wav_files(
    input_root: Path, reference_hints: List[str]
) -> List[Dict]:
    """
    Walk input_root / case_id / mode.wav structure.
    Returns list of dicts with keys: path, case_id, mode, is_reference.
    """
    entries: List[Dict] = []
    for case_dir in sorted(input_root.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        for wav in sorted(case_dir.glob("*.wav")):
            stem_lower = wav.stem.lower()
            is_ref = any(hint in stem_lower for hint in reference_hints)
            entries.append({
                "path": wav,
                "case_id": case_id,
                "mode": wav.stem,
                "is_reference": is_ref,
            })
    return entries


# ---------------------------------------------------------------------------
# Descriptor extraction
# ---------------------------------------------------------------------------

def _safe_mean(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def _safe_std(values: List[float]) -> Optional[float]:
    return float(np.std(values)) if len(values) >= 2 else None


def extract_descriptors(
    path: Path,
    sr: int,
    frame_size: int,
    hop_size: int,
    skip_inharmonicity: bool,
) -> Dict:
    """
    Extract frame-averaged spectral descriptors from one WAV file.

    Returns a dict with descriptor columns and a descriptor_status string
    that records which optional descriptors were available.
    """
    import essentia.standard as es

    row: Dict = {}
    status_parts: List[str] = []

    # ── Load audio ────────────────────────────────────────────────────────────
    try:
        loader = es.MonoLoader(filename=str(path), sampleRate=sr)
        audio: np.ndarray = loader()
    except Exception as exc:
        return {"descriptor_status": f"load_failed:{exc}"}

    if audio.size < frame_size:
        return {"descriptor_status": "too_short"}

    # ── Core spectral algorithms ───────────────────────────────────────────────
    window_alg = es.Windowing(type="hann", size=frame_size, zeroPadding=0)
    spectrum_alg = es.Spectrum(size=frame_size)
    # Centroid(range=sr/2) returns frequency-domain centroid in Hz
    centroid_alg = es.Centroid(range=float(sr) / 2.0)
    rolloff_alg = es.RollOff(sampleRate=sr)
    rms_alg = es.RMS()

    # SpectralComplexity — number of significant peaks; not all Essentia versions
    # expose this, so probe at startup.
    try:
        complexity_alg = es.SpectralComplexity()
        _has_complexity = True
    except Exception:
        complexity_alg = None
        _has_complexity = False

    # Loudness (Vickers) — may not be in all builds
    try:
        loudness_alg = es.Loudness()
        _has_loudness = True
    except Exception:
        loudness_alg = None
        _has_loudness = False

    # ── Optional inharmonicity pipeline ───────────────────────────────────────
    _has_inharmonicity = False
    if not skip_inharmonicity:
        try:
            pitch_alg = es.PitchYinFFT(frameSize=frame_size, sampleRate=sr)
            peaks_alg = es.SpectralPeaks(sampleRate=sr, magnitudeThreshold=1e-5)
            harm_alg = es.HarmonicPeaks()
            inharmonicity_alg = es.Inharmonicity()
            _has_inharmonicity = True
        except Exception:
            pass

    # ── Frame loop ────────────────────────────────────────────────────────────
    centroids_hz: List[float] = []
    rolloffs_hz: List[float] = []
    complexities: List[float] = []
    rms_vals: List[float] = []
    loudness_vals: List[float] = []
    brightness_vals: List[float] = []   # HF energy ratio above 2 kHz
    inharmonicities: List[float] = []

    # Precompute frequency axis for HF brightness ratio
    n_bins = frame_size // 2 + 1
    freq_axis = np.linspace(0.0, float(sr) / 2.0, n_bins, dtype=np.float32)
    hf_bin = int(np.searchsorted(freq_axis, 2000.0))  # 2 kHz boundary

    frame_gen = es.FrameGenerator(
        audio, frameSize=frame_size, hopSize=hop_size, startFromZero=True
    )
    for frame in frame_gen:
        windowed = window_alg(frame)
        spectrum = spectrum_alg(windowed)

        centroids_hz.append(centroid_alg(spectrum))
        rolloffs_hz.append(rolloff_alg(spectrum))
        rms_vals.append(rms_alg(frame))

        if _has_complexity and complexity_alg is not None:
            complexities.append(complexity_alg(spectrum))

        if _has_loudness and loudness_alg is not None:
            try:
                loudness_vals.append(loudness_alg(frame))
            except Exception:
                pass

        # Brightness: HF energy ratio (above 2 kHz / total)
        spec_sq = spectrum ** 2
        tot = float(np.sum(spec_sq))
        hf = float(np.sum(spec_sq[hf_bin:])) if hf_bin < len(spectrum) else 0.0
        brightness_vals.append(hf / (tot + 1e-12))

        # Inharmonicity (only when pitch confidence is high)
        if _has_inharmonicity:
            try:
                pitch, confidence = pitch_alg(spectrum)
                if confidence > 0.70 and 50.0 < pitch < 4000.0:
                    freqs_p, mags_p = peaks_alg(spectrum)
                    if len(freqs_p) >= 2:
                        h_freqs, h_mags = harm_alg(freqs_p, mags_p, pitch)
                        if len(h_freqs) >= 2:
                            inh = inharmonicity_alg(h_freqs, h_mags)
                            inharmonicities.append(float(inh))
            except Exception:
                pass

    # ── RMS loudness in dBFS ───────────────────────────────────────────────────
    rms_mean = _safe_mean(rms_vals)
    loudness_rms_dbfs: Optional[float] = (
        20.0 * np.log10(max(rms_mean, 1e-9)) if rms_mean is not None else None
    )

    # ── Assemble status string ─────────────────────────────────────────────────
    status_parts.append("ok")
    if not _has_complexity:
        status_parts.append("no_complexity")
    if not _has_loudness:
        status_parts.append("no_vickers_loudness")
    if not _has_inharmonicity:
        status_parts.append("no_inharmonicity")
    elif not inharmonicities:
        status_parts.append("inharmonicity_pitch_missing")

    row.update({
        "spectral_centroid_mean":     _safe_mean(centroids_hz),
        "spectral_centroid_std":      _safe_std(centroids_hz),
        "spectral_rolloff_mean":      _safe_mean(rolloffs_hz),
        "spectral_rolloff_std":       _safe_std(rolloffs_hz),
        "spectral_complexity_mean":   _safe_mean(complexities),
        "inharmonicity_mean":         _safe_mean(inharmonicities),
        "inharmonicity_std":          _safe_std(inharmonicities),
        "brightness_mean":            _safe_mean(brightness_vals),
        "brightness_std":             _safe_std(brightness_vals),
        "loudness_mean":              _safe_mean(loudness_vals) if loudness_vals else None,
        "loudness_rms_dbfs":          loudness_rms_dbfs,
        "descriptor_status":          "|".join(status_parts),
    })
    return row


# ---------------------------------------------------------------------------
# CSV output helpers
# ---------------------------------------------------------------------------

SCHEMA_COLUMNS = [
    "case_id", "mode", "is_reference", "file_path",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_rolloff_mean", "spectral_rolloff_std",
    "spectral_complexity_mean",
    "inharmonicity_mean", "inharmonicity_std",
    "brightness_mean", "brightness_std",
    "loudness_mean", "loudness_rms_dbfs",
    "descriptor_status",
]


def _fmt_val(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def write_csv(rows: List[Dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(SCHEMA_COLUMNS) + "\n")
        for row in rows:
            fh.write(",".join(_fmt_val(row.get(col)) for col in SCHEMA_COLUMNS) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Fail immediately with a helpful message if Essentia is missing
    _require_essentia()

    # Probe for numpy (should always be available alongside Essentia)
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("[error] numpy is required.", file=sys.stderr)
        sys.exit(1)

    input_root = args.input_root.resolve()
    if not input_root.exists():
        print(f"[error] input-root does not exist: {input_root}", file=sys.stderr)
        sys.exit(1)

    reference_hints = [h.strip() for h in args.reference_hints.split(",") if h.strip()]
    entries = discover_wav_files(input_root, reference_hints)

    if not entries:
        print(f"[warn] No WAV files found under {input_root}", file=sys.stderr)
        sys.exit(0)

    print(f"Found {len(entries)} WAV files across "
          f"{len({e['case_id'] for e in entries})} case(s).")
    if args.skip_inharmonicity:
        print("[info] Inharmonicity extraction skipped (--skip-inharmonicity).")

    output_rows: List[Dict] = []

    for entry in entries:
        path: Path = entry["path"]
        label = f"{entry['case_id']}/{entry['mode']}"
        print(f"  Extracting: {label} ({'reference' if entry['is_reference'] else 'processed'})")

        descriptors = extract_descriptors(
            path,
            sr=args.sample_rate,
            frame_size=args.frame_size,
            hop_size=args.hop_size,
            skip_inharmonicity=args.skip_inharmonicity,
        )

        row: Dict = {
            "case_id":      entry["case_id"],
            "mode":         entry["mode"],
            "is_reference": int(entry["is_reference"]),
            "file_path":    str(path.relative_to(input_root) if path.is_relative_to(input_root) else path),
        }
        row.update(descriptors)
        output_rows.append(row)

        status = descriptors.get("descriptor_status", "?")
        centroid = descriptors.get("spectral_centroid_mean")
        centroid_str = f"{centroid:.0f} Hz" if centroid is not None else "n/a"
        print(f"    centroid={centroid_str}  status={status}")

    write_csv(output_rows, args.output)
    print(f"\nWrote {len(output_rows)} rows → {args.output}")


if __name__ == "__main__":
    main()
