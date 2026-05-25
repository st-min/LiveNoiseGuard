#!/usr/bin/env python3
"""
Generate controlled synthetic WAV files for sanity-testing the evaluation pipeline.

These files exercise specific evaluation scenarios before real studio experiments:
  alignment / sync pulse detection
  tail continuity
  transient preservation
  hiss suppression
  hum suppression
  harmonic-wall / dense texture

Output structure:
  <output-root>/
    <case_id>/
      reference.wav
      bypass.wav
      <mode>.wav
      ...
    manifest.json

Usage:
  python evaluation/generate_eval_sanity_set.py
  python evaluation/generate_eval_sanity_set.py --output-root evaluation/sanity_sources

To run the evaluation pipeline over the generated set:
  python evaluation/run_expression_eval.py \\
    --input-root evaluation/sanity_sources \\
    --output-root evaluation/sanity_output \\
    --recursive
"""

from __future__ import annotations

import argparse
import json
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic sanity-test WAVs for the AmpReturnNoiseFix evaluation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("evaluation/sanity_sources"),
        help="Destination folder (default: evaluation/sanity_sources).",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=44100,
        help="Output sample rate in Hz (default: 44100).",
    )
    parser.add_argument(
        "--bit-depth", type=str, default="PCM_24",
        choices=["PCM_16", "PCM_24", "FLOAT"],
        help="WAV sample format (default: PCM_24).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Signal primitives
# ---------------------------------------------------------------------------

def _t(duration: float, sr: int) -> np.ndarray:
    return np.linspace(0.0, duration, int(duration * sr), endpoint=False, dtype=np.float64)


def _norm(sig: np.ndarray, peak: float = 0.88) -> np.ndarray:
    m = np.max(np.abs(sig))
    return (sig / m * peak).astype(np.float32) if m > 1e-9 else sig.astype(np.float32)


def _sine(freq: float, t: np.ndarray, phase: float = 0.0) -> np.ndarray:
    return np.sin(2.0 * np.pi * freq * t + phase)


def _exp_env(t: np.ndarray, decay_rate: float, onset: float = 0.0) -> np.ndarray:
    env = np.zeros_like(t)
    idx = t >= onset
    env[idx] = np.exp(-decay_rate * (t[idx] - onset))
    return env


def _ramp_env(t: np.ndarray, rise_sec: float, fall_start: float, fall_sec: float) -> np.ndarray:
    """Simple trapezoid: linear rise, flat, linear fall."""
    env = np.zeros_like(t)
    rise_mask = (t >= 0) & (t < rise_sec)
    flat_mask = (t >= rise_sec) & (t < fall_start)
    fall_end = fall_start + fall_sec
    fall_mask = (t >= fall_start) & (t < fall_end)
    env[rise_mask] = t[rise_mask] / rise_sec
    env[flat_mask] = 1.0
    env[fall_mask] = 1.0 - (t[fall_mask] - fall_start) / fall_sec
    return env


def _bandpass_noise(rng: np.random.Generator, n: int, sr: int,
                    low_hz: float, high_hz: float, amp: float) -> np.ndarray:
    """White noise band-limited by FFT zeroing — offline / non-RT."""
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec[(freqs < low_hz) | (freqs > high_hz)] = 0.0
    return (np.fft.irfft(spec, n) * amp).astype(np.float64)


def _notch_filter(sig: np.ndarray, sr: int, notch_hz: float, width_hz: float = 2.0) -> np.ndarray:
    """Simulate hum notch by zeroing a narrow FFT band — offline only."""
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    mask = np.abs(freqs - notch_hz) < width_hz
    spec[mask] *= 0.02  # -34 dB suppression
    return np.fft.irfft(spec, len(sig))


def _hf_reduce(sig: np.ndarray, sr: int, above_hz: float, reduction_db: float) -> np.ndarray:
    """Attenuate energy above above_hz by reduction_db — offline only."""
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    gain = 10.0 ** (-abs(reduction_db) / 20.0)
    spec[freqs > above_hz] *= gain
    return np.fft.irfft(spec, len(sig))


# ---------------------------------------------------------------------------
# Case generators
# Each returns: Dict[mode_stem -> np.ndarray], metadata dict
# ---------------------------------------------------------------------------

def _case_impulse_sync_test(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Alignment / sync pulse detection test.
    reference: sync pulse at sample 4, silence, click at t=1.0s
    bypass: identical (perfect reference baseline)
    tailsafe: 3-sample delayed copy (tests 3-sample alignment recovery)
    """
    duration = 2.5
    n = int(duration * sr)
    ref = np.zeros(n, dtype=np.float32)

    # Sync pulse: 3 samples wide at sample 4
    sync_sample = 4
    ref[sync_sample: sync_sample + 3] = np.array([0.90, 0.70, 0.40], dtype=np.float32)

    # Isolated click at t=1.0s
    click_sample = sr
    ref[click_sample] = 0.70
    ref[click_sample + 1] = -0.35

    # Very low noise floor
    ref += rng.standard_normal(n).astype(np.float32) * 0.0008

    bypass = ref.copy()

    # tailsafe: 3-sample delay — evaluator should recover alignment
    tailsafe = np.zeros(n, dtype=np.float32)
    delay = 3
    tailsafe[delay:] = ref[: n - delay]

    files = {"reference": ref, "bypass": bypass, "tailsafe": tailsafe}
    meta = {
        "case_id": "impulse_sync_test",
        "intended_test": "alignment recovery, sync pulse detection",
        "expected_mode": "bypass",
        "sync_pulse_sample": sync_sample,
        "notes": (
            "Sync pulse at sample 4 (3 samples wide, peak 0.90). "
            "tailsafe delayed by 3 samples to exercise alignment. "
            "bypass is identical to reference — expression score should be near-perfect."
        ),
    }
    return files, meta


def _case_sine_tail(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Tail continuity test.
    reference: harmonic tone attack + long exponential tail
    tailsafe: tail preserved (0.97 gain)
    balanced: mild tail reduction (0.70 gain in tail region, -3 dB)
    """
    duration = 4.0
    t = _t(duration, sr)
    attack_end = 0.6  # seconds

    # Harmonic partials: A3 = 220 Hz
    tone = (
        0.60 * _sine(220.0, t)
        + 0.30 * _sine(440.0, t)
        + 0.15 * _sine(660.0, t)
        + 0.08 * _sine(880.0, t)
        + 0.04 * _sine(1100.0, t)
    )

    # Amplitude envelope: short rise, flat attack, long decay
    attack_mask = t < attack_end
    decay_mask = t >= attack_end
    env = np.zeros_like(t)
    env[attack_mask] = _ramp_env(t[attack_mask], 0.02, 0.10, 0.50)[: attack_mask.sum()]
    env[decay_mask] = _exp_env(t[decay_mask], 1.8, onset=float(t[decay_mask][0]))

    ref = (tone * env).astype(np.float32)
    ref += rng.standard_normal(len(t)).astype(np.float32) * 0.003

    tailsafe = ref.copy()
    # Tail region: minimal reduction
    tail_start_idx = np.searchsorted(t, attack_end)
    tailsafe[tail_start_idx:] *= 0.97

    balanced = ref.copy()
    # Balanced: moderate tail reduction
    balanced[tail_start_idx:] *= 0.70

    files = {"reference": ref, "tailsafe": tailsafe, "balanced": balanced}
    meta = {
        "case_id": "sine_tail",
        "intended_test": "tail energy retention, tail continuity, EDC shape",
        "expected_mode": "tailsafe",
        "sync_pulse_sample": None,
        "notes": (
            "A3 harmonic tone with exponential decay tail starting at t=0.6s. "
            "tailsafe preserves 97% of tail energy. "
            "balanced reduces tail by ~30% (-3 dB). "
            "tailsafe should score higher on tail_energy_retention_score."
        ),
    }
    return files, meta


def _case_hiss_plus_tonal(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Hiss suppression test.
    reference: tonal partials + broadband HF hiss
    hisssafe: HF noise reduced -18 dB above 3 kHz, tonal preserved
    bypass: identical to reference
    """
    duration = 3.5
    t = _t(duration, sr)
    n = len(t)

    # Tonal content: guitar-like open chord approximation
    tonal = (
        0.50 * _sine(196.0, t)        # G3
        + 0.40 * _sine(247.0, t)      # B3
        + 0.35 * _sine(330.0, t)      # E4
        + 0.25 * _sine(392.0, t)      # G4
        + 0.18 * _sine(494.0, t)      # B4
        + 0.12 * _sine(659.0, t)      # E5
        + 0.06 * _sine(1320.0, t)     # E6 air
    )
    # Slow amplitude swell
    env = _ramp_env(t, 0.08, 0.3, 3.0)
    tonal *= env

    # Broadband HF hiss: 3 kHz–16 kHz band
    hiss = _bandpass_noise(rng, n, sr, 3000.0, 16000.0, 0.14)

    ref = (tonal + hiss).astype(np.float32)
    bypass = ref.copy()

    hisssafe_sig = (tonal + _hf_reduce(hiss, sr, 3000.0, 18.0)).astype(np.float32)

    files = {"reference": ref, "bypass": bypass, "hisssafe": hisssafe_sig}
    meta = {
        "case_id": "hiss_plus_tonal",
        "intended_test": "hiss suppression, harmonic retention, dulling index",
        "expected_mode": "hisssafe",
        "sync_pulse_sample": None,
        "notes": (
            "Open-G-like tonal partials + HF band noise (3–16 kHz). "
            "hisssafe reduces HF noise by 18 dB above 3 kHz. "
            "bypass is identical to reference. "
            "hisssafe should show higher noise_reduction_score without dulling the tonal content."
        ),
    }
    return files, meta


def _case_hum_plus_guitar_body(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Hum suppression test.
    reference: guitar-body harmonics + 60 Hz / 120 Hz / 180 Hz hum
    humsafe: hum notched out, body harmonics preserved
    bypass: identical to reference
    """
    duration = 3.5
    t = _t(duration, sr)
    n = len(t)

    # Guitar body: A2 = 110 Hz with harmonics
    body = (
        0.55 * _sine(110.0, t)
        + 0.35 * _sine(220.0, t)
        + 0.22 * _sine(330.0, t)
        + 0.15 * _sine(440.0, t)
        + 0.10 * _sine(550.0, t)
        + 0.06 * _sine(660.0, t)
        + 0.04 * _sine(770.0, t)
    )
    body *= _ramp_env(t, 0.05, 0.20, 3.0)

    # 60 Hz mains hum + 2nd and 3rd harmonics (North American 60 Hz)
    hum = (
        0.18 * _sine(60.0, t)
        + 0.09 * _sine(120.0, t)
        + 0.05 * _sine(180.0, t)
    )
    # Low-frequency rumble
    hum += _bandpass_noise(rng, n, sr, 10.0, 80.0, 0.04)

    ref = (body + hum).astype(np.float32)
    bypass = ref.copy()

    # Notch hum components
    humsafe_sig = body.copy()
    for freq in (60.0, 120.0, 180.0):
        humsafe_sig = _notch_filter(humsafe_sig, sr, freq, width_hz=1.5)
    humsafe_sig += _bandpass_noise(rng, n, sr, 10.0, 80.0, 0.008)  # residual rumble
    humsafe_sig = humsafe_sig.astype(np.float32)

    files = {"reference": ref, "bypass": bypass, "humsafe": humsafe_sig}
    meta = {
        "case_id": "hum_plus_guitar_body",
        "intended_test": "hum suppression, low-end body preservation, resonance-band retention",
        "expected_mode": "humsafe",
        "sync_pulse_sample": None,
        "notes": (
            "A2 guitar-body harmonics (110–770 Hz) plus 60/120/180 Hz mains hum. "
            "humsafe notches 60/120/180 Hz, preserves guitar harmonics. "
            "resonance_band_preservation_score should stay high for humsafe vs bypass."
        ),
    }
    return files, meta


def _case_harmonic_wall(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Dense harmonic-wall / shoegaze-like test.
    reference: 20+ partials with slight detuning and slow beating
    tailsafe: reference preserved with very light processing
    balanced: mild spectral reduction (-2 dB uniform)
    """
    duration = 4.5
    t = _t(duration, sr)

    # Root: E1 = 41.2 Hz, build a wall of harmonics up to ~4 kHz
    root = 41.2
    partials: List[np.ndarray] = []
    for k in range(1, 28):
        freq = root * k
        if freq > 4200.0:
            break
        # Slight random detuning for beating / wall effect
        detune = rng.uniform(-0.25, 0.25)  # cents
        actual_freq = freq * (2.0 ** (detune / 1200.0))
        # Amplitude roll-off
        amp = 0.55 / (k ** 0.65)
        # Slow tremolo on each partial
        tremolo_rate = rng.uniform(0.3, 1.2)
        tremolo = 1.0 + 0.08 * np.sin(2.0 * np.pi * tremolo_rate * t)
        partials.append(amp * tremolo * _sine(actual_freq, t))

    wall = np.sum(partials, axis=0) if partials else np.zeros_like(t)
    # Envelope: slow swell in and out
    env = _ramp_env(t, 0.5, 3.5, 0.8)
    wall *= env

    # Add low-level broadband fuzz texture
    fuzz = _bandpass_noise(rng, len(t), sr, 200.0, 8000.0, 0.06)
    ref = (wall + fuzz).astype(np.float32)

    tailsafe = ref.copy()  # essentially preserve everything
    # Minimal processing: very slight uniform attenuation
    tailsafe *= 0.98

    balanced = (wall * 0.85 + fuzz * 0.40).astype(np.float32)  # moderate reduction

    files = {"reference": ref, "tailsafe": tailsafe, "balanced": balanced}
    meta = {
        "case_id": "harmonic_wall",
        "intended_test": (
            "harmonic continuity, resonance-band preservation, "
            "HPSS harmonic retention, dulling index under dense spectrum"
        ),
        "expected_mode": "tailsafe",
        "sync_pulse_sample": None,
        "notes": (
            "E1-rooted harmonic wall (up to ~28 partials, each with slight detuning "
            "for slow beating). Simulates shoegaze / fuzz-like layered texture. "
            "tailsafe preserves all harmonics (98%). "
            "balanced reduces wall by 15% and fuzz by 60%. "
            "HPSS harmonic_continuity_score should favour tailsafe strongly."
        ),
    }
    return files, meta


def _case_transient_rich(sr: int, rng: np.random.Generator) -> Tuple[Dict, Dict]:
    """
    Transient preservation test.
    reference: 7 repeated attack-decay events at ~0.55s intervals
    tailsafe: transients preserved, very slight noise floor reduction
    balanced: transients mostly preserved, small amplitude reduction
    """
    duration = 4.5
    t = _t(duration, sr)
    n = len(t)
    ref = np.zeros(n, dtype=np.float64)

    onset_times = [0.15, 0.70, 1.25, 1.80, 2.35, 2.90, 3.45]
    decay_rate = 5.5   # fast decay
    attack_hz = 180.0  # body-like percussive tone

    for onset in onset_times:
        if onset >= duration:
            break
        env = _exp_env(t, decay_rate, onset=onset)
        # Slight random pitch and timbre variation per hit
        freq = attack_hz * rng.uniform(0.98, 1.02)
        harmonic = (
            0.70 * _sine(freq, t)
            + 0.30 * _sine(freq * 2, t)
            + 0.12 * _sine(freq * 3, t)
        )
        click = np.zeros(n, dtype=np.float64)
        click_idx = int(onset * sr)
        if click_idx < n:
            # Sub-ms click to make onset sharp
            click[click_idx: click_idx + 4] = np.array([0.6, -0.4, 0.2, -0.05])
        ref += env * harmonic + click

    # Low-level broadband noise floor
    noise_floor = _bandpass_noise(rng, n, sr, 80.0, 18000.0, 0.025)
    ref += noise_floor
    ref = ref.astype(np.float32)

    tailsafe = ref.copy()
    # Reduce noise floor only; keep transients
    tailsafe_noise = _bandpass_noise(rng, n, sr, 80.0, 18000.0, 0.008)
    tailsafe = tailsafe - noise_floor.astype(np.float32) + tailsafe_noise.astype(np.float32)

    balanced = ref.copy()
    balanced *= 0.88  # slight uniform reduction

    files = {"reference": ref, "tailsafe": tailsafe, "balanced": balanced}
    meta = {
        "case_id": "transient_rich",
        "intended_test": "transient detection, transient retention score, onset accuracy",
        "expected_mode": "tailsafe",
        "sync_pulse_sample": None,
        "notes": (
            "7 sharp attack-decay events at ~0.55s intervals. "
            "Each event has a sub-ms click onset + 180 Hz body decay (rate 5.5 1/s). "
            "tailsafe replaces noise floor only; transient peaks unchanged. "
            "balanced applies uniform 12% gain reduction. "
            "transient_retention_score should be near-perfect for tailsafe."
        ),
    }
    return files, meta


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

CASES = [
    ("impulse_sync_test",      _case_impulse_sync_test),
    ("sine_tail",              _case_sine_tail),
    ("hiss_plus_tonal",        _case_hiss_plus_tonal),
    ("hum_plus_guitar_body",   _case_hum_plus_guitar_body),
    ("harmonic_wall",          _case_harmonic_wall),
    ("transient_rich",         _case_transient_rich),
]


def write_wav(path: Path, sig: np.ndarray, sr: int, subtype: str, overwrite: bool) -> bool:
    if path.exists() and not overwrite:
        print(f"    [skip] {path.name} (already exists; use --overwrite)")
        return False
    sig = _norm(sig)
    sf.write(str(path), sig, sr, subtype=subtype)
    print(f"    [ok]   {path.name}  ({len(sig)/sr:.2f}s, peak={np.max(np.abs(sig)):.3f})")
    return True


def main() -> None:
    args = parse_args()
    output_root: Path = args.output_root.resolve()
    sr: int = args.sample_rate
    rng = np.random.default_rng(seed=42)

    print(f"Output root : {output_root}")
    print(f"Sample rate : {sr} Hz")
    print(f"Format      : {args.bit_depth}")
    print()

    manifest_entries: List[Dict] = []

    for case_id, generator in CASES:
        case_dir = output_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"[case] {case_id}")

        files, meta = generator(sr, rng)

        for mode_stem, sig in files.items():
            fname = f"{mode_stem}.wav"
            write_wav(case_dir / fname, sig, sr, args.bit_depth, args.overwrite)
            manifest_entries.append({
                "case_id":          case_id,
                "file_name":        fname,
                "mode":             mode_stem,
                "is_reference":     mode_stem == "reference",
                "intended_test":    meta["intended_test"],
                "expected_mode":    meta["expected_mode"],
                "sync_pulse_sample": meta.get("sync_pulse_sample"),
                "notes":            meta["notes"],
            })
        print()

    # Manifest
    manifest = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "generator_script": "evaluation/generate_eval_sanity_set.py",
        "sample_rate": sr,
        "bit_depth": args.bit_depth,
        "pipeline_command": (
            "python evaluation/run_expression_eval.py "
            f"--input-root {output_root} "
            "--output-root evaluation/sanity_output "
            "--recursive"
        ),
        "files": manifest_entries,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest    → {manifest_path}")
    print()
    print("Run the evaluation pipeline with:")
    print(f"  python evaluation/run_expression_eval.py \\")
    print(f"    --input-root {output_root} \\")
    print(f"    --output-root evaluation/sanity_output \\")
    print(f"    --recursive")


if __name__ == "__main__":
    main()
