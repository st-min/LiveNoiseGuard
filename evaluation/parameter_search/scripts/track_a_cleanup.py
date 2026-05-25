#!/usr/bin/env python3
"""Track A dataset cleanup without re-rendering.

Creates a v2 joined table by replacing HumSafe's broad net_suppression_db
sentinel with a file-level hum-band reduction metric and by adding an explicit
analysis_wet column based on the post-clamp actual wet mix.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile


INPUT_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined.csv")
OUTPUT_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined_v2.csv")
REPORT_DEFAULT = Path("evaluation/parameter_search/reports/track_a_cleanup_diff.md")
FFT_SIZE = 8192
HOP_SIZE = FFT_SIZE // 2
HUM_BAND_HZ = (45.0, 220.0)


def read_audio_mono(path: Path) -> tuple[int, np.ndarray]:
    sr, x = wavfile.read(path)
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        scale = float(np.iinfo(x.dtype).max)
        x = x.astype(np.float64) / max(scale, 1.0)
    else:
        x = x.astype(np.float64)
    return int(sr), x


def band_power(path: Path, band: tuple[float, float]) -> float:
    sr, x = read_audio_mono(path)
    if len(x) == 0:
        return float("nan")
    if len(x) < FFT_SIZE:
        x = np.pad(x, (0, FFT_SIZE - len(x)))
    win = np.hanning(FFT_SIZE)
    powers = []
    freqs = np.fft.rfftfreq(FFT_SIZE, 1.0 / sr)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not mask.any():
        return float("nan")
    for start in range(0, max(1, len(x) - FFT_SIZE + 1), HOP_SIZE):
        frame = x[start:start + FFT_SIZE]
        if len(frame) < FFT_SIZE:
            frame = np.pad(frame, (0, FFT_SIZE - len(frame)))
        spec = np.fft.rfft(frame * win)
        powers.append(float(np.mean(np.abs(spec[mask]) ** 2)))
    return float(np.mean(powers)) if powers else float("nan")


def render_paths(row: pd.Series) -> tuple[Path, Path]:
    summary_file = Path(str(row["summary_file"]))
    render_dir = summary_file.parent.parent / "renders" / str(row["case_id"])
    if not render_dir.exists():
        # summary path is .../round/results/case_id/summary.csv
        render_dir = summary_file.parents[2] / "renders" / str(row["case_id"])
    ref = render_dir / "reference.wav"
    proc = render_dir / str(row["render_name"])
    return ref, proc


def hum_line_reduction_db(row: pd.Series) -> float:
    ref, proc = render_paths(row)
    if not ref.exists() or not proc.exists():
        return float("nan")
    p_in = band_power(ref, HUM_BAND_HZ)
    p_out = band_power(proc, HUM_BAND_HZ)
    if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
        return float("nan")
    return float(10.0 * np.log10(p_in / max(p_out, 1.0e-12)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out = df.copy()
    out["analysis_wet"] = pd.to_numeric(out["telemetry_actual_wet_mix_mean"], errors="coerce")
    out["requested_wet_mix"] = pd.to_numeric(out["wet_mix"], errors="coerce")
    out["analysis_wet_changed_from_request"] = (
        (out["analysis_wet"] - out["requested_wet_mix"]).abs() >= 0.02
    )

    old_nr = pd.to_numeric(out["nr_db"], errors="coerce") if "nr_db" in out.columns else pd.to_numeric(out["net_suppression_db"], errors="coerce")
    out["nr_db_v1"] = old_nr
    out["nr_db"] = old_nr
    out["nr_db_source_v1"] = out.get("nr_db_source", pd.Series(["unknown"] * len(out), index=out.index))

    hum_mask = out["mode"].astype(str).str.lower() == "humsafe"
    hum_values = []
    for _, row in out.loc[hum_mask].iterrows():
        hum_values.append(hum_line_reduction_db(row))
    out.loc[hum_mask, "hum_line_reduction_db"] = hum_values
    out.loc[~hum_mask, "hum_line_reduction_db"] = np.nan
    out.loc[hum_mask, "nr_db"] = out.loc[hum_mask, "hum_line_reduction_db"]
    out.loc[hum_mask, "nr_db_source"] = "hum_line_reduction_db"
    out.loc[~hum_mask, "nr_db_source"] = "net_suppression_db"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    changed_nr = out[(out["nr_db"] - out["nr_db_v1"]).abs() > 1.0e-9]
    changed_wet = out[out["analysis_wet_changed_from_request"]]
    sample = out.loc[hum_mask, [
        "candidate_id", "case_id", "wet_mix", "analysis_wet", "nr_db_v1",
        "hum_line_reduction_db", "nr_db",
    ]].head(5)

    lines = [
        "# Track A — Dataset Cleanup Diff",
        "",
        "No new renders were produced. This pass only recomputes file-level metrics from existing WAV pairs and adds analysis columns.",
        "",
        "## Reproducibility",
        "",
        f"- FFT size: `{FFT_SIZE}` samples",
        f"- Window: Hann",
        f"- Hop size: `{HOP_SIZE}` samples",
        f"- Hum band: `{HUM_BAND_HZ[0]:.0f}-{HUM_BAND_HZ[1]:.0f} Hz`",
        "",
        "## Changes",
        "",
        f"- Rows whose `nr_db` changed: `{len(changed_nr)}`",
        f"- HumSafe rows with non-null `hum_line_reduction_db`: `{int(out.loc[hum_mask, 'hum_line_reduction_db'].notna().sum())}` / `{int(hum_mask.sum())}`",
        f"- Rows whose wet X-axis changed from requested wetMix: `{len(changed_wet)}`",
        "",
        "## Wet Clamp Summary",
        "",
        changed_wet.groupby(["mode", "wet_mix"])["analysis_wet"].agg(["count", "min", "max", "mean"]).reset_index().to_markdown(index=False, floatfmt=".4f") if len(changed_wet) else "No requested/actual wet mismatches.",
        "",
        "## Sample HumSafe Before/After",
        "",
        sample.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    args.report.write_text("\n".join(lines))
    print(f"[track_a_cleanup] wrote {args.output}")
    print(f"[track_a_cleanup] wrote {args.report}")
    print(f"[track_a_cleanup] nr_changed={len(changed_nr)} wet_axis_changed={len(changed_wet)}")


if __name__ == "__main__":
    main()
