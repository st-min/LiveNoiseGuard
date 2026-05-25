#!/usr/bin/env python3
"""Join parameter-search candidate config, evaluator summaries, telemetry, and notes.

This script is intentionally simple: one output row per candidate. It does not optimize or
learn; it only prepares a flat table for review and Pareto reporting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SUMMARY_COLUMNS = [
    "processed_file",
    "noise_reduction_db",
    "hf_hiss_reduction_db",
    "hf_hiss_active_reduction_db",
    "hf_energy_retention",
    "dulling_index",
    "harmonic_energy_retention_score",
    "transient_retention_score",
    "tail_continuity_score",
    "overall_expression_score",
    "score_profile",
    "score_status",
    "hiss_risk_rate",
    "tail_risk_rate",
    "transient_risk_rate",
    "structure_persistence_mean",
    "hiss_level_mean",
    "hiss_level_alt_mean",
    "hf_mid_flatness_mean",
    "hf_air_flatness_mean",
    "mean_v2_gain",
]

TELEMETRY_COLUMNS = [
    "actual_wet_mix",
    "recommended_mode",
    "recommendation_confidence",
    "do_not_overclean",
    "over_clean_reasons",
    "rec_hum_risk",
    "rec_hiss_risk",
    "rec_tail_risk",
    "rec_transient_risk",
    "rec_resonance_risk",
    "v2_mean_gain",
    "v2_mean_gain_low",
    "v2_mean_gain_hf_mid",
    "v2_mean_gain_hf_air",
    "v2_floor_dominated_fraction",
    "v2_mean_floor_hf_mid",
    "v2_floor_dominated_fraction_hf_mid",
    "v2_mean_floor_hf_air",
    "v2_floor_dominated_fraction_hf_air",
    "v2_floor_win_hf_base_fraction",
    "v2_floor_win_hf_structure_fraction",
    "v2_floor_win_hf_low_zcr_fraction",
    "v2_floor_win_hf_decay_fraction",
    "v2_floor_win_hf_tonal_fraction",
    "v2_floor_win_hf_transient_fraction",
    "v2_floor_win_hf_threshold_fraction",
    "v2_mean_mmse_gain_hf_mid",
    "v2_mean_mmse_gain_hf_air",
    "v2_mean_signal_presence_hf_mid",
    "v2_mean_signal_presence_hf_air",
    "v2_mean_xi_hf_mid",
    "v2_mean_xi_hf_air",
    "v2_mean_gamma_hf_mid",
    "v2_mean_gamma_hf_air",
    "v2_mean_floor_gap_hf_mid",
    "v2_mean_floor_gap_hf_air",
    "level_match_gain",
    "hum_ratio",
    "hiss_level",
    "hiss_level_alt",
    "transient_density",
    "tail_energy_ratio",
    "resonance_band_energy",
    "spectral_flatness",
    "flatness_delta",
    "zero_crossing_rate",
    "decay_slope",
    "tail_score",
    "structure_persistence",
    "hf_mid_flatness",
    "hf_air_flatness",
    "hf_air_to_hf_mid_energy_db",
    "v2_dry_path_rms",
    "v2_wet_path_rms",
    "v2_post_mix_rms",
    # Offline renderer only (EvaluationTelemetryLogger does not emit these)
    "level_match_ref_rms",
    "pre_levelmatch_rms",
    "post_levelmatch_rms",
    "v2_smoothed_hf_air_flatness",
    "v2_cand_a_hf_air_active_fraction",
    "v2_cand_a_hf_air_energy_ratio_blocked_fraction",
    "v2_cand_b_hf_air_energy_ratio_blocked_fraction",
    "v2_hf_upward_slew_limited_fraction",
    "v2_event_aware_penalty_fraction",
]

# Header comment keys echoed by offline_renderer.cpp (prefixed with "# key: value").
# These recover the intended parameter values without joining the candidate CSV.
TELEMETRY_HEADER_PARAM_KEYS = [
    "actual_wet_mix_arg",
    "actual_threshold_db_arg",
    "actual_release_ms_arg",
    "actual_high_band_gain_db_arg",
]


def warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def read_csv_if_exists(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, **kwargs)


def safe_mean(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns or df.empty:
        return float("nan")
    values = pd.to_numeric(df[column], errors="coerce")
    return float(values.mean()) if values.notna().any() else float("nan")


def parse_telemetry_header(path: Path) -> dict[str, str]:
    """Parse '# key: value' comment lines from the telemetry CSV header."""
    meta: dict[str, str] = {}
    try:
        with path.open() as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                stripped = line.lstrip("# ").rstrip()
                if ": " in stripped:
                    k, _, v = stripped.partition(": ")
                    meta[k.strip()] = v.strip()
    except OSError:
        pass
    return meta


def telemetry_candidates(root: Path, case_id: str, render_name: str, mode: str) -> Iterable[Path]:
    stem = Path(render_name).stem
    yield root / case_id / f"{stem}.csv"
    yield root / case_id / f"{mode}.csv"


def load_telemetry_summary(root: Path, case_id: str, render_name: str, mode: str) -> dict[str, float | str]:
    for path in telemetry_candidates(root, case_id, render_name, mode):
        df = read_csv_if_exists(path, comment="#")
        if df is None:
            continue
        if "time_sec" in df.columns:
            df = df[pd.to_numeric(df["time_sec"], errors="coerce") > 1.0]
        if "v2_dry_path_rms" in df.columns:
            active = df[pd.to_numeric(df["v2_dry_path_rms"], errors="coerce") > 0.001]
            if not active.empty:
                df = active
        out: dict[str, float | str] = {"telemetry_file": str(path)}
        for column in TELEMETRY_COLUMNS:
            # Columns present in offline renderer but absent in EvaluationTelemetryLogger
            # produce NaN gracefully via safe_mean.
            out[f"telemetry_{column}_mean"] = safe_mean(df, column)
        # Echo param args from offline renderer header (may be absent for live telemetry)
        header = parse_telemetry_header(path)
        for key in TELEMETRY_HEADER_PARAM_KEYS:
            val = header.get(key, "")
            out[f"telemetry_{key}"] = val
        return out
    return {"telemetry_file": ""}


def match_summary_row(df: pd.DataFrame, case_id: str, render_name: str) -> pd.DataFrame:
    processed = df["processed_file"].astype(str) if "processed_file" in df.columns else pd.Series([], dtype=str)
    match = df[processed == render_name]
    if match.empty:
        stem = Path(render_name).stem
        match = df[processed == f"{stem}.wav"]
    if "group_name" in df.columns:
        match = match[match["group_name"].astype(str) == case_id]
    return match


def load_summary_row(results_root: Path, case_id: str, render_name: str) -> dict[str, object]:
    summary_paths = [
        results_root / case_id / "summary.csv",
        results_root / "summary.csv",
    ]

    saw_summary = False
    last_path = summary_paths[0]
    for path in summary_paths:
        df = read_csv_if_exists(path)
        if df is None:
            continue
        saw_summary = True
        last_path = path
        match = match_summary_row(df, case_id, render_name)
        if match.empty:
            continue

        row = match.iloc[0]
        out: dict[str, object] = {"summary_file": str(path), "summary_match_status": "ok"}
        for column in SUMMARY_COLUMNS:
            if column in row.index:
                out[f"summary_{column}"] = row[column]
        return out

    if not saw_summary:
        return {"summary_file": "", "summary_match_status": "missing_summary"}

    return {"summary_file": str(last_path), "summary_match_status": "missing_render_row"}


def compute_wet_mix_check(wet_mix_val: object, actual_mean: float, tolerance: float = 0.02) -> str:
    raw = str(wet_mix_val).strip().lower()
    if raw == "hold":
        return "hold"
    intended = pd.to_numeric(pd.Series([wet_mix_val]), errors="coerce").iloc[0]
    if pd.isna(intended):
        return "unparseable"
    if pd.isna(actual_mean):
        return "missing"
    if abs(actual_mean - float(intended)) <= tolerance:
        return "ok"
    return "mismatch"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--telemetry-root", required=True, type=Path)
    parser.add_argument("--listening-notes", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wet-mix-tolerance", type=float, default=0.02)
    args = parser.parse_args()

    candidates = pd.read_csv(args.config)
    rows = []
    missing_count = 0

    for _, candidate in candidates.iterrows():
        cid = str(candidate.get("candidate_id", "<unknown>"))
        case_id = str(candidate["case_id"])
        render_name = str(candidate["render_name"])
        mode = str(candidate["mode"])

        row = candidate.to_dict()

        summary = load_summary_row(args.results_root, case_id, render_name)
        telemetry = load_telemetry_summary(args.telemetry_root, case_id, render_name, mode)

        if summary.get("summary_match_status") != "ok":
            warn(
                f"{cid} — summary: {summary.get('summary_match_status')} "
                f"(expected at {args.results_root / case_id / 'summary.csv'})"
            )
            missing_count += 1
        if telemetry.get("telemetry_file", "") == "":
            warn(f"{cid} — no telemetry found under {args.telemetry_root / case_id}/")
            missing_count += 1

        row.update(summary)
        row.update(telemetry)

        # Wet-mix engineering check
        intended_wet = candidate.get("wet_mix")
        raw_intended = str(intended_wet).strip().lower()
        actual_wet = row.get("telemetry_actual_wet_mix_mean", np.nan)
        if not isinstance(actual_wet, float):
            actual_wet = float("nan")

        if raw_intended == "hold":
            row["actual_wet_mix_error"] = np.nan
        else:
            parsed = pd.to_numeric(pd.Series([intended_wet]), errors="coerce").iloc[0]
            row["actual_wet_mix_error"] = (
                float(actual_wet - float(parsed)) if pd.notna(actual_wet) and pd.notna(parsed) else np.nan
            )

        wet_check = compute_wet_mix_check(intended_wet, actual_wet, args.wet_mix_tolerance)
        row["wet_mix_check"] = wet_check
        if wet_check == "mismatch":
            warn(
                f"{cid} — wet_mix mismatch: intended={intended_wet}, "
                f"actual={actual_wet:.3f} (tolerance ±{args.wet_mix_tolerance})"
            )

        has_summary = summary.get("summary_match_status") == "ok"
        has_telemetry = telemetry.get("telemetry_file", "") != ""
        if has_summary and has_telemetry:
            data_completeness = "complete"
        elif has_summary:
            data_completeness = "missing_telemetry"
        elif has_telemetry:
            data_completeness = "missing_summary"
        else:
            data_completeness = "missing_both"
        row["data_completeness"] = data_completeness
        row["ready_for_listening"] = data_completeness == "complete" and wet_check in ("ok", "hold")

        rows.append(row)

    if missing_count:
        print(
            f"\n{missing_count} missing-data issues found. "
            "Renders and evaluations are expected to be absent until Round 06 completes.",
            file=sys.stderr,
        )

    output = pd.DataFrame(rows)

    # Derived level-match separation metrics (computed from existing telemetry columns).
    # suppression_before_lm_db: HF reduction before level-match normalisation.
    # level_match_compensation_db: how much level-match boosted the output.
    # net_suppression_db: actual audible HF reduction after compensation.
    # hf_mid_gain_blend_db: wet/dry blend gain for the HfMid band in dB.
    def _safe_ratio_db(a, b, scale: float = 20.0) -> float:
        try:
            af, bf = float(a), float(b)
            if np.isfinite(af) and np.isfinite(bf) and af > 0 and bf > 0:
                return scale * np.log10(af / bf)
        except (TypeError, ValueError):
            pass
        return float("nan")

    records = output.to_dict("records")

    output["suppression_before_lm_db"] = [
        _safe_ratio_db(
            r.get("telemetry_v2_dry_path_rms_mean"),
            r.get("telemetry_pre_levelmatch_rms_mean"),
        )
        for r in records
    ]
    output["level_match_compensation_db"] = [
        _safe_ratio_db(r.get("telemetry_level_match_gain_mean"), 1.0)
        for r in records
    ]
    output["net_suppression_db"] = (
        output["suppression_before_lm_db"] - output["level_match_compensation_db"]
    )

    def _hf_blend_db(r) -> float:
        try:
            wet = float(r.get("telemetry_actual_wet_mix_mean", float("nan")))
            if not np.isfinite(wet):
                wet = 0.88
        except (TypeError, ValueError):
            wet = 0.88
        try:
            g = float(r.get("telemetry_v2_mean_gain_hf_mid_mean", float("nan")))
            if np.isfinite(g) and g > 0:
                blend = wet * g + (1.0 - wet)
                if blend > 0:
                    return -20.0 * np.log10(blend)
        except (TypeError, ValueError):
            pass
        return float("nan")

    output["hf_mid_gain_blend_db"] = [_hf_blend_db(r) for r in records]

    if args.listening_notes and args.listening_notes.exists():
        notes = pd.read_csv(args.listening_notes)
        if "candidate_id" in notes.columns:
            output = output.merge(notes, on="candidate_id", how="left", suffixes=("", "_listening"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output)} rows to {args.output}")


if __name__ == "__main__":
    main()
