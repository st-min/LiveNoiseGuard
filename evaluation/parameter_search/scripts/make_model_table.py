#!/usr/bin/env python3
"""Produce a clean ML-ready modeling table from a joined parameter-search CSV.

Input: joined CSV from ingest_sweep_results.py
Output: flat table with clearly separated sections — identifiers, parameters,
        telemetry actuals, features, objectives, guardrails, listening labels.

Does NOT train a model. Produces the table for future model development.

Usage:
  python evaluation/parameter_search/scripts/make_model_table.py \\
    --input  evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv \\
    --output evaluation/parameter_search/results/hisssafe_stage2_model_table.csv \\
    [--guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ── Column catalogs ───────────────────────────────────────────────────────────

IDENTIFIER_COLS = [
    "candidate_id", "case_id", "source_role", "mode", "round_id",
]

PARAMETER_COLS = [
    "wet_mix", "threshold_db", "release_ms", "high_band_gain_db",
]

TELEMETRY_ACTUAL_COLS = [
    "telemetry_actual_wet_mix_mean",
    "telemetry_actual_wet_mix_arg",       # offline renderer header echo
    "telemetry_actual_threshold_db_arg",
    "telemetry_actual_release_ms_arg",
    "telemetry_actual_high_band_gain_db_arg",
    "actual_wet_mix_error",
    "wet_mix_check",
]

FEATURE_COLS = [
    "telemetry_hiss_level_mean",
    "telemetry_hiss_level_alt_mean",
    "telemetry_hf_mid_flatness_mean",
    "telemetry_hf_air_flatness_mean",
    "telemetry_hf_air_to_hf_mid_energy_db_mean",
    "telemetry_v2_mean_gain_mean",
    "telemetry_v2_mean_gain_low_mean",
    "telemetry_v2_mean_gain_hf_mid_mean",
    "telemetry_v2_mean_gain_hf_air_mean",
    "telemetry_v2_floor_dominated_fraction_mean",
    "telemetry_v2_mean_floor_hf_mid_mean",
    "telemetry_v2_floor_dominated_fraction_hf_mid_mean",
    "telemetry_v2_mean_floor_hf_air_mean",
    "telemetry_v2_floor_dominated_fraction_hf_air_mean",
    "telemetry_v2_floor_win_hf_base_fraction_mean",
    "telemetry_v2_floor_win_hf_structure_fraction_mean",
    "telemetry_v2_floor_win_hf_low_zcr_fraction_mean",
    "telemetry_v2_floor_win_hf_decay_fraction_mean",
    "telemetry_v2_floor_win_hf_tonal_fraction_mean",
    "telemetry_v2_floor_win_hf_transient_fraction_mean",
    "telemetry_v2_floor_win_hf_threshold_fraction_mean",
    "telemetry_level_match_gain_mean",
    "telemetry_v2_dry_path_rms_mean",
    "telemetry_v2_wet_path_rms_mean",
    "telemetry_v2_post_mix_rms_mean",
    "telemetry_pre_levelmatch_rms_mean",
    "telemetry_post_levelmatch_rms_mean",
    "telemetry_v2_smoothed_hf_air_flatness_mean",
    "telemetry_v2_cand_a_hf_air_active_fraction_mean",
    "telemetry_v2_cand_a_hf_air_energy_ratio_blocked_fraction_mean",
    "summary_hiss_risk_rate",
    "summary_tail_risk_rate",
    "summary_transient_risk_rate",
    "summary_structure_persistence_mean",
    "summary_hiss_level_mean",
    "summary_hiss_level_alt_mean",
    "summary_hf_mid_flatness_mean",
    "summary_hf_air_flatness_mean",
    "summary_mean_v2_gain",
]

OBJECTIVE_COLS = [
    "summary_hf_hiss_active_reduction_db",
    "summary_noise_reduction_db",
    "summary_hf_hiss_reduction_db",
    "summary_hf_energy_retention",
    "summary_harmonic_energy_retention_score",
    "summary_transient_retention_score",
    "summary_tail_continuity_score",
    "summary_dulling_index",
    "summary_overall_expression_score",
    "summary_score_profile",
    "summary_score_status",
]

GUARDRAIL_COLS = [
    "data_completeness",
    "ready_for_listening",
]

LISTENING_COLS = [
    # Added when listening notes are joined; gracefully absent if not present.
    "listening_score",
    "listening_noise_reduction",
    "listening_expression",
    "listening_notes",
]


def _present(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)


def apply_guardrails(df: pd.DataFrame, guardrails: dict) -> pd.DataFrame:
    """Add 'guardrail_flags' column with comma-separated violation names."""
    flags: list[list[str]] = [[] for _ in range(len(df))]

    cost_metrics = guardrails.get("cost_metrics", [])
    guard_sources = guardrails.get("guard_sources", {})

    for guard_case, rules in guard_sources.items():
        case_mask = df.get("case_id", pd.Series("", index=df.index)) == guard_case
        if not case_mask.any():
            continue

        for rule_key, threshold in rules.items():
            if rule_key.startswith("min_"):
                col = "summary_" + rule_key[4:]
                vals = _numeric(df, col)
                violates = case_mask & (vals < threshold)
                for i in df.index[violates]:
                    flags[df.index.get_loc(i)].append(f"{rule_key}<{threshold}")
            elif rule_key.startswith("max_"):
                col = "summary_" + rule_key[4:]
                vals = _numeric(df, col)
                violates = case_mask & (vals > threshold)
                for i in df.index[violates]:
                    flags[df.index.get_loc(i)].append(f"{rule_key}>{threshold}")

    df = df.copy()
    df["guardrail_flags"] = [",".join(f) for f in flags]
    df["guardrail_pass"] = [len(f) == 0 for f in flags]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input",      required=True, type=Path,
                        help="Joined CSV from ingest_sweep_results.py")
    parser.add_argument("--output",     required=True, type=Path,
                        help="Output clean model table CSV")
    parser.add_argument("--guardrails", type=Path, default=None,
                        help="Guardrails JSON (optional; adds guardrail_flags column)")
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")

    df = pd.read_csv(args.input)

    # Apply guardrails if provided
    guardrail_data: dict = {}
    guardrail_cols = list(GUARDRAIL_COLS)
    if args.guardrails and args.guardrails.exists():
        with args.guardrails.open() as fh:
            guardrail_data = json.load(fh)
        df = apply_guardrails(df, guardrail_data)
        guardrail_cols = guardrail_cols + ["guardrail_flags", "guardrail_pass"]

    # Select and order columns
    all_sections = [
        ("identifiers", IDENTIFIER_COLS),
        ("parameters",  PARAMETER_COLS),
        ("telemetry_actuals", TELEMETRY_ACTUAL_COLS),
        ("features",    FEATURE_COLS),
        ("objectives",  OBJECTIVE_COLS),
        ("guardrails",  guardrail_cols),
        ("listening",   LISTENING_COLS),
    ]

    selected: list[str] = []
    section_report: list[str] = []
    for section_name, cols in all_sections:
        present = _present(df, cols)
        absent  = [c for c in cols if c not in df.columns]
        selected.extend(present)
        section_report.append(
            f"  {section_name}: {len(present)} present, {len(absent)} absent"
            + (f" ({', '.join(absent)})" if absent else "")
        )

    # Deduplicate, preserving order
    seen: set[str] = set()
    final_cols = [c for c in selected if not (c in seen or seen.add(c))]  # type: ignore[func-returns-value]

    out = df[final_cols].copy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"Model table: {len(out)} rows × {len(final_cols)} columns → {args.output}")
    for line in section_report:
        print(line)

    # Completeness summary
    complete = out.notna().mean()
    low = complete[complete < 0.5]
    if not low.empty:
        print(f"\nColumns with >50% missing:")
        for col, frac in low.sort_values().items():
            print(f"  {col}: {frac:.0%} present")


if __name__ == "__main__":
    main()
