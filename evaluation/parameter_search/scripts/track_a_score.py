#!/usr/bin/env python3
"""Track A continuous expression-preservation score and listening targets.

Adds reportable continuous targets to the 480-row wet sweep joined CSV.
No runtime code is touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


JOINED_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined.csv")
TARGETS_DEFAULT = Path("evaluation/parameter_search/reports/track_a_listening_targets.md")
SCORE_REPORT_DEFAULT = Path("evaluation/parameter_search/reports/track_a_score_summary.md")
LISTENING_DEFAULT = Path("evaluation/parameter_search/configs/track_a_listening_notes.csv")
DULLING_WORST_CASE = 1500.0


def _num(s: pd.Series, default: float = np.nan) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    if not np.isnan(default):
        out = out.fillna(default)
    return out


def recover_resonance_score(df: pd.DataFrame) -> pd.Series:
    if "summary_resonance_band_preservation_score" in df.columns:
        return _num(df["summary_resonance_band_preservation_score"])

    values: list[float] = []
    for _, row in df.iterrows():
        summary_file = Path(str(row.get("summary_file", "")))
        processed = str(row.get("summary_processed_file", row.get("render_name", "")))
        score = np.nan
        if summary_file.exists():
            try:
                s = pd.read_csv(summary_file)
                if "resonance_band_preservation_score" in s.columns:
                    m = s["processed_file"].astype(str) == processed
                    if m.any():
                        score = float(pd.to_numeric(s.loc[m, "resonance_band_preservation_score"], errors="coerce").iloc[0])
            except Exception:
                score = np.nan
        values.append(score)
    return pd.Series(values, index=df.index, dtype=float)


def add_scores(df: pd.DataFrame, listening: pd.DataFrame | None) -> pd.DataFrame:
    out = df.copy()
    out["resonance_band_preservation_score"] = recover_resonance_score(out)

    tail = _num(out["summary_tail_continuity_score"]).fillna(_num(out["summary_overall_expression_score"], 0.0)) / 100.0
    harm = _num(out["summary_harmonic_energy_retention_score"], 0.0) / 100.0
    trans = _num(out["summary_transient_retention_score"], 0.0) / 100.0
    res = _num(out["resonance_band_preservation_score"]).fillna(harm * 100.0) / 100.0
    dull = (_num(out["summary_dulling_index"], 0.0).clip(lower=0.0, upper=DULLING_WORST_CASE) / DULLING_WORST_CASE)

    out["ep_base"] = (
        0.30 * tail
        + 0.25 * harm
        + 0.20 * trans
        + 0.15 * res
        + 0.10 * (1.0 - dull)
    ).clip(0.0, 1.0)

    out["listening_score_0_5"] = np.nan
    if listening is not None and not listening.empty:
        notes = listening[["candidate_id", "listening_score_0_5"]].copy()
        notes["listening_score_0_5"] = _num(notes["listening_score_0_5"])
        out = out.merge(notes, on="candidate_id", how="left", suffixes=("", "_note"))
        out["listening_score_0_5"] = out["listening_score_0_5_note"].combine_first(out["listening_score_0_5"])
        out = out.drop(columns=["listening_score_0_5_note"])

    adjustment = 0.05 * (out["listening_score_0_5"] / 5.0 - 0.5)
    out["listening_adjustment"] = adjustment.fillna(0.0)
    out["ep_corrected"] = (out["ep_base"] + out["listening_adjustment"]).clip(0.0, 1.0)

    out["nr_db"] = _num(out["net_suppression_db"])
    out["nr_db_source"] = "net_suppression_db"
    missing_nr = out["nr_db"].isna()
    if missing_nr.any():
        out.loc[missing_nr, "nr_db"] = 0.0
        out.loc[missing_nr, "nr_db_source"] = "missing_net_suppression_filled_0"

    out["actual_wet_mix"] = _num(out["telemetry_actual_wet_mix_mean"])
    out["requested_actual_wet_abs_error"] = (out["actual_wet_mix"] - _num(out["wet_mix"])).abs()
    out["wet_at_lower_grid_boundary"] = np.isclose(_num(out["wet_mix"]), _num(out["wet_mix"]).min())
    out["wet_at_upper_grid_boundary"] = np.isclose(_num(out["wet_mix"]), _num(out["wet_mix"]).max())
    return out


def emit_listening_targets(df: pd.DataFrame, path: Path, cap: int = 16) -> pd.DataFrame:
    scored = df.copy()
    nr = _num(scored["nr_db"], 0.0)
    std = float(nr.std(ddof=0))
    z = (nr - float(nr.mean())) / (std if std > 1.0e-9 else 1.0)
    scored["_boundary_score"] = scored["ep_base"] * (1.0 - z)

    selected_parts = []
    for _, g in scored.groupby(["case_id", "mode"], sort=False):
        ranked = g.sort_values("_boundary_score", ascending=False).reset_index(drop=True)
        idxs = {0, min(2, len(ranked) - 1), len(ranked) - 1}
        selected_parts.append(ranked.iloc[sorted(idxs)])
    candidates = pd.concat(selected_parts, ignore_index=True)

    # Prefer rows closest to actual decision boundaries while spreading across mode/source.
    candidates["_distance_from_median"] = (candidates["_boundary_score"] - candidates["_boundary_score"].median()).abs()
    targets = (
        candidates.sort_values(["_distance_from_median", "mode", "case_id"])
        .drop_duplicates("candidate_id")
        .head(cap)
        .copy()
    )

    display_cols = [
        "candidate_id", "case_id", "source_role", "mode", "wet_mix", "actual_wet_mix",
        "ep_base", "nr_db", "summary_score_profile", "summary_score_status",
        "summary_tail_continuity_score", "summary_harmonic_energy_retention_score",
        "summary_transient_retention_score", "resonance_band_preservation_score",
        "summary_dulling_index",
    ]
    lines = [
        "# Track A — Boundary Listening Targets",
        "",
        "These 16 candidates were selected after the first `ep_base` pass. Fill a sidecar CSV with columns `candidate_id,listening_score_0_5,notes`, then rerun `track_a_score.py --listening <csv>` to refresh `ep_corrected`.",
        "",
        targets[display_cols].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Empty Sidecar Template",
        "",
        "```csv",
        "candidate_id,listening_score_0_5,notes",
    ]
    for cid in targets["candidate_id"]:
        lines.append(f"{cid},,")
    lines += ["```", ""]
    path.write_text("\n".join(lines))
    return targets


def write_score_report(df: pd.DataFrame, targets: pd.DataFrame, path: Path) -> None:
    mismatch = df[df["requested_actual_wet_abs_error"] >= 0.02]
    rows = []
    for mode, g in df.groupby("mode"):
        rows.append({
            "mode": mode,
            "rows": len(g),
            "ep_base_mean": g["ep_base"].mean(),
            "ep_base_min": g["ep_base"].min(),
            "ep_base_max": g["ep_base"].max(),
            "nr_db_mean": g["nr_db"].mean(),
            "wet_mismatch_rows": int((g["requested_actual_wet_abs_error"] >= 0.02).sum()),
        })
    lines = [
        "# Track A — Score Summary",
        "",
        f"- Rows scored: `{len(df)}`",
        f"- Listening notes applied: `{int(df['listening_score_0_5'].notna().sum())}`",
        f"- Requested/actual wet mismatch rows (`abs(error) >= 0.02`): `{len(mismatch)}`",
        f"- `nr_db` rows filled with 0 because `net_suppression_db` was missing: `{int((df['nr_db_source'] != 'net_suppression_db').sum())}`",
        "- `resonance_band_preservation_score` was recovered from evaluator summary CSV files because `ingest_sweep_results.py` does not currently include it in joined output.",
        "",
        "## By Mode",
        "",
        pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Boundary Listening Target Count",
        "",
        f"`{len(targets)}` candidates written to `{TARGETS_DEFAULT}`.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=JOINED_DEFAULT)
    parser.add_argument("--listening", type=Path, default=None)
    parser.add_argument("--targets-output", type=Path, default=TARGETS_DEFAULT)
    parser.add_argument("--score-report", type=Path, default=SCORE_REPORT_DEFAULT)
    args = parser.parse_args()

    df = pd.read_csv(args.joined)
    listening_path = args.listening or (LISTENING_DEFAULT if LISTENING_DEFAULT.exists() else None)
    listening = pd.read_csv(listening_path) if listening_path and Path(listening_path).exists() else None
    scored = add_scores(df, listening)
    scored.to_csv(args.joined, index=False)
    targets = emit_listening_targets(scored, args.targets_output)
    write_score_report(scored, targets, args.score_report)
    print(f"[track_a_score] wrote scores into {args.joined}")
    print(f"[track_a_score] wrote listening targets to {args.targets_output}")
    print(f"[track_a_score] rows={len(scored)} ep_corrected_nonnull={int(scored['ep_corrected'].notna().sum())}")


if __name__ == "__main__":
    main()
