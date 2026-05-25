#!/usr/bin/env python3
"""Summarize frame-level recommender routing from offline renderer telemetry."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MODE_NAMES = {
    0: "Bypass",
    1: "PegBaseline",
    2: "HumSafe",
    3: "HissSafe",
    4: "TailSafe",
    5: "Balanced",
}


def modal_value(series: pd.Series) -> int:
    counts = series.value_counts(dropna=True)
    if counts.empty:
        return 0
    return int(counts.index[0])


def mode_rate(df: pd.DataFrame, mode: int) -> float:
    if len(df) == 0:
        return 0.0
    return float((df["recommended_mode"] == mode).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", required=True, type=Path,
                        help="Joined sweep CSV containing telemetry_file paths.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output routing summary CSV.")
    parser.add_argument("--eval-root", type=Path, default=Path("."),
                        help="Project root for resolving relative telemetry paths.")
    parser.add_argument("--warmup-sec", type=float, default=0.25,
                        help="Ignore frames before this time in each telemetry file.")
    args = parser.parse_args()

    eval_root = args.eval_root.resolve()
    joined = pd.read_csv(args.joined)
    rows: list[dict[str, object]] = []

    for _, row in joined.iterrows():
        telemetry_file = eval_root / str(row["telemetry_file"])
        telemetry = pd.read_csv(telemetry_file, comment="#")
        if "time_sec" in telemetry.columns:
            telemetry = telemetry[telemetry["time_sec"] >= args.warmup_sec]

        modal_mode = modal_value(telemetry["recommended_mode"])
        modal_reasons = modal_value(telemetry["over_clean_reasons"])

        rows.append({
            "candidate_id": row["candidate_id"],
            "case_id": row["case_id"],
            "source_role": row.get("source_role", ""),
            "candidate_mode": row["mode"],
            "modal_rec_mode": MODE_NAMES.get(modal_mode, str(modal_mode)),
            "frames": int(len(telemetry)),
            "rec_confidence_mean": float(telemetry["recommendation_confidence"].mean()),
            "rec_bypass_rate": mode_rate(telemetry, 0),
            "rec_pegbaseline_rate": mode_rate(telemetry, 1),
            "rec_humsafe_rate": mode_rate(telemetry, 2),
            "rec_hisssafe_rate": mode_rate(telemetry, 3),
            "rec_tailsafe_rate": mode_rate(telemetry, 4),
            "rec_balanced_rate": mode_rate(telemetry, 5),
            "rec_hum_risk_rate": float(telemetry["rec_hum_risk"].mean()),
            "rec_hiss_risk_rate": float(telemetry["rec_hiss_risk"].mean()),
            "rec_tail_risk_rate": float(telemetry["rec_tail_risk"].mean()),
            "rec_transient_risk_rate": float(telemetry["rec_transient_risk"].mean()),
            "rec_resonance_risk_rate": float(telemetry["rec_resonance_risk"].mean()),
            "do_not_overclean_rate": float(telemetry["do_not_overclean"].mean()),
            "over_clean_reasons_modal": modal_reasons,
        })

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} rows to {args.output}")
    print(out["modal_rec_mode"].value_counts().to_string())


if __name__ == "__main__":
    main()
