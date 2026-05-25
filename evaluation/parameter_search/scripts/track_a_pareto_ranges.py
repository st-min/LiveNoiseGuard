#!/usr/bin/env python3
"""Track A Pareto-derived wetMix suggestion ranges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


JOINED_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined.csv")
RF_METRICS_DEFAULT = Path("evaluation/parameter_search/reports/track_a_rf_surrogate/metrics.csv")
OUT_DEFAULT = Path("evaluation/parameter_search/reports/track_a_suggestion_range_comparison.md")

SOURCE_FEATURES = [
    "telemetry_hum_ratio_mean",
    "telemetry_hiss_level_mean",
    "telemetry_hiss_level_alt_mean",
    "telemetry_transient_density_mean",
    "telemetry_tail_energy_ratio_mean",
    "telemetry_resonance_band_energy_mean",
    "telemetry_spectral_flatness_mean",
    "telemetry_decay_slope_mean",
    "telemetry_hf_air_to_hf_mid_energy_db_mean",
    "telemetry_structure_persistence_mean",
    "telemetry_zero_crossing_rate_mean",
]
NUM_FEATURES = SOURCE_FEATURES + ["actual_wet_mix"]
CAT_FEATURES = ["mode"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGETS = ["ep_corrected", "nr_db"]
MODES = ["tailsafe", "balanced", "hisssafe", "humsafe"]

HAND_RANGES = {
    "tailsafe": (0.40, 0.75, 0.70),   # 0.70 - 0.25 * tailScore, neutral source reference
    "balanced": (0.50, 0.78, 0.58),  # 0.58 + 0.20 * wetT, low-hiss reference
    "hisssafe": (0.50, 0.88, 0.58),  # 0.58 + 0.30 * wetT, low-hiss reference
    "humsafe": (0.55, 0.85, 0.55),   # 0.55 + 0.30 * humT, low-hum reference
}


def make_model() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            ("mode", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=3,
        random_state=0,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def pareto_front(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    arr = points.sort_values(["ep_pred", "nr_pred"], ascending=[False, False]).reset_index(drop=True)
    for i, row in arr.iterrows():
        dominated = (
            (arr["ep_pred"] >= row["ep_pred"]) &
            (arr["nr_pred"] >= row["nr_pred"]) &
            ((arr["ep_pred"] > row["ep_pred"]) | (arr["nr_pred"] > row["nr_pred"]))
        ).any()
        if not dominated:
            rows.append(row)
    return pd.DataFrame(rows).sort_values("actual_wet_mix")


def norm01(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo <= 1.0e-9:
        return pd.Series(np.ones(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=JOINED_DEFAULT)
    parser.add_argument("--rf-metrics", type=Path, default=RF_METRICS_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    df = pd.read_csv(args.joined)
    for c in NUM_FEATURES + TARGETS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    models = {}
    for target in TARGETS:
        valid = df[target].notna() & df[NUM_FEATURES].notna().all(axis=1)
        model = make_model()
        model.fit(df.loc[valid, FEATURES], df.loc[valid, target])
        models[target] = model

    source_proto = df.copy()
    for col in SOURCE_FEATURES:
        source_proto[col] = df[col].median()
    base = source_proto.iloc[[0]].copy()

    rows = []
    grid_rows = []
    wet_grid = np.round(np.arange(0.45, 0.9201, 0.02), 4)
    for mode in MODES:
        g = pd.concat([base] * len(wet_grid), ignore_index=True)
        g["mode"] = mode
        g["actual_wet_mix"] = wet_grid
        g["ep_pred"] = models["ep_corrected"].predict(g[FEATURES])
        g["nr_pred"] = models["nr_db"].predict(g[FEATURES])
        front = pareto_front(g[["actual_wet_mix", "mode", "ep_pred", "nr_pred"]])
        front["ep_norm"] = norm01(front["ep_pred"])
        front["nr_norm"] = norm01(front["nr_pred"].clip(lower=0.0))
        front["knee_score"] = front["ep_norm"] * front["nr_norm"]
        knee = front.sort_values(["knee_score", "ep_pred"], ascending=[False, False]).iloc[0]
        max_ep = float(front["ep_pred"].max())
        eligible = front[front["ep_pred"] >= 0.90 * max_ep]
        lo, hi, hand_sug = HAND_RANGES[mode]
        learned_lo = float(eligible["actual_wet_mix"].min())
        learned_hi = float(eligible["actual_wet_mix"].max())
        learned_sug = float(knee["actual_wet_mix"])
        rows.append({
            "mode": mode,
            "hand_suggested_wet": hand_sug,
            "learned_suggested_wet": learned_sug,
            "hand_lo_hi": f"{lo:.2f}-{hi:.2f}",
            "learned_lo_hi": f"{learned_lo:.2f}-{learned_hi:.2f}",
            "delta": learned_sug - hand_sug,
            "abs_delta": abs(learned_sug - hand_sug),
            "knee_at_lower_boundary": bool(np.isclose(learned_sug, wet_grid.min())),
            "knee_at_upper_boundary": bool(np.isclose(learned_sug, wet_grid.max())),
            "front_points": len(front),
        })
        grid_rows.append(g)

    table = pd.DataFrame(rows)
    table.to_csv(args.output.with_suffix(".csv"), index=False)
    if grid_rows:
        pd.concat(grid_rows, ignore_index=True).to_csv(args.output.with_name("track_a_dense_wet_grid_predictions.csv"), index=False)

    metrics_md = ""
    if args.rf_metrics.exists():
        metrics = pd.read_csv(args.rf_metrics)
        metrics_md = "\n## RF Cross-Validation Metrics\n\n" + metrics.to_markdown(index=False, floatfmt=".4f") + "\n"

    boundary_modes = table[table["knee_at_lower_boundary"] | table["knee_at_upper_boundary"]]["mode"].tolist()
    boundary_note = (
        "No learned knee point landed on the wet-grid boundary."
        if not boundary_modes
        else "Boundary warning: learned knee point landed on the current wet-grid boundary for "
             + ", ".join(boundary_modes)
             + ". Those modes need a future expanded grid before claiming the knee as stable."
    )
    delta_count = int((table["abs_delta"] >= 0.10).sum())
    if delta_count:
        finding = f"{delta_count} of 4 modes moved by at least 0.10 wetMix from the hand neutral suggestion."
    else:
        finding = "All four learned suggestions stayed within 0.10 wetMix of the hand neutral suggestion."

    lines = [
        "# Track A — Pareto-Derived wetMix Suggestion Ranges",
        "",
        "Dense grid: `actual_wet_mix ∈ [0.45, 0.92]` step `0.02`. Predictions use median source features and mode one-hot inputs. This is analysis only and does not modify runtime suggestions.",
        "",
        table.to_markdown(index=False, floatfmt=".4f"),
        "",
        boundary_note,
        "",
        finding,
        metrics_md,
    ]
    args.output.write_text("\n".join(lines))
    print(table.to_markdown(index=False, floatfmt=".4f"))


if __name__ == "__main__":
    main()
