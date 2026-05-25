#!/usr/bin/env python3
"""Track A within-source delta surrogate diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


JOINED_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined_v2.csv")
REPORT_DEFAULT = Path("evaluation/parameter_search/reports/track_a_within_source_delta.md")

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
NUM_FEATURES = SOURCE_FEATURES + ["analysis_wet"]
CAT_FEATURES = ["mode"]
FEATURES = NUM_FEATURES + CAT_FEATURES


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


def add_delta_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["analysis_wet"] = pd.to_numeric(out["analysis_wet"], errors="coerce")
    out["ep_corrected"] = pd.to_numeric(out["ep_corrected"], errors="coerce")
    out["nr_db"] = pd.to_numeric(out["nr_db"], errors="coerce")
    out["is_min_wet_baseline"] = False
    out["ep_delta"] = np.nan
    out["nr_delta"] = np.nan

    for (_, _), idx in out.groupby(["case_id", "mode"]).groups.items():
        g = out.loc[list(idx)].copy()
        base_idx = g.sort_values(["analysis_wet", "candidate_id"]).index[0]
        out.loc[base_idx, "is_min_wet_baseline"] = True
        ep_ref = float(out.loc[base_idx, "ep_corrected"])
        nr_ref = float(out.loc[base_idx, "nr_db"])
        out.loc[g.index, "ep_delta"] = out.loc[g.index, "ep_corrected"] - ep_ref
        out.loc[g.index, "nr_delta"] = out.loc[g.index, "nr_db"] - nr_ref

    sentinel = out.get("nr_db_source", pd.Series("", index=out.index)).astype(str).str.contains("missing_net_suppression_filled_0", na=False)
    out.loc[sentinel, "nr_delta"] = np.nan
    return out


def cv_target(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    X = df[FEATURES].copy()
    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna() & X[NUM_FEATURES].notna().all(axis=1)
    Xv, yv, groups = X.loc[valid], y.loc[valid], df.loc[valid, "case_id"]

    splitter = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(splitter.split(Xv, yv, groups), start=1):
        model = make_model()
        model.fit(Xv.iloc[tr], yv.iloc[tr])
        p = model.predict(Xv.iloc[te])
        pred.loc[Xv.iloc[te].index] = p
        rows.append({
            "target": target,
            "fold": fold,
            "n_train": len(tr),
            "n_test": len(te),
            "mae": mean_absolute_error(yv.iloc[te], p),
            "r2": r2_score(yv.iloc[te], p),
        })

    pooled = pred.loc[valid]
    rows.append({
        "target": target,
        "fold": "pooled",
        "n_train": len(Xv),
        "n_test": len(Xv),
        "mae": mean_absolute_error(yv, pooled),
        "r2": r2_score(yv, pooled),
    })
    return pd.DataFrame(rows), pred


def variance_decomposition(df: pd.DataFrame, target: str, group_col: str) -> dict[str, float]:
    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna()
    y = y.loc[valid]
    groups = df.loc[valid, group_col]
    means = y.groupby(groups).transform("mean")
    total = float(y.var(ddof=0))
    between = float(means.var(ddof=0))
    within = float((y - means).var(ddof=0))
    return {
        "target": target,
        "group": group_col,
        "var_total": total,
        "var_between": between,
        "var_within": within,
        "between_within_ratio": between / within if within > 1.0e-12 else np.inf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=JOINED_DEFAULT)
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT)
    args = parser.parse_args()

    df = pd.read_csv(args.joined)
    df = add_delta_targets(df)
    df.to_csv(args.joined, index=False)

    metrics_parts = []
    for target in ["ep_delta", "nr_delta"]:
        metrics, pred = cv_target(df, target)
        metrics_parts.append(metrics)
        df[f"rf_pred_{target}"] = pred
    metrics_df = pd.concat(metrics_parts, ignore_index=True)

    per_mode_parts = []
    for mode, g in df.groupby("mode"):
        for target in ["ep_delta", "nr_delta"]:
            metrics, _ = cv_target(g.copy(), target)
            metrics.insert(0, "mode", mode)
            per_mode_parts.append(metrics)
    per_mode_df = pd.concat(per_mode_parts, ignore_index=True)

    var_rows = []
    df["case_mode"] = df["case_id"].astype(str) + "::" + df["mode"].astype(str)
    for target in ["ep_corrected", "nr_db", "ep_delta", "nr_delta"]:
        for group_col in ["case_id", "case_mode"]:
            var_rows.append(variance_decomposition(df, target, group_col))
    var_df = pd.DataFrame(var_rows)

    base_count = int(df["is_min_wet_baseline"].sum())
    ep_pooled = metrics_df[(metrics_df["target"] == "ep_delta") & (metrics_df["fold"].astype(str) == "pooled")].iloc[0]
    nr_pooled = metrics_df[(metrics_df["target"] == "nr_delta") & (metrics_df["fold"].astype(str) == "pooled")].iloc[0]
    tailsafe_ep = per_mode_df[
        (per_mode_df["mode"].astype(str) == "tailsafe")
        & (per_mode_df["target"] == "ep_delta")
        & (per_mode_df["fold"].astype(str) == "pooled")
    ].iloc[0]
    case_mode_ep = var_df[(var_df["target"] == "ep_corrected") & (var_df["group"] == "case_mode")].iloc[0]
    case_mode_nr = var_df[(var_df["target"] == "nr_db") & (var_df["group"] == "case_mode")].iloc[0]

    outcome = (
        "Delta RF recovered positive ep_delta R² after removing per-source/mode baselines."
        if float(ep_pooled["r2"]) > 0.0
        else "Delta RF still did not recover positive ep_delta R²; wet-axis effects at this grid density remain below the source-held-out noise floor."
    )
    tailsafe_gate = (
        "TailSafe-specific ep_delta R² is positive, so the TailSafe lower-wet extension gate is open."
        if float(tailsafe_ep["r2"]) > 0.0
        else "TailSafe-specific ep_delta R² is not positive, so the TailSafe lower-wet extension should be deferred."
    )

    block = f"""### Track A Within-Source Delta Diagnostic

Refitting the Track A surrogate on within-source/mode deltas changed the target from absolute expression score to `ep_delta = ep_corrected - ep_ref(case_id, mode)` at the minimum actual wet setting. Under source-held-out GroupKFold, `ep_delta` reached pooled MAE `{float(ep_pooled['mae']):.4f}` and R² `{float(ep_pooled['r2']):.3f}`; `nr_delta` reached MAE `{float(nr_pooled['mae']):.4f}` and R² `{float(nr_pooled['r2']):.3f}`.

Variance decomposition confirmed that source/mode identity dominates the absolute target: for `ep_corrected`, between-case/mode variance was `{case_mode_ep['between_within_ratio']:.2f}×` within-wet variance; for `nr_db`, the ratio was `{case_mode_nr['between_within_ratio']:.2f}×`. {outcome} TailSafe-specific `ep_delta` reached pooled R² `{float(tailsafe_ep['r2']):.3f}`; {tailsafe_gate}"""

    lines = [
        "# Track A — Within-Source Delta Diagnostic",
        "",
        f"- Input: `{args.joined}`",
        f"- Baseline rows flagged: `{base_count}` (`is_min_wet_baseline=true`)",
        "- Baseline rows remain in the dataset with zero deltas.",
        "",
        "## GroupKFold Metrics",
        "",
        metrics_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Per-Mode GroupKFold Metrics",
        "",
        per_mode_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Variance Decomposition",
        "",
        var_df.to_markdown(index=False, floatfmt=".8f"),
        "",
        "## Report Block",
        "",
        block,
        "",
    ]
    args.report.write_text("\n".join(lines))
    print(block)


if __name__ == "__main__":
    main()
