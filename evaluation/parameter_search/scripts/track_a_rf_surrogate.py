#!/usr/bin/env python3
"""Track A Random Forest surrogate for wetMix parameter sweep."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


JOINED_DEFAULT = Path("evaluation/parameter_search/results/product_ml_wet_sweep_stage1_joined.csv")
REPORT_DIR_DEFAULT = Path("evaluation/parameter_search/reports/track_a_rf_surrogate")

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
CAT_FEATURES = ["mode"]
NUM_FEATURES = SOURCE_FEATURES + ["actual_wet_mix"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGETS = ["ep_corrected", "nr_db"]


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


def feature_names(model: Pipeline) -> list[str]:
    pre = model.named_steps["pre"]
    names = list(NUM_FEATURES)
    try:
        names += list(pre.named_transformers_["mode"].get_feature_names_out(CAT_FEATURES))
    except Exception:
        names += ["mode_balanced", "mode_hisssafe", "mode_humsafe", "mode_tailsafe"]
    return names


def cross_validate(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, Pipeline]:
    rows = []
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    splitter = GroupKFold(n_splits=5)
    X = df[FEATURES].copy()
    y = pd.to_numeric(df[target], errors="coerce")
    groups = df["case_id"]

    valid = y.notna() & X[NUM_FEATURES].notna().all(axis=1)
    Xv, yv, gv = X.loc[valid], y.loc[valid], groups.loc[valid]
    for fold, (tr, te) in enumerate(splitter.split(Xv, yv, gv), start=1):
        model = make_model()
        model.fit(Xv.iloc[tr], yv.iloc[tr])
        p = model.predict(Xv.iloc[te])
        idx = Xv.iloc[te].index
        pred.loc[idx] = p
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
    final_model = make_model()
    final_model.fit(Xv, yv)
    return pd.DataFrame(rows), pred, final_model


def plot_importance(model: Pipeline, target: str, out: Path) -> pd.DataFrame:
    names = feature_names(model)
    vals = model.named_steps["rf"].feature_importances_
    imp = pd.DataFrame({"feature": names, "importance": vals}).sort_values("importance", ascending=False)
    plt.figure(figsize=(9, 5))
    plt.barh(imp["feature"].head(14)[::-1], imp["importance"].head(14)[::-1])
    plt.title(f"Track A RF Feature Importance — {target}")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()
    return imp


def plot_partial_dependence(df: pd.DataFrame, models: dict[str, Pipeline], out: Path) -> None:
    wet_grid = np.linspace(0.45, 0.92, 48)
    modes = ["tailsafe", "balanced", "hisssafe", "humsafe"]
    baseline = df.iloc[[0]].copy()
    for col in SOURCE_FEATURES:
        baseline[col] = df[col].median()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, target in zip(axes, TARGETS):
        for mode in modes:
            rows = pd.concat([baseline] * len(wet_grid), ignore_index=True)
            rows["actual_wet_mix"] = wet_grid
            rows["mode"] = mode
            y = models[target].predict(rows[FEATURES])
            ax.plot(wet_grid, y, label=mode)
        ax.set_title(target)
        ax.set_xlabel("actual_wet_mix")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("prediction")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Track A RF Partial Dependence on wetMix by Mode")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, out: Path) -> None:
    plt.figure(figsize=(7, 5))
    for mode, g in df.groupby("mode"):
        plt.scatter(g["nr_db"], g["ep_corrected"], label=mode, alpha=0.75, s=24)
    plt.xlabel("nr_db")
    plt.ylabel("ep_corrected")
    plt.title("Track A Sweep: Expression Preservation vs Noise Reduction")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=JOINED_DEFAULT)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR_DEFAULT)
    args = parser.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.joined)
    for c in NUM_FEATURES + TARGETS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    all_rows = []
    models = {}
    importances = {}
    for target in TARGETS:
        metrics, pred, model = cross_validate(df, target)
        all_rows.append(metrics)
        df[f"rf_pred_{target}"] = pred
        models[target] = model
        importances[target] = plot_importance(model, target, args.report_dir / f"feature_importance_{target}.png")
        importances[target].to_csv(args.report_dir / f"feature_importance_{target}.csv", index=False)

    metrics_df = pd.concat(all_rows, ignore_index=True)
    metrics_df.to_csv(args.report_dir / "metrics.csv", index=False)
    df.to_csv(args.report_dir / "predictions.csv", index=False)
    plot_partial_dependence(df, models, args.report_dir / "partial_dependence_wetmix_by_mode.png")
    plot_scatter(df, args.report_dir / "ep_vs_nr_scatter.png")

    lines = [
        "# Track A — Random Forest Surrogate",
        "",
        "Model: `RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=0)`.",
        "Validation: `GroupKFold(n_splits=5)` by `case_id`.",
        "",
        "## Metrics",
        "",
        metrics_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Artifacts",
        "",
        "- `feature_importance_ep_corrected.png`",
        "- `feature_importance_nr_db.png`",
        "- `partial_dependence_wetmix_by_mode.png`",
        "- `ep_vs_nr_scatter.png`",
        "",
    ]
    (args.report_dir / "track_a_rf_surrogate_report.md").write_text("\n".join(lines))
    print(metrics_df.to_markdown(index=False, floatfmt=".4f"))


if __name__ == "__main__":
    main()
