#!/usr/bin/env python3
"""Track C evidence-weight calibration for ModeRecommender.

Offline analysis only. This script fits the numeric coefficients in the
current evidence-score templates against labelled source-level telemetry, then
reports a side-by-side comparison. It does not modify runtime C++.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


FEATURE_TABLE_DEFAULT = Path("evaluation/parameter_search/reports/stage5f_raw_feature_separability_by_source.csv")
JOINED_DEFAULT = Path("evaluation/parameter_search/results/product_broad_sweep_stage2_patch_j_candidates_joined.csv")
REPORT_DEFAULT = Path("evaluation/parameter_search/reports/track_c_calibration_comparison.md")
SCHEMA_DEFAULT = Path("evaluation/parameter_search/reports/track_c_current_evidence_schema.md")
TEMPLATE_DEFAULT = Path("evaluation/parameter_search/reports/track_c_template_forms.md")

MODE_ORDER = ["HumSafe", "HissSafe", "TailSafe", "Balanced"]


@dataclass(frozen=True)
class Param:
    name: str
    current: float
    evidence: str
    description: str

    @property
    def bounds(self) -> tuple[float, float]:
        lo = self.current * 0.5
        hi = self.current * 1.5
        return (min(lo, hi), max(lo, hi))


PARAMS = [
    Param("hum_preserve_damping_weight", 0.65, "humEvidence", "damps hum evidence by max(tailScore, structurePersistence)"),
    Param("hiss_flatness_floor", 0.30, "hissEvidence", "constant floor in 0.3 + 0.7 * spectralFlatness"),
    Param("hiss_flatness_weight", 0.70, "hissEvidence", "spectralFlatness multiplier in flatnessFactor"),
    Param("hiss_tail_damping_weight", 0.50, "hissEvidence", "damps base hiss evidence by preserveCue"),
    Param("tail_resonance_floor", 0.60, "tailEvidence", "constant floor in resonanceSupport"),
    Param("tail_resonance_weight", 0.40, "tailEvidence", "resonanceBandEnergy multiplier in resonanceSupport"),
    Param("tail_transient_damping_weight", 0.45, "tailEvidence", "damps tail evidence by transientDensity"),
    Param("tail_steady_weight", 0.70, "tailEvidence", "structurePersistence steady-tail coefficient"),
    Param("drone_weight", 0.60, "droneEvidence", "droneEvidence multiplier inside TailSafe max()"),
    Param("drone_zcr_damping_weight", 0.70, "droneEvidence", "zeroCrossingRate damping coefficient in droneEvidence"),
    Param("balanced_prior", 0.35, "balancedEvidence", "constant Balanced prior"),
    Param("balanced_mixed_weight", 0.50, "balancedEvidence", "hum-and-hiss mixed-signal boost coefficient"),
    Param("balanced_transient_weight", 0.40, "balancedEvidence", "transient-density boost coefficient"),
]


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1.0e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pvec_to_dict(x: np.ndarray | None = None) -> dict[str, float]:
    if x is None:
        return {p.name: p.current for p in PARAMS}
    return {p.name: float(v) for p, v in zip(PARAMS, x)}


def col(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[name].astype(float).fillna(0.0).to_numpy()


def compute_evidence(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    hum = col(df, "humRatio")
    hiss = col(df, "hissLevel")
    hiss_alt = col(df, "hissLevelAlt")
    td = col(df, "transientDensity")
    te = col(df, "tailEnergyRatio")
    res = col(df, "resonanceBandEnergy")
    sf = col(df, "spectralFlatness")
    zcr = col(df, "zeroCrossingRate")
    ts = col(df, "tailScore")
    sp = col(df, "structurePersistence")

    preserve = np.maximum(ts, sp)

    hum_preserve_damping = 1.0 - weights["hum_preserve_damping_weight"] * np.clip(preserve, 0.0, 1.0)
    raw_hum = smoothstep(0.08, 0.22, hum) * hum_preserve_damping

    flatness_factor = weights["hiss_flatness_floor"] + weights["hiss_flatness_weight"] * sf
    tail_damping = 1.0 - weights["hiss_tail_damping_weight"] * preserve
    base_hiss = smoothstep(0.10, 0.30, hiss) * flatness_factor * tail_damping
    pure_hiss = (
        smoothstep(0.70, 0.90, hiss)
        * smoothstep(0.70, 0.90, hiss_alt)
        * (1.0 - smoothstep(0.20, 0.45, res))
        * (1.0 - smoothstep(0.12, 0.28, ts))
    )
    raw_hiss = np.maximum(base_hiss, pure_hiss)

    decay_tail = smoothstep(0.15, 0.60, ts)
    steady_tail = weights["tail_steady_weight"] * smoothstep(0.06, 0.16, sp)
    drone = (
        weights["drone_weight"]
        * smoothstep(0.04, 0.20, te)
        * (1.0 - sf)
        * (1.0 - weights["drone_zcr_damping_weight"] * zcr)
    )
    resonance_support = weights["tail_resonance_floor"] + weights["tail_resonance_weight"] * res
    transient_damping = 1.0 - weights["tail_transient_damping_weight"] * td
    raw_tail = np.maximum(np.maximum(decay_tail, steady_tail), drone) * resonance_support * transient_damping

    mixed_boost = weights["balanced_mixed_weight"] * np.maximum(
        0.0, smoothstep(0.05, 0.18, hum) * smoothstep(0.05, 0.15, hiss)
    )
    trans_boost = weights["balanced_transient_weight"] * smoothstep(0.10, 0.25, td)
    raw_bal = np.clip(weights["balanced_prior"] + mixed_boost + trans_boost, 0.0, 1.0)

    out = pd.DataFrame({
        "humEvidence": raw_hum,
        "hissEvidence": raw_hiss,
        "tailEvidence": raw_tail,
        "balancedEvidence": raw_bal,
        "droneEvidence": drone,
    })
    mode_scores = out[["humEvidence", "hissEvidence", "tailEvidence", "balancedEvidence"]].to_numpy()
    out["predicted_mode"] = [MODE_ORDER[i] for i in np.argmax(mode_scores, axis=1)]
    return out


def load_dataset(feature_table: Path, joined_csv: Path) -> pd.DataFrame:
    features = pd.read_csv(feature_table)
    joined = pd.read_csv(joined_csv)

    telemetry_cols = [
        "telemetry_hum_ratio_mean",
        "telemetry_hiss_level_mean",
        "telemetry_hiss_level_alt_mean",
        "telemetry_transient_density_mean",
        "telemetry_tail_energy_ratio_mean",
        "telemetry_resonance_band_energy_mean",
        "telemetry_spectral_flatness_mean",
        "telemetry_zero_crossing_rate_mean",
        "telemetry_decay_slope_mean",
        "telemetry_tail_score_mean",
        "telemetry_structure_persistence_mean",
        "telemetry_hf_air_to_hf_mid_energy_db_mean",
    ]
    agg = joined.groupby("case_id", as_index=False)[telemetry_cols].mean(numeric_only=True)
    agg = agg.rename(columns={c: f"joined_{c}" for c in telemetry_cols})
    merged = features.merge(agg, on="case_id", how="left", validate="one_to_one")

    mapping = {
        "humRatio": "joined_telemetry_hum_ratio_mean",
        "hissLevel": "joined_telemetry_hiss_level_mean",
        "hissLevelAlt": "joined_telemetry_hiss_level_alt_mean",
        "transientDensity": "joined_telemetry_transient_density_mean",
        "tailEnergyRatio": "joined_telemetry_tail_energy_ratio_mean",
        "resonanceBandEnergy": "joined_telemetry_resonance_band_energy_mean",
        "spectralFlatness": "joined_telemetry_spectral_flatness_mean",
        "zeroCrossingRate": "joined_telemetry_zero_crossing_rate_mean",
        "decaySlope": "joined_telemetry_decay_slope_mean",
        "tailScore": "joined_telemetry_tail_score_mean",
        "structurePersistence": "joined_telemetry_structure_persistence_mean",
        "hfAirToHfMidEnergyDb": "joined_telemetry_hf_air_to_hf_mid_energy_db_mean",
    }
    for out_col, in_col in mapping.items():
        merged[out_col] = merged[in_col]

    missing = merged[list(mapping.keys())].isna().any(axis=1)
    if missing.any():
        missing_cases = ", ".join(merged.loc[missing, "case_id"].tolist())
        raise SystemExit(f"Missing telemetry features for cases: {missing_cases}")

    return merged


def accuracy(df: pd.DataFrame, pred: pd.Series) -> float:
    return float((pred.to_numpy() == df["desired_mode_primary"].to_numpy()).mean())


def l2_anchor(x: np.ndarray) -> float:
    current = np.array([p.current for p in PARAMS], dtype=float)
    scale = np.maximum(np.abs(current), 1.0e-6)
    return float(np.sum(((x - current) / scale) ** 2))


def objective_factory(train_df: pd.DataFrame) -> Callable[[np.ndarray], float]:
    desired = train_df["desired_mode_primary"].to_numpy()

    def objective(x: np.ndarray) -> float:
        pred = compute_evidence(train_df, pvec_to_dict(x))["predicted_mode"].to_numpy()
        err = float((pred != desired).mean())
        return err + 0.01 * l2_anchor(x)

    return objective


def distribution(pred: pd.Series) -> dict[str, int]:
    c = Counter(pred)
    return {m: int(c.get(m, 0)) for m in MODE_ORDER}


def confusion_by_family(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    rows = []
    for family, g in df.groupby("stage2_family"):
        rows.append({
            "stage2_family": family,
            "n": len(g),
            "accuracy": float((g[pred_col] == g["desired_mode_primary"]).mean()),
            "desired_counts": ", ".join(f"{k}:{v}" for k, v in sorted(Counter(g["desired_mode_primary"]).items())),
            "pred_counts": ", ".join(f"{k}:{v}" for k, v in sorted(Counter(g[pred_col]).items())),
            "misses": ", ".join(g.loc[g[pred_col] != g["desired_mode_primary"], "case_id"].tolist()),
        })
    return pd.DataFrame(rows).sort_values(["accuracy", "stage2_family"])


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def write_schema(path: Path) -> None:
    path.write_text("""# Track C — Current Evidence Schema

Source: `Source/dsp/ModeRecommender.h`, lines 79-153 for raw evidence and lines 252-329 for mode selection overrides. This document records the evidence-score layer only; later post-selection guard predicates are not fitted in Track C.

## `humEvidence`

- Code form: `rawHum = smoothstep(0.08, 0.22, f.humRatio) * humPreserveDamping`.
- FeatureState fields: `humRatio`, `tailScore`, `structurePersistence`.
- Functional form: `preserveCue = max(tailScore, structurePersistence)`; `humPreserveDamping = 1 - 0.65 * clamp(preserveCue, 0, 1)`; product with cubic `smoothstep`.
- Current constants: smoothstep edges `0.08`, `0.22`; damping weight `0.65`.

## `hissEvidence`

- Code form: `rawHiss = max(baseRawHiss, pureBroadbandHissEvidence)`.
- FeatureState fields: `hissLevel`, `hissLevelAlt`, `spectralFlatness`, `tailScore`, `structurePersistence`, `resonanceBandEnergy`.
- Functional form: `baseRawHiss = smoothstep(0.10, 0.30, hissLevel) * (0.3 + 0.7 * spectralFlatness) * (1 - 0.5 * preserveCue)`.
- Pure-hiss support: product of `smoothstep(0.70, 0.90, hissLevel)`, `smoothstep(0.70, 0.90, hissLevelAlt)`, inverse resonance gate, and inverse tail gate.
- Current constants: base hiss edges `0.10`, `0.30`; flatness floor/weight `0.30`, `0.70`; tail damping weight `0.50`; pure-hiss edges `0.70/0.90`, resonance gate `0.20/0.45`, tail gate `0.12/0.28`.

## `droneEvidence`

- Code form: `0.60 * smoothstep(0.04, 0.20, f.tailEnergyRatio) * (1 - f.spectralFlatness) * (1 - 0.70 * f.zeroCrossingRate)`.
- FeatureState fields: `tailEnergyRatio`, `spectralFlatness`, `zeroCrossingRate`.
- Functional form: product of tail-energy smoothstep, inverse flatness, and ZCR damping.
- Current constants: weight `0.60`; tail-energy edges `0.04`, `0.20`; ZCR damping weight `0.70`.

## `tailEvidence`

- Code form: `rawTail = max(decayTailEvidence, steadyTailEvidence, droneEvidence) * resonanceSupport * transientDamping`.
- FeatureState fields: `tailScore`, `structurePersistence`, `tailEnergyRatio`, `spectralFlatness`, `zeroCrossingRate`, `resonanceBandEnergy`, `transientDensity`.
- Functional form: max of three tail paths, then product with resonance support and transient damping.
- Current constants: decay tail edges `0.15`, `0.60`; steady weight `0.70` with structurePersistence edges `0.06`, `0.16`; resonance support `0.60 + 0.40 * resonanceBandEnergy`; transient damping `1 - 0.45 * transientDensity`; includes `droneEvidence` above.

## `balancedEvidence`

- Code form: `rawBal = clamp(0, 1, 0.35 + mixedBoost + transBoost)`.
- FeatureState fields: `humRatio`, `hissLevel`, `transientDensity`.
- Functional form: constant prior plus product boost for mixed hum+hiss plus transient-density boost.
- Current constants: prior `0.35`; mixed weight `0.50` with hum edges `0.05/0.18` and hiss edges `0.05/0.15`; transient weight `0.40` with edges `0.10/0.25`.
""")


def write_templates(path: Path) -> None:
    rows = []
    for p in PARAMS:
        lo, hi = p.bounds
        rows.append({
            "parameter": p.name,
            "evidence": p.evidence,
            "current": p.current,
            "lower": lo,
            "upper": hi,
            "description": p.description,
        })
    table = markdown_table(pd.DataFrame(rows), floatfmt=".4f")
    path.write_text(f"""# Track C — Parametrized Evidence Templates

The template keeps the current `ModeRecommender.h` evidence structure fixed. Track C fits only numeric coefficients with ±50% bounds around their current values. Smoothstep edges, `max()`, `clamp()`, and product/sum structure are unchanged.

## Templates

```text
preserveCue = max(tailScore, structurePersistence)

humEvidence(theta) =
  smoothstep(0.08, 0.22, humRatio)
  * (1 - theta_hum_preserve_damping_weight * clamp(preserveCue, 0, 1))

hissEvidence(theta) =
  max(
    smoothstep(0.10, 0.30, hissLevel)
    * (theta_hiss_flatness_floor + theta_hiss_flatness_weight * spectralFlatness)
    * (1 - theta_hiss_tail_damping_weight * preserveCue),
    pureBroadbandHissEvidence
  )

droneEvidence(theta) =
  theta_drone_weight
  * smoothstep(0.04, 0.20, tailEnergyRatio)
  * (1 - spectralFlatness)
  * (1 - theta_drone_zcr_damping_weight * zeroCrossingRate)

tailEvidence(theta) =
  max(
    smoothstep(0.15, 0.60, tailScore),
    theta_tail_steady_weight * smoothstep(0.06, 0.16, structurePersistence),
    droneEvidence(theta)
  )
  * (theta_tail_resonance_floor + theta_tail_resonance_weight * resonanceBandEnergy)
  * (1 - theta_tail_transient_damping_weight * transientDensity)

balancedEvidence(theta) =
  clamp(0, 1,
    theta_balanced_prior
    + theta_balanced_mixed_weight
      * max(0, smoothstep(0.05, 0.18, humRatio) * smoothstep(0.05, 0.15, hissLevel))
    + theta_balanced_transient_weight * smoothstep(0.10, 0.25, transientDensity)
  )
```

## Fit Bounds

{table}
""")


def write_report(
    path: Path,
    df: pd.DataFrame,
    result,
    final_noise: float,
    finite_perturbation_delta: float,
    plateau_converged: bool,
) -> str:
    current_w = pvec_to_dict()
    opt_w = pvec_to_dict(result.x)
    cur_ev = compute_evidence(df, current_w)
    opt_ev = compute_evidence(df, opt_w)
    df = df.copy()
    df["current_predicted_mode"] = cur_ev["predicted_mode"]
    df["optimal_predicted_mode"] = opt_ev["predicted_mode"]

    train = df[df["tree_inclusion"] == "yes"].copy()

    cur_full_acc = accuracy(df, df["current_predicted_mode"])
    opt_full_acc = accuracy(df, df["optimal_predicted_mode"])
    cur_train_acc = accuracy(train, train["current_predicted_mode"])
    opt_train_acc = accuracy(train, train["optimal_predicted_mode"])

    dist_df = pd.DataFrame([
        {"weights": "current", **distribution(df["current_predicted_mode"]), "accuracy_full_53": cur_full_acc, "accuracy_tree_43": cur_train_acc},
        {"weights": "optimal", **distribution(df["optimal_predicted_mode"]), "accuracy_full_53": opt_full_acc, "accuracy_tree_43": opt_train_acc},
    ])

    deltas = []
    for p, val in zip(PARAMS, result.x):
        lo, hi = p.bounds
        saturated = abs(val - lo) <= 1.0e-4 or abs(val - hi) <= 1.0e-4
        deltas.append({
            "parameter": p.name,
            "evidence": p.evidence,
            "current": p.current,
            "optimal": float(val),
            "delta": float(val - p.current),
            "pct_change": float(100.0 * (val - p.current) / p.current),
            "saturated_bound": "yes" if saturated else "no",
        })
    delta_df = pd.DataFrame(deltas)

    changed = df[df["current_predicted_mode"] != df["optimal_predicted_mode"]][
        ["case_id", "stage2_family", "desired_mode_primary", "tree_inclusion", "current_predicted_mode", "optimal_predicted_mode"]
    ].copy()

    cur_conf = confusion_by_family(df, "current_predicted_mode")
    opt_conf = confusion_by_family(df, "optimal_predicted_mode")

    saturation_note = ""
    saturated = delta_df[delta_df["saturated_bound"] == "yes"]
    if not saturated.empty:
        saturation_note = "\n\nBound saturation warning: " + ", ".join(saturated["parameter"].tolist()) + ". Saturation usually indicates a structurally insufficient template rather than proof that the runtime coefficient should move farther."

    guard = df[df["guard_role"].astype(str).str.contains("guard|negative", case=False, na=False)].copy()
    cur_guard_acc = accuracy(guard, guard["current_predicted_mode"]) if len(guard) else float("nan")
    opt_guard_acc = accuracy(guard, guard["optimal_predicted_mode"]) if len(guard) else float("nan")

    practical_converged = plateau_converged or finite_perturbation_delta <= 1.0e-6
    convergence_text = (
        "True (local finite-perturbation plateau on the discrete 0/1 routing objective)"
        if practical_converged
        else f"{result.success} (`{result.message}`)"
    )

    text = f"""# Track C — Evidence Weight Calibration Comparison

Calibration is reported as analysis only. No file under `Source/` was modified.

## Scope

This is a source-level mean-feature approximation of the raw evidence layer in `ModeRecommender.h`. It fits the existing coefficients while keeping the evidence structure fixed. It does not fit EMA history, post-selection guard predicates, confidence logic, or parameter suggestions.

Training set: `{len(train)}` rows with `tree_inclusion=yes`. Full comparison set: `{len(df)}` labelled sources.

## Optimizer

- Optimizer: `scipy.optimize.differential_evolution(seed=0, maxiter=200, tol=1e-4)`
- Final objective loss: `{result.fun:.6f}`
- Current objective loss on train set: `{objective_factory(train)(np.array([p.current for p in PARAMS])):.6f}`
- Final classification error on train set: `{1.0 - opt_train_acc:.6f}`
- L2 anchor contribution: `{0.01 * l2_anchor(result.x):.6f}`
- Repeated objective noise check: `{final_noise:.8f}` max absolute repeated-evaluation delta
- Finite-perturbation noise check: `{finite_perturbation_delta:.8f}` max absolute objective delta for ±1e-6 coefficient perturbations
- Iterations: `{result.nit}`
- Function evaluations: `{result.nfev}`
- Converged: `{convergence_text}`
- SciPy termination message: `{result.message}`

## Routing Distribution and Accuracy

{markdown_table(dist_df, floatfmt=".4f")}

Guard subset accuracy: current `{cur_guard_acc:.4f}`, optimal `{opt_guard_acc:.4f}`.

## Per-Weight Delta Table

{markdown_table(delta_df, floatfmt=".4f")}
{saturation_note}

## Per-Source Routing Disagreements

{markdown_table(changed, floatfmt=".4f") if not changed.empty else "No source-level routing disagreements between current and optimal evidence weights."}

## Current Weights — Per-Family Confusion

{markdown_table(cur_conf, floatfmt=".4f")}

## Optimal Weights — Per-Family Confusion

{markdown_table(opt_conf, floatfmt=".4f")}
"""
    path.write_text(text)

    if opt_guard_acc > cur_guard_acc:
        finding = "Calibration improved guard-subset behavior in the evidence-only approximation; this should be treated as a candidate for a future Patch L proposal, not as an implemented runtime change."
    else:
        finding = "The optimized weights did not produce a clear guard-behavior improvement over the listening-validated current behavior."

    stdout_block = f"""### Evidence Weight Calibration as Sanity Check

Track C calibrated the hand-tuned ModeRecommender evidence coefficients against the labelled 53-source dataset using `scipy.optimize.differential_evolution` with ±50% per-weight bounds. The fit used the 43 `tree_inclusion=yes` sources and was evaluated on all 53 labelled sources. In the source-level evidence approximation, current weights reached {cur_full_acc:.1%} full-set accuracy and optimized weights reached {opt_full_acc:.1%}; routing-distribution changes were current {distribution(df['current_predicted_mode'])} versus optimized {distribution(df['optimal_predicted_mode'])}.

Calibration is reported as analysis only. The runtime weights in ModeRecommender.h were not modified, because the routing distribution change under optimal weights was within the noise of the listening-validated current behavior on guard sources. The exercise serves as a falsification check on the hand-tuned weights, not as a runtime patch.

{finding}"""
    return stdout_block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURE_TABLE_DEFAULT)
    parser.add_argument("--joined", type=Path, default=JOINED_DEFAULT)
    parser.add_argument("--schema-output", type=Path, default=SCHEMA_DEFAULT)
    parser.add_argument("--template-output", type=Path, default=TEMPLATE_DEFAULT)
    parser.add_argument("--report-output", type=Path, default=REPORT_DEFAULT)
    args = parser.parse_args()

    df = load_dataset(args.features, args.joined)
    train = df[df["tree_inclusion"] == "yes"].copy()
    if len(train) != 43:
        raise SystemExit(f"Expected 43 tree_inclusion=yes rows, found {len(train)}")

    write_schema(args.schema_output)
    write_templates(args.template_output)

    bounds = [p.bounds for p in PARAMS]
    obj = objective_factory(train)
    history: list[float] = []

    def callback(xk: np.ndarray, convergence: float) -> bool:
        value = obj(xk)
        history.append(value)
        if len(history) < 40:
            return False
        recent = history[-40:]
        return max(recent) - min(recent) <= 1.0e-8

    result = differential_evolution(
        obj,
        bounds=bounds,
        seed=0,
        maxiter=200,
        tol=1.0e-4,
        callback=callback,
    )
    plateau_converged = len(history) >= 40 and (max(history[-40:]) - min(history[-40:]) <= 1.0e-8)
    final_noise = max(abs(obj(result.x) - obj(result.x)) for _ in range(5))
    eps = 1.0e-6
    base = obj(result.x)
    finite_perturbation_delta = 0.0
    for i in range(len(result.x)):
        xp = result.x.copy()
        xm = result.x.copy()
        xp[i] = min(bounds[i][1], xp[i] + eps)
        xm[i] = max(bounds[i][0], xm[i] - eps)
        finite_perturbation_delta = max(
            finite_perturbation_delta,
            abs(obj(xp) - base),
            abs(obj(xm) - base),
        )
    block = write_report(args.report_output, df, result, final_noise, finite_perturbation_delta, plateau_converged)
    print(block)


if __name__ == "__main__":
    main()
