#!/usr/bin/env python3
"""Stage 5 — Patch J validation metrics and shallow-tree diagnostic.

Runs on the currently rendered Stage 2 subset (`audio_acquired=yes` sources).
Synthetic derivative sources are stress tests, not fully independent
generalization evidence.

Outputs:
  --output-md          Markdown validation report
  --output-csv         Per-source metric table CSV
  --tree-output-md     LOSO-F shallow tree report (optional; requires scikit-learn)
  --guard-table        False-positive guard table CSV (optional; requires scikit-learn)

Usage:
    python3 stage5_patch_j_validation_metrics.py \\
      --routing-summary .../product_broad_sweep_stage2_recommender_patch_j_summary.csv \\
      --labels          .../product_broad_sweep_stage2_patch_j_validation.csv \\
      --joined          .../product_broad_sweep_stage2_patch_j_candidates_joined.csv \\
      --output-md       .../stage5_patch_j_validation_metrics.md \\
      --output-csv      .../stage5_patch_j_validation_metrics_by_source.csv \\
      --tree-output-md  .../stage5_tailsafe_tree_loso_f.md \\
      --guard-table     .../stage5_false_positive_guard_table.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Optional sklearn (tree diagnostic only)
try:
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier, export_text
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KNOWN_RESIDUALS: dict[str, str] = {
    "HH001b_guitar_harmonics_with_hiss_part02": (
        "scope_limited_TailSafe: ambientTailHissMemoryRescue fires on ZCR=0.126; "
        "HissSafe is product intent but hissLevel insufficient — documented scope gap"
    ),
    "RM001_rock_band_rehearsal_studio": (
        "false_HumSafe: room resonance ~65 Hz elevates humRatio; "
        "requires mainsLineConcentration feature (Class D)"
    ),
    "WA001b_wind_ambient_synth_texture_part02": (
        "false_HumSafe: broadband texture raises humRatio=0.775; "
        "requires mainsLineConcentration feature (Class D)"
    ),
}

WATCHLIST_IDS: list[str] = [
    "TS001c_guitar_ambient_tail_part03",
    "TS003_distorted_guitar_drone",
    "VL001_violin_long_note_flanger",
    "TR001b_guitar_bending_noise",
    "HH002a_guitar_harmonics_reference_part01",
    "HH002b_guitar_harmonics_reference_part02",
    "HH001b_guitar_harmonics_with_hiss_part02",
    "HS001_tape_hiss_44k",
    "HM002_50hz_transformer_44k",
    "RM001_rock_band_rehearsal_studio",
    "WA001b_wind_ambient_synth_texture_part02",
]

# Hard-coded baseline acceptance checks (source → expected modal mode)
BASELINE_CHECKS: list[tuple[str, str, str]] = [
    ("HS001_tape_hiss_44k",                         "HissSafe", "HS001 remains HissSafe"),
    ("HM002_50hz_transformer_44k",                  "HumSafe",  "HM002 remains HumSafe"),
    ("HH002a_guitar_harmonics_reference_part01",    "Balanced", "HH002a remains Balanced"),
    ("HH002b_guitar_harmonics_reference_part02",    "Balanced", "HH002b remains Balanced"),
    ("TR001b_guitar_bending_noise",                 "Balanced", "TR001b remains Balanced"),
    ("VL001_violin_long_note_flanger",              "TailSafe", "VL001 remains TailSafe (Patch I rescue)"),
    ("TS001c_guitar_ambient_tail_part03",           "TailSafe", "TS001c remains TailSafe (Patch J rescue)"),
    ("TS003_distorted_guitar_drone",                "TailSafe", "TS003 remains TailSafe (boundary)"),
]

# Telemetry feature columns from joined CSV (all suffixed _mean by ingest pipeline)
TELEM_COLS: list[str] = [
    "telemetry_hiss_level_mean",
    "telemetry_hum_ratio_mean",
    "telemetry_tail_score_mean",
    "telemetry_tail_energy_ratio_mean",
    "telemetry_transient_density_mean",
    "telemetry_zero_crossing_rate_mean",
    "telemetry_structure_persistence_mean",
    "telemetry_resonance_band_energy_mean",
]

# Routing fraction features (from routing summary)
ROUTING_COLS: list[str] = [
    "rec_humsafe_rate",
    "rec_hisssafe_rate",
    "rec_tailsafe_rate",
    "rec_balanced_rate",
    "rec_confidence_mean",
    "rec_hum_risk_rate",
    "rec_hiss_risk_rate",
    "rec_tail_risk_rate",
    "rec_transient_risk_rate",
    "rec_resonance_risk_rate",
    "do_not_overclean_rate",
]

# Output CSV columns for per-source report
SOURCE_CSV_COLS: list[str] = [
    "case_id",
    "stage2_family",
    "desired_mode_primary",
    "desired_mode_secondary",
    "scope_status",
    "guard_role",
    "tree_inclusion",
    "modal_rec_mode",
    "pass",
    "rec_confidence_mean",
    "rec_humsafe_rate",
    "rec_hisssafe_rate",
    "rec_tailsafe_rate",
    "rec_balanced_rate",
    "tailsafe_margin",
    "residual_classification",
    "fragility_flags",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_primary_routing(routing_path: Path) -> dict[str, dict[str, str]]:
    """Load routing summary, keep only primary _patchj_val rows, keyed by case_id."""
    rows = _read_csv(routing_path)
    primary: dict[str, dict[str, str]] = {}
    for r in rows:
        cid = r.get("candidate_id", "")
        if cid.endswith("_patchj_val"):
            case_id = r["case_id"]
            if case_id in primary:
                print(f"WARNING: duplicate case_id in routing summary: {case_id}", file=sys.stderr)
            primary[case_id] = r
    return primary


def load_primary_joined(joined_path: Path) -> dict[str, dict[str, str]]:
    """Load joined CSV, keep only primary _patchj_val rows, keyed by case_id."""
    rows = _read_csv(joined_path)
    primary: dict[str, dict[str, str]] = {}
    for r in rows:
        cid = r.get("candidate_id", "")
        if cid.endswith("_patchj_val"):
            case_id = r["case_id"]
            primary[case_id] = r
    return primary


def load_labels(labels_path: Path) -> dict[str, dict[str, str]]:
    """Load label CSV, keyed by case_id."""
    rows = _read_csv(labels_path)
    return {r["case_id"]: r for r in rows}


# ---------------------------------------------------------------------------
# Per-source metric computation
# ---------------------------------------------------------------------------

def _flt(val: str, default: float = 0.0) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def source_passes(row: dict[str, str], label: dict[str, str]) -> bool:
    modal = row.get("modal_rec_mode", "")
    primary = label.get("desired_mode_primary", "")
    secondary = label.get("desired_mode_secondary", "")
    scope = label.get("scope_status", "")
    if modal == primary:
        return True
    if secondary and modal == secondary and scope == "scope_limited":
        return True
    return False


def fragility_flags(case_id: str, row: dict[str, str]) -> list[str]:
    flags: list[str] = []
    ts_rate = _flt(row.get("rec_tailsafe_rate", "0"))
    bal_rate = _flt(row.get("rec_balanced_rate", "0"))
    margin = ts_rate - bal_rate

    if case_id == "TS001c_guitar_ambient_tail_part03":
        if margin < 0.03:
            flags.append(f"margin_critical(margin={margin:.4f}<0.03)")
    if case_id == "TS003_distorted_guitar_drone":
        if ts_rate <= 0.50:
            flags.append(f"at_boundary(rec_tailsafe_rate={ts_rate:.4f}<=0.50)")
    if case_id == "TR001b_guitar_bending_noise":
        if ts_rate > 0.45:
            flags.append(f"nat_ts_elevated(rec_tailsafe_rate={ts_rate:.4f}>0.45)")
    return flags


def compute_source_rows(
    labels: dict[str, dict[str, str]],
    routing: dict[str, dict[str, str]],
    joined: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for case_id, label in labels.items():
        rr = routing.get(case_id)
        if rr is None:
            continue  # not rendered yet
        ts_rate = _flt(rr.get("rec_tailsafe_rate", "0"))
        bal_rate = _flt(rr.get("rec_balanced_rate", "0"))
        margin = ts_rate - bal_rate
        flags = fragility_flags(case_id, rr)
        residual = KNOWN_RESIDUALS.get(case_id, "")
        row_out: dict[str, Any] = {
            "case_id":               case_id,
            "stage2_family":         label.get("stage2_family", ""),
            "desired_mode_primary":  label.get("desired_mode_primary", ""),
            "desired_mode_secondary":label.get("desired_mode_secondary", ""),
            "scope_status":          label.get("scope_status", ""),
            "guard_role":            label.get("guard_role", ""),
            "tree_inclusion":        label.get("tree_inclusion", ""),
            "modal_rec_mode":        rr.get("modal_rec_mode", ""),
            "pass":                  source_passes(rr, label),
            "rec_confidence_mean":   _flt(rr.get("rec_confidence_mean", "")),
            "rec_humsafe_rate":      _flt(rr.get("rec_humsafe_rate", "")),
            "rec_hisssafe_rate":     _flt(rr.get("rec_hisssafe_rate", "")),
            "rec_tailsafe_rate":     ts_rate,
            "rec_balanced_rate":     bal_rate,
            "tailsafe_margin":       margin,
            "residual_classification": residual,
            "fragility_flags":       "; ".join(flags),
        }
        # Attach telemetry features from joined CSV if available
        jr = joined.get(case_id, {})
        for col in ROUTING_COLS:
            row_out[f"_rout_{col}"] = _flt(rr.get(col, ""))
        for col in TELEM_COLS:
            val = jr.get(col, "")
            row_out[f"_telem_{col}"] = _flt(val, float("nan"))
        rows_out.append(row_out)
    return rows_out


# ---------------------------------------------------------------------------
# Dataset availability summary
# ---------------------------------------------------------------------------

def dataset_summary(
    labels: dict[str, dict[str, str]],
    routing: dict[str, dict[str, str]],
) -> dict[str, Any]:
    all_labels = list(labels.values())
    yes_labels = [l for l in all_labels if l.get("audio_acquired", "").strip() == "yes"]
    tbd_labels = [l for l in all_labels if l.get("audio_acquired", "").strip() == "tbd"]
    rendered = set(routing.keys())
    yes_case_ids = {l["case_id"] for l in yes_labels}
    missing = yes_case_ids - rendered
    missing_by_family: dict[str, list[str]] = defaultdict(list)
    for case_id in missing:
        fam = labels[case_id].get("stage2_family", "unknown")
        missing_by_family[fam].append(case_id)
    return {
        "labels_total":                len(all_labels),
        "audio_acquired_yes":          len(yes_labels),
        "audio_acquired_tbd":          len(tbd_labels),
        "rendered_sources":            len(rendered),
        "missing_sources":             sorted(missing),
        "missing_sources_by_family":   dict(missing_by_family),
    }


# ---------------------------------------------------------------------------
# Baseline acceptance check
# ---------------------------------------------------------------------------

def run_baseline_acceptance(
    source_rows: list[dict[str, Any]],
    rendered_rate: float,
) -> dict[str, Any]:
    by_case: dict[str, dict[str, Any]] = {r["case_id"]: r for r in source_rows}

    check_results: list[dict[str, str]] = []
    for case_id, expected_mode, description in BASELINE_CHECKS:
        if case_id not in by_case:
            check_results.append({
                "description": description,
                "status": "MISSING",
                "modal": "—",
                "expected": expected_mode,
            })
        else:
            modal = by_case[case_id]["modal_rec_mode"]
            ok = modal == expected_mode
            check_results.append({
                "description": description,
                "status": "PASS" if ok else "FAIL",
                "modal": modal,
                "expected": expected_mode,
            })

    # Compute pass rates for included/scope_limited and tree_inclusion=yes
    eligible = [r for r in source_rows
                if r["scope_status"] in ("included", "scope_limited")]
    tree_eligible = [r for r in source_rows if r["tree_inclusion"] == "yes"]

    n_eligible = len(eligible)
    n_eligible_pass = sum(1 for r in eligible if r["pass"])
    n_tree = len(tree_eligible)
    n_tree_pass = sum(1 for r in tree_eligible if r["pass"])

    pass_rate_eligible = n_eligible_pass / n_eligible if n_eligible else 0.0
    pass_rate_tree = n_tree_pass / n_tree if n_tree else 0.0

    # Guard regressions: desired Balanced but routing TailSafe or HumSafe
    guard_regressions = [
        r for r in source_rows
        if r["desired_mode_primary"] == "Balanced"
        and r["modal_rec_mode"] in ("TailSafe", "HumSafe")
        and r["scope_status"] in ("included",)
        and r["case_id"] not in KNOWN_RESIDUALS
    ]

    # New residuals (beyond the 3 known)
    new_residuals = [
        r for r in source_rows
        if not r["pass"]
        and r["scope_status"] in ("included", "scope_limited")
        and r["case_id"] not in KNOWN_RESIDUALS
    ]

    # Overall baseline acceptable?
    checks_pass = all(c["status"] == "PASS" for c in check_results if c["status"] != "MISSING")
    baseline_ok = (
        pass_rate_eligible >= 0.90
        and len(new_residuals) == 0
        and checks_pass
    )

    return {
        "checks": check_results,
        "n_eligible": n_eligible,
        "n_eligible_pass": n_eligible_pass,
        "pass_rate_eligible": pass_rate_eligible,
        "n_tree": n_tree,
        "n_tree_pass": n_tree_pass,
        "pass_rate_tree": pass_rate_tree,
        "guard_regressions": guard_regressions,
        "new_residuals": new_residuals,
        "baseline_ok": baseline_ok,
    }


# ---------------------------------------------------------------------------
# Family-level pass rate
# ---------------------------------------------------------------------------

def family_pass_rates(source_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in source_rows:
        if r["scope_status"] in ("included", "scope_limited"):
            by_family[r["stage2_family"]].append(r)
    result: dict[str, dict[str, Any]] = {}
    for fam, rows in sorted(by_family.items()):
        n = len(rows)
        n_pass = sum(1 for r in rows if r["pass"])
        result[fam] = {
            "n": n, "n_pass": n_pass,
            "pass_rate": n_pass / n if n else 0.0,
            "sources": [r["case_id"] for r in rows],
        }
    return result


# ---------------------------------------------------------------------------
# TailSafe/rescue watchlist
# ---------------------------------------------------------------------------

def build_watchlist_table(
    source_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, Any]] = {r["case_id"]: r for r in source_rows}
    out: list[dict[str, Any]] = []
    for case_id in WATCHLIST_IDS:
        if case_id not in by_case:
            out.append({"case_id": case_id, "status": "NOT_RENDERED",
                        "modal_rec_mode": "—", "rec_tailsafe_rate": "—",
                        "rec_balanced_rate": "—", "tailsafe_margin": "—",
                        "fragility_flags": "—"})
        else:
            r = by_case[case_id]
            out.append({
                "case_id":            case_id,
                "status":             "PASS" if r["pass"] else "FAIL",
                "modal_rec_mode":     r["modal_rec_mode"],
                "rec_tailsafe_rate":  f"{r['rec_tailsafe_rate']:.4f}",
                "rec_balanced_rate":  f"{r['rec_balanced_rate']:.4f}",
                "tailsafe_margin":    f"{r['tailsafe_margin']:.4f}",
                "fragility_flags":    r["fragility_flags"] or "—",
            })
    return out


# ---------------------------------------------------------------------------
# Shallow-tree LOSO-F pipeline
# ---------------------------------------------------------------------------

def _build_feature_matrix(
    source_rows: list[dict[str, Any]],
    feature_names: list[str],
) -> "tuple[np.ndarray, np.ndarray, list[str]]":
    """Build X, y arrays and a cleaned list of sources with valid features."""
    X_rows, y_vals, ids = [], [], []
    for r in source_rows:
        vec = [r.get(f, float("nan")) for f in feature_names]
        # Skip rows with any NaN (conservative)
        if any(v != v for v in vec):  # NaN check
            continue
        X_rows.append(vec)
        y_vals.append(1 if r["desired_mode_primary"] == "TailSafe" else 0)
        ids.append(r["case_id"])
    X = np.array(X_rows, dtype=float)
    y = np.array(y_vals, dtype=int)
    return X, y, ids


def run_loso_f(
    source_rows: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
) -> dict[str, Any] | None:
    if not SKLEARN_OK:
        return None

    # Training set: tree_inclusion == yes, has routing data
    train_rows = [r for r in source_rows if r["tree_inclusion"] == "yes"]
    guard_rows  = [r for r in source_rows if r["tree_inclusion"] == "guard_only"]

    # Build feature list: use routing cols + available telem cols
    telem_feats = [f"_telem_{c}" for c in TELEM_COLS]
    rout_feats  = [f"_rout_{c}" for c in ROUTING_COLS]
    all_feats   = rout_feats + telem_feats

    # Filter to features that exist and have no NaN across training rows
    usable_feats: list[str] = []
    for feat in all_feats:
        vals = [r.get(feat, float("nan")) for r in train_rows]
        if any(v != v for v in vals):  # NaN present
            continue
        usable_feats.append(feat)

    if not usable_feats:
        return {"error": "No usable features after NaN filtering"}

    # Friendly short names for report
    feat_labels = [
        f.replace("_rout_", "").replace("_telem_", "telem_").replace("_mean", "")
        for f in usable_feats
    ]

    # Global tree (all training data)
    X_all, y_all, ids_all = _build_feature_matrix(train_rows, usable_feats)

    if len(X_all) < 6 or y_all.sum() < 2 or (len(y_all) - y_all.sum()) < 2:
        return {"error": f"Training set too small: n={len(X_all)}, pos={y_all.sum()}"}

    clf_global = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=2, class_weight="balanced", random_state=0
    )
    clf_global.fit(X_all, y_all)
    global_train_acc = float((clf_global.predict(X_all) == y_all).mean())

    # Global tree text
    tree_text = export_text(clf_global, feature_names=feat_labels, max_depth=4)

    # Feature importances
    importances = list(zip(feat_labels, clf_global.feature_importances_.tolist()))
    importances.sort(key=lambda x: x[1], reverse=True)

    # LOSO-F
    families: list[str] = sorted({labels[cid]["stage2_family"] for cid in ids_all})
    fold_results: list[dict[str, Any]] = []

    for held_family in families:
        held_ids  = {r["case_id"] for r in train_rows
                     if labels[r["case_id"]]["stage2_family"] == held_family}
        train_sub = [r for r in train_rows if r["case_id"] not in held_ids]
        test_sub  = [r for r in train_rows if r["case_id"] in held_ids]

        if not test_sub:
            continue
        if len(train_sub) < 4:
            fold_results.append({
                "family": held_family,
                "n_held": len(test_sub),
                "n_train": len(train_sub),
                "accuracy": None,
                "note": "too few training samples for fold",
                "predictions": [],
            })
            continue

        X_tr, y_tr, _ = _build_feature_matrix(train_sub, usable_feats)
        X_te, y_te, ids_te = _build_feature_matrix(test_sub, usable_feats)

        if len(X_tr) < 4 or y_tr.sum() < 1 or (len(y_tr) - y_tr.sum()) < 1:
            fold_results.append({
                "family": held_family,
                "n_held": len(test_sub),
                "n_train": len(train_sub),
                "accuracy": None,
                "note": "degenerate fold (single class in training)",
                "predictions": [],
            })
            continue

        clf = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=2, class_weight="balanced", random_state=0
        )
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        acc = float((y_pred == y_te).mean())
        preds = [
            {
                "case_id": cid,
                "true_label": int(yt),
                "predicted": int(yp),
                "correct": bool(yt == yp),
            }
            for cid, yt, yp in zip(ids_te, y_te.tolist(), y_pred.tolist())
        ]
        fold_results.append({
            "family": held_family,
            "n_held": len(test_sub),
            "n_train": len(train_sub),
            "accuracy": acc,
            "note": "",
            "predictions": preds,
        })

    # Guard-set false-positive check (guard_only sources)
    X_guard, y_guard, ids_guard = _build_feature_matrix(guard_rows, usable_feats)
    guard_fp: list[dict[str, Any]] = []
    if len(X_guard) > 0:
        y_guard_pred = clf_global.predict(X_guard)
        for cid, yp in zip(ids_guard, y_guard_pred.tolist()):
            label_row = labels.get(cid, {})
            desired = label_row.get("desired_mode_primary", "")
            guard_fp.append({
                "case_id":            cid,
                "stage2_family":      label_row.get("stage2_family", ""),
                "guard_role":         label_row.get("guard_role", ""),
                "desired_mode":       desired,
                "predicted_tailsafe": bool(yp == 1),
                "false_positive":     bool(yp == 1 and desired != "TailSafe"),
            })

    n_scored = sum(1 for f in fold_results if f["accuracy"] is not None)
    avg_acc = (
        sum(f["accuracy"] for f in fold_results if f["accuracy"] is not None) / n_scored
        if n_scored > 0 else None
    )

    return {
        "n_train_total": int(len(X_all)),
        "n_positive": int(y_all.sum()),
        "n_negative": int(len(y_all) - y_all.sum()),
        "n_features": len(usable_feats),
        "feature_labels": feat_labels,
        "usable_feats": usable_feats,
        "importances": importances,
        "global_train_acc": global_train_acc,
        "tree_text": tree_text,
        "fold_results": fold_results,
        "n_folds_scored": n_scored,
        "avg_loso_f_acc": avg_acc,
        "guard_fp_table": guard_fp,
    }


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def write_source_csv(source_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_CSV_COLS)
        writer.writeheader()
        for r in source_rows:
            out = {col: str(r.get(col, "")) for col in SOURCE_CSV_COLS}
            if isinstance(r.get("pass"), bool):
                out["pass"] = "yes" if r["pass"] else "no"
            # Format floats
            for col in ("rec_confidence_mean","rec_humsafe_rate","rec_hisssafe_rate",
                        "rec_tailsafe_rate","rec_balanced_rate","tailsafe_margin"):
                v = r.get(col)
                if isinstance(v, float):
                    out[col] = f"{v:.4f}"
            writer.writerow(out)


def write_guard_table_csv(guard_fp: list[dict[str, Any]], path: Path) -> None:
    if not guard_fp:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["case_id","stage2_family","guard_role","desired_mode","predicted_tailsafe","false_positive"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in guard_fp:
            writer.writerow({col: str(r.get(col, "")) for col in cols})


def write_tree_md(tree_res: dict[str, Any], path: Path, dataset_note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    a = lines.append

    rendered_n = tree_res.get("rendered_sources", tree_res.get("n_train_total", "current"))

    a("# Stage 5 — TailSafe Shallow-Tree LOSO-F Diagnostic")
    a("")
    a(f"> **DIAGNOSTIC ONLY** — {dataset_note}")
    a(f"> Do not use LOSO-F results from the current {rendered_n}-source subset as generalization evidence.")
    a("")
    a("## Configuration")
    a("")
    a(f"- Training samples: {tree_res['n_train_total']} "
      f"(positive TailSafe: {tree_res['n_positive']}, negative: {tree_res['n_negative']})")
    a(f"- Features used: {tree_res['n_features']}")
    a(f"- Model: DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, class_weight=balanced)")
    a(f"- Validation: Leave-One-Stage2-Family-Out (LOSO-F)")
    a("")
    a("## Global Tree (trained on all tree_inclusion=yes sources)")
    a("")
    a(f"Training accuracy: {_pct(tree_res['global_train_acc'])}")
    a("")
    a("```")
    a(tree_res["tree_text"].rstrip())
    a("```")
    a("")
    a("## Feature Importances")
    a("")
    a("| Feature | Importance |")
    a("|---|---:|")
    for feat, imp in tree_res["importances"]:
        if imp > 0.001:
            a(f"| {feat} | {imp:.4f} |")
    a("")
    a("## LOSO-F Fold Results")
    a("")
    a("| Family held out | N held | N train | Accuracy | Note |")
    a("|---|---:|---:|---:|---|")
    for fold in tree_res["fold_results"]:
        acc_str = _pct(fold["accuracy"]) if fold["accuracy"] is not None else "—"
        a(f"| {fold['family']} | {fold['n_held']} | {fold['n_train']} | {acc_str} | {fold['note']} |")
    a("")
    n = tree_res["n_folds_scored"]
    avg = tree_res["avg_loso_f_acc"]
    if avg is not None:
        a(f"**Average LOSO-F accuracy (scored folds): {_pct(avg)}** ({n} folds)")
    a("")
    a("### Per-Source Fold Predictions")
    a("")
    for fold in tree_res["fold_results"]:
        if not fold["predictions"]:
            continue
        a(f"**Family: {fold['family']}**")
        a("")
        a("| Source | True | Predicted | Correct |")
        a("|---|---|---|---|")
        for p in fold["predictions"]:
            lbl = "TailSafe" if p["true_label"] == 1 else "non-TailSafe"
            pred = "TailSafe" if p["predicted"] == 1 else "non-TailSafe"
            ok = "✓" if p["correct"] else "✗"
            a(f"| {p['case_id']} | {lbl} | {pred} | {ok} |")
        a("")
    a("## Guard-Set False-Positive Check")
    a("")
    a("Sources with `tree_inclusion=guard_only` evaluated against global tree.")
    a("")
    a("| Source | Family | Guard role | Desired mode | Predicted TailSafe | False positive |")
    a("|---|---|---|---|---|---|")
    for r in tree_res.get("guard_fp_table", []):
        fp_str = "**YES — VIOLATION**" if r["false_positive"] else "no"
        a(f"| {r['case_id']} | {r['stage2_family']} | {r['guard_role']} "
          f"| {r['desired_mode']} | {r['predicted_tailsafe']} | {fp_str} |")
    n_fp = sum(1 for r in tree_res.get("guard_fp_table", []) if r["false_positive"])
    a("")
    a(f"**Guard violations: {n_fp}** "
      + ("(zero violations — guard-only sources correctly classified non-TailSafe)"
         if n_fp == 0 else "(requires investigation before any Patch K proposal)"))
    a("")
    a("## Interpretation")
    a("")
    a(f"This is a diagnostic on the current {rendered_n}-source rendered subset, not a generalization test.")
    a("LOSO-F accuracy on single-source family folds has high variance.")
    a("The global tree structure and feature importances are the primary diagnostic output.")
    a("The guard violation check is the primary safety output.")

    path.write_text("\n".join(lines) + "\n")


def write_main_md(
    source_rows: list[dict[str, Any]],
    avail: dict[str, Any],
    acceptance: dict[str, Any],
    family_rates: dict[str, dict[str, Any]],
    watchlist: list[dict[str, Any]],
    tree_res: dict[str, Any] | None,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    a = lines.append

    a("# Stage 5 — Patch J Validation Metrics")
    a(f"## Current {avail['rendered_sources']}-Source Diagnostic")
    a("")
    a(f"> **SCOPE:** This report covers the current {avail['rendered_sources']}-source rendered subset")
    a(f"> ({avail['audio_acquired_yes']} `audio_acquired=yes`, {avail['audio_acquired_tbd']} still `tbd`) of the {avail['labels_total']}-label Stage 2 target.")
    a("> Synthetic derivative sources are useful stress tests, but they are not fully independent generalization evidence.")
    a("> **Patch K is blocked until the expanded Stage 2 dataset is rendered and validated without new guard regressions.**")
    a("")

    # --- Dataset availability ---
    a("## 1. Dataset Availability")
    a("")
    a("| Metric | Count |")
    a("|---|---:|")
    a(f"| Labels total (Stage 2 target) | {avail['labels_total']} |")
    a(f"| audio_acquired=yes | {avail['audio_acquired_yes']} |")
    a(f"| audio_acquired=tbd | {avail['audio_acquired_tbd']} |")
    a(f"| Rendered and in routing summary | {avail['rendered_sources']} |")
    a(f"| Missing (yes but not rendered) | {len(avail['missing_sources'])} |")
    a("")
    if avail["missing_sources"]:
        a("Missing sources:")
        for cid in avail["missing_sources"]:
            a(f"- `{cid}`")
        a("")

    # --- Stage 5 pass/fail against metrics ---
    a("## 2. Patch J Validation Metric Results")
    a("")
    a("### Metric 1 — Source-Level Modal Pass Rate")
    a("")
    n_elig = acceptance["n_eligible"]
    n_pass = acceptance["n_eligible_pass"]
    rate = acceptance["pass_rate_eligible"]
    status = "PASS" if rate >= 0.90 else "FAIL"
    a(f"- **Included/scope_limited sources:** {n_pass}/{n_elig} = {_pct(rate)} [{status}]")
    a(f"  (target: ≥ 90%)")
    n_tree = acceptance["n_tree"]
    n_tree_pass = acceptance["n_tree_pass"]
    rate_tree = acceptance["pass_rate_tree"]
    a(f"- **tree_inclusion=yes sources:** {n_tree_pass}/{n_tree} = {_pct(rate_tree)}")
    a("")

    a("### Metric 2 — TailSafe Margin Stability")
    a("")
    a("| Source | rec_tailsafe_rate | rec_balanced_rate | margin | Alert |")
    a("|---|---:|---:|---:|---|")
    by_case = {r["case_id"]: r for r in source_rows}
    for cid in ["TS001c_guitar_ambient_tail_part03","TS001b_guitar_ambient_tail_part02",
                "VL001_violin_long_note_flanger","TS003_distorted_guitar_drone",
                "TS001a_guitar_ambient_tail_part01"]:
        if cid in by_case:
            r = by_case[cid]
            ts = r["rec_tailsafe_rate"]
            ba = r["rec_balanced_rate"]
            mg = r["tailsafe_margin"]
            alert = ""
            if cid == "TS001c_guitar_ambient_tail_part03" and mg < 0.03:
                alert = "⚠ margin_critical"
            if cid == "TS003_distorted_guitar_drone" and ts <= 0.50:
                alert = "⚠ at_boundary"
            a(f"| {cid.split('_')[0]} ({cid}) | {ts:.4f} | {ba:.4f} | {mg:.4f} | {alert} |")
    a("")

    a("### Metric 3 — Guard Regressions")
    a("")
    gr = acceptance["guard_regressions"]
    if not gr:
        a("No new guard regressions (beyond documented known residuals). [PASS]")
    else:
        a(f"**{len(gr)} guard regression(s) found:** [FAIL]")
        for r in gr:
            a(f"- `{r['case_id']}` desired={r['desired_mode_primary']} "
              f"modal={r['modal_rec_mode']}")
    a("")

    a("### Metric 4 — Family Modal Pass Rate")
    a("")
    n_fam_pass = sum(1 for d in family_rates.values() if d["pass_rate"] >= 0.80)
    n_fam_total = len(family_rates)
    fam_metric_status = "DIAGNOSTIC"
    a(f"Families with ≥ 80% pass rate: {n_fam_pass}/{n_fam_total} "
      f"[{fam_metric_status}]  (expanded target: ≥ 12/14 once all 14 families are rendered)")
    a("")
    a("| Family | Sources | Pass | Pass rate |")
    a("|---|---:|---:|---:|")
    for fam, d in sorted(family_rates.items()):
        icon = "✓" if d["pass_rate"] >= 0.80 else "✗"
        a(f"| {icon} {fam} | {d['n']} | {d['n_pass']} | {_pct(d['pass_rate'])} |")
    a("")

    a("### Metric 5 — Rescue Stability")
    a("")
    a("| Source | Rescue | rec_tailsafe_rate | rec_balanced_rate | margin | Status |")
    a("|---|---|---:|---:|---:|---|")
    rescue_sources = [
        ("VL001_violin_long_note_flanger",        "Patch I"),
        ("TS001c_guitar_ambient_tail_part03",      "Patch J"),
    ]
    for cid, rescue in rescue_sources:
        if cid in by_case:
            r = by_case[cid]
            ts = r["rec_tailsafe_rate"]
            ba = r["rec_balanced_rate"]
            mg = r["tailsafe_margin"]
            modal = str(r["modal_rec_mode"])
            if modal == "TailSafe" and ts < 0.50:
                status_str = "✓ TailSafe modal, but below 0.50 absolute rate"
            elif modal == "TailSafe":
                status_str = "✓ TailSafe modal"
            else:
                status_str = f"✗ modal={modal}"
            a(f"| {cid} | {rescue} | {ts:.4f} | {ba:.4f} | {mg:.4f} | {status_str} |")
    a("")

    # --- Baseline acceptance ---
    a("## 3. Baseline Acceptance Check")
    a("")
    a("| Check | Expected | Actual | Status |")
    a("|---|---|---|---|")
    for c in acceptance["checks"]:
        a(f"| {c['description']} | {c['expected']} | {c['modal']} | {c['status']} |")
    a("")
    verdict = "**BASELINE ACCEPTABLE**" if acceptance["baseline_ok"] else "**BASELINE ISSUES — INVESTIGATE**"
    a(f"Overall baseline: {verdict}")
    a("")

    # --- Residuals ---
    a("## 4. Residuals Table")
    a("")
    failing = [r for r in source_rows
               if not r["pass"] and r["scope_status"] in ("included","scope_limited")]
    a(f"Total residuals (included/scope_limited failing): {len(failing)}")
    a("")
    if failing:
        a("| Source | Desired | Actual | Residual classification |")
        a("|---|---|---|---|")
        for r in failing:
            classif = KNOWN_RESIDUALS.get(r["case_id"], "NEW RESIDUAL — INVESTIGATE")
            a(f"| {r['case_id']} | {r['desired_mode_primary']} | "
              f"{r['modal_rec_mode']} | {classif} |")
    a("")
    nr = acceptance["new_residuals"]
    if nr:
        a(f"**{len(nr)} NEW residual(s) (not in known list):**")
        for r in nr:
            a(f"- `{r['case_id']}` (desired={r['desired_mode_primary']}, "
              f"modal={r['modal_rec_mode']})")
    else:
        a("No new residuals beyond HH001b / RM001 / WA001b.")
    a("")

    # --- Fragility ---
    a("## 5. Fragility Table")
    a("")
    frag_sources = [r for r in source_rows if r["fragility_flags"]]
    if frag_sources:
        a("| Source | modal_rec_mode | rec_tailsafe_rate | tailsafe_margin | Flags |")
        a("|---|---|---:|---:|---|")
        for r in frag_sources:
            a(f"| {r['case_id']} | {r['modal_rec_mode']} | "
              f"{r['rec_tailsafe_rate']:.4f} | {r['tailsafe_margin']:.4f} | "
              f"{r['fragility_flags']} |")
    else:
        a("No fragility flags raised.")
    a("")

    # --- Watchlist ---
    a("## 6. Watchlist")
    a("")
    a("| Source | Status | modal | rec_ts | rec_bal | ts_margin | Flags |")
    a("|---|---|---|---:|---:|---:|---|")
    for w in watchlist:
        a(f"| {w['case_id']} | {w['status']} | {w['modal_rec_mode']} | "
          f"{w['rec_tailsafe_rate']} | {w['rec_balanced_rate']} | "
          f"{w['tailsafe_margin']} | {w['fragility_flags']} |")
    a("")

    # --- Shallow tree summary ---
    a("## 7. Shallow-Tree Diagnostic Summary")
    a("")
    if tree_res is None:
        a("scikit-learn not available. Install scikit-learn to enable tree diagnostic.")
    elif "error" in tree_res:
        a(f"Tree diagnostic skipped: {tree_res['error']}")
    else:
        a(f"- Training samples: {tree_res['n_train_total']} "
          f"(pos={tree_res['n_positive']}, neg={tree_res['n_negative']})")
        a(f"- Features: {tree_res['n_features']}")
        a(f"- Global train accuracy: {_pct(tree_res['global_train_acc'])}")
        avg = tree_res.get("avg_loso_f_acc")
        n_scored = tree_res.get("n_folds_scored", 0)
        if avg is not None:
            a(f"- LOSO-F average accuracy ({n_scored} folds): {_pct(avg)}")
        n_fp = sum(1 for r in tree_res.get("guard_fp_table",[]) if r["false_positive"])
        a(f"- Guard-set false positives: {n_fp}")
        a("")
        a("Top features by importance:")
        for feat, imp in tree_res["importances"][:5]:
            a(f"- `{feat}`: {imp:.4f}")
        a("")
        a("See `stage5_tailsafe_tree_loso_f.md` for full tree text and fold details.")
        a("")
        a(f"> **Interpretation:** This tree was trained on the current {avail['rendered_sources']}-source rendered subset. LOSO-F folds hold out")
        a("> a single family (often 1–3 sources). Accuracy figures have high variance.")
        a("> The guard-violation check (guard_fp_table) is the primary safety output.")
        a("> Do not use this as evidence of generalization.")
    a("")

    # --- Final verdict ---
    a("## 8. Verdict")
    a("")
    overall_pass = (
        acceptance["pass_rate_eligible"] >= 0.90
        and len(acceptance["new_residuals"]) == 0
        and len(acceptance["guard_regressions"]) == 0
        and acceptance["baseline_ok"]
    )
    if overall_pass:
        a(f"**{avail['rendered_sources']}-source diagnostic: BASELINE ACCEPTABLE**")
        a("")
        a("All baseline checks pass. No new residuals. No new guard regressions.")
        a("Known residuals (HH001b, RM001, WA001b) remain documented and unchanged.")
    else:
        a(f"**{avail['rendered_sources']}-source diagnostic: ISSUES FOUND — INVESTIGATE BEFORE PROCEEDING**")
        a("")
        if acceptance["new_residuals"]:
            a(f"- {len(acceptance['new_residuals'])} new residual(s) require investigation")
        if acceptance["guard_regressions"]:
            a(f"- {len(acceptance['guard_regressions'])} guard regression(s)")
        for c in acceptance["checks"]:
            if c["status"] == "FAIL":
                a(f"- Baseline check FAILED: {c['description']}")
    a("")
    a("**Patch K is blocked.** This rendered subset is not sufficient to validate Patch J generalization.")
    a(f"{avail['audio_acquired_tbd']} Stage 2 sources remain pending, and the current synthetic expansion surfaced")
    a("new residuals that must be investigated before any new recommender patch is proposed.")

    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--routing-summary", required=True, type=Path,
                   help="Recommender routing summary CSV (46 rows, primary+comparison).")
    p.add_argument("--labels", required=True, type=Path,
                   help="Stage 2 policy/label CSV (71 rows, 24 cols).")
    p.add_argument("--joined", required=True, type=Path,
                   help="Joined render/eval/telemetry CSV (46 rows).")
    p.add_argument("--output-md", required=True, type=Path,
                   help="Output markdown validation report.")
    p.add_argument("--output-csv", required=True, type=Path,
                   help="Output per-source metric CSV.")
    p.add_argument("--tree-output-md", type=Path, default=None,
                   help="Output LOSO-F tree report markdown (optional).")
    p.add_argument("--guard-table", type=Path, default=None,
                   help="Output false-positive guard table CSV (optional).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    for p, name in [
        (args.routing_summary, "--routing-summary"),
        (args.labels,          "--labels"),
        (args.joined,          "--joined"),
    ]:
        if not p.exists():
            print(f"ERROR: {name} not found: {p}", file=sys.stderr)
            return 1

    print("Loading data…")
    labels  = load_labels(args.labels)
    routing = load_primary_routing(args.routing_summary)
    joined  = load_primary_joined(args.joined)

    avail = dataset_summary(labels, routing)
    print(f"  Labels: {avail['labels_total']} total, "
          f"{avail['audio_acquired_yes']} yes, "
          f"{avail['audio_acquired_tbd']} tbd")
    print(f"  Rendered: {avail['rendered_sources']} sources")
    if avail["missing_sources"]:
        print(f"  Missing: {avail['missing_sources']}", file=sys.stderr)

    print("Computing source metrics…")
    source_rows = compute_source_rows(labels, routing, joined)

    acceptance   = run_baseline_acceptance(source_rows, avail["rendered_sources"] / max(avail["audio_acquired_yes"], 1))
    family_rates = family_pass_rates(source_rows)
    watchlist    = build_watchlist_table(source_rows)

    n_elig = acceptance["n_eligible"]
    n_pass = acceptance["n_eligible_pass"]
    print(f"  Pass rate (included/scope_limited): {n_pass}/{n_elig} = "
          f"{_pct(acceptance['pass_rate_eligible'])}")
    print(f"  New residuals: {len(acceptance['new_residuals'])}")
    print(f"  Guard regressions: {len(acceptance['guard_regressions'])}")
    print(f"  Baseline ok: {acceptance['baseline_ok']}")

    print("Running shallow-tree LOSO-F…")
    if not SKLEARN_OK:
        print("  scikit-learn not available — tree diagnostic skipped.", file=sys.stderr)
        tree_res = None
    else:
        tree_res = run_loso_f(source_rows, labels)
        if tree_res and "error" not in tree_res:
            tree_res["rendered_sources"] = avail["rendered_sources"]
            avg = tree_res.get("avg_loso_f_acc")
            n_fp = sum(1 for r in tree_res.get("guard_fp_table",[]) if r["false_positive"])
            avg_str = _pct(avg) if avg is not None else "—"
            print(f"  LOSO-F avg accuracy ({tree_res['n_folds_scored']} folds): {avg_str}")
            print(f"  Guard false positives: {n_fp}")
        elif tree_res:
            print(f"  Tree skipped: {tree_res.get('error')}", file=sys.stderr)

    dataset_note = (
        f"{avail['rendered_sources']} sources rendered; "
        f"{avail['audio_acquired_tbd']} Stage 2 sources pending acquisition. "
        f"Synthetic derivatives are stress tests, not fully independent generalization evidence. "
        f"Expanded validation required for Patch K."
    )

    print("Writing outputs…")
    write_source_csv(source_rows, args.output_csv)
    print(f"  CSV: {args.output_csv}")

    write_main_md(source_rows, avail, acceptance, family_rates, watchlist, tree_res, args.output_md)
    print(f"  MD:  {args.output_md}")

    if args.tree_output_md is not None and tree_res is not None and "error" not in tree_res:
        write_tree_md(tree_res, args.tree_output_md, dataset_note)
        print(f"  Tree MD: {args.tree_output_md}")

    if args.guard_table is not None and tree_res is not None and "error" not in tree_res:
        guard_fp = tree_res.get("guard_fp_table", [])
        write_guard_table_csv(guard_fp, args.guard_table)
        print(f"  Guard table: {args.guard_table}")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
