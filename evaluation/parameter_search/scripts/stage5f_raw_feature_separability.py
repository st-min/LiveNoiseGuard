#!/usr/bin/env python3
"""Stage 5F — Raw-Feature Separability Analysis for Patch J Residuals.

Analyses three failure-mode blocks using raw telemetry features only.
rec_* columns (recommender routing output) are excluded from primary rule
candidates and included only as diagnostics.

Inputs:
    --joined     evaluation/parameter_search/results/product_broad_sweep_stage2_patch_j_candidates_joined.csv
    --labels     evaluation/parameter_search/configs/product_broad_sweep_stage2_patch_j_validation.csv
    --routing-summary  evaluation/parameter_search/reports/product_broad_sweep_stage2_recommender_patch_j_summary.csv

Outputs:
    --output-md          evaluation/parameter_search/reports/stage5f_raw_feature_separability.md
    --output-csv         evaluation/parameter_search/reports/stage5f_raw_feature_separability_by_source.csv
    --guard-table        evaluation/parameter_search/reports/stage5f_guard_candidate_table.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

# Raw telemetry features — allowed as primary rule candidates
RAW_FEATURES: list[str] = [
    "telemetry_tail_score_mean",
    "telemetry_tail_energy_ratio_mean",
    "telemetry_structure_persistence_mean",
    "telemetry_transient_density_mean",
    "telemetry_zero_crossing_rate_mean",
    "telemetry_hiss_level_mean",
    "telemetry_hiss_level_alt_mean",
    "telemetry_resonance_band_energy_mean",
    "telemetry_spectral_flatness_mean",
    "telemetry_decay_slope_mean",
    "telemetry_hf_air_to_hf_mid_energy_db_mean",
]

FEAT_SHORT: dict[str, str] = {
    "telemetry_tail_score_mean":               "ts",
    "telemetry_tail_energy_ratio_mean":        "ter",
    "telemetry_structure_persistence_mean":    "sp",
    "telemetry_transient_density_mean":        "td",
    "telemetry_zero_crossing_rate_mean":       "zcr",
    "telemetry_hiss_level_mean":               "hl",
    "telemetry_hiss_level_alt_mean":           "hla",
    "telemetry_resonance_band_energy_mean":    "rbe",
    "telemetry_spectral_flatness_mean":        "sfx",
    "telemetry_decay_slope_mean":              "ds",
    "telemetry_hf_air_to_hf_mid_energy_db_mean": "hfdb",
}

# Risk/routing features — diagnostic only, not used as predicate inputs
DIAG_FEATURES: list[str] = [
    "telemetry_rec_tail_risk_mean",
    "telemetry_rec_resonance_risk_mean",
    "telemetry_rec_hiss_risk_mean",
    "telemetry_rec_transient_risk_mean",
]

# ---------------------------------------------------------------------------
# Block definitions
# ---------------------------------------------------------------------------

BLOCK_TAIL_HISS_ZCR = {
    "name": "tail_heavy_hiss_zcr_rescue",
    "description": "Rescue tail-heavy sources with high ZCR / hiss that fall outside Patch J",
    "targets":     ["TS001f", "TS005c"],
    # PR001a (drum kit room bleed, Balanced) has hl=0.243/zcr=0.196/ts=0.271 —
    # fires on any combined hl+zcr+ts predicate; must not be rescued to TailSafe.
    "guards":      ["HH001b", "HH002a", "HH002b", "TR007a", "TR007b", "TR008a", "TR008b",
                    "TR001b", "PR001a"],
    "desired_outcome": "TailSafe",
    # grid: list of (label, predicate_fn taking dict of feature values)
    "predicates": [
        ("zcr>0.30 AND hl>0.15",
         lambda v: v["zcr"] > 0.30 and v["hl"] > 0.15),
        ("zcr>0.25 AND hl>0.10",
         lambda v: v["zcr"] > 0.25 and v["hl"] > 0.10),
        ("zcr>0.40 AND hl>0.05",
         lambda v: v["zcr"] > 0.40 and v["hl"] > 0.05),
        ("hl>0.05 AND sp>0.10",
         lambda v: v["hl"] > 0.05 and v["sp"] > 0.10),
        ("hl>0.08 AND sp>0.08 AND zcr>0.10",
         lambda v: v["hl"] > 0.08 and v["sp"] > 0.08 and v["zcr"] > 0.10),
        ("ts>0.10 AND hl>0.05 AND zcr>0.10",
         lambda v: v["ts"] > 0.10 and v["hl"] > 0.05 and v["zcr"] > 0.10),
        ("hfdb>0 AND hl>0.10",
         lambda v: v["hfdb"] > 0.0 and v["hl"] > 0.10),
        ("hfdb>3 AND zcr>0.30",
         lambda v: v["hfdb"] > 3.0 and v["zcr"] > 0.30),
    ],
}

BLOCK_BOWED_SUSTAIN = {
    "name": "bowed_sustain_rescue",
    "description": "Rescue bowed sustain sources with transient_density above Patch I gate",
    "targets":     ["VL002a", "VL002b", "VL002c", "VL003a"],
    "guards":      ["HH002a", "HH002b", "TR001a", "TR001b", "RM003a", "PR001a"],
    "desired_outcome": "TailSafe",
    "predicates": [
        ("td>0.22 AND zcr<0.07",
         lambda v: v["td"] > 0.22 and v["zcr"] < 0.07),
        ("td>0.20 AND zcr<0.07 AND hl<0.01",
         lambda v: v["td"] > 0.20 and v["zcr"] < 0.07 and v["hl"] < 0.01),
        ("td>0.18 AND zcr<0.07 AND hl<0.01",
         lambda v: v["td"] > 0.18 and v["zcr"] < 0.07 and v["hl"] < 0.01),
        ("td>0.20 AND rbe>0.90",
         lambda v: v["td"] > 0.20 and v["rbe"] > 0.90),
        ("rbe>0.91 AND zcr<0.07 AND hl<0.01",
         lambda v: v["rbe"] > 0.91 and v["zcr"] < 0.07 and v["hl"] < 0.01),
        ("sp<0.10 AND hl<0.01 AND td>0.05 AND zcr<0.07",
         lambda v: v["sp"] < 0.10 and v["hl"] < 0.01 and v["td"] > 0.05 and v["zcr"] < 0.07),
        ("ts>0.25 AND zcr<0.07 AND hl<0.01",
         lambda v: v["ts"] > 0.25 and v["zcr"] < 0.07 and v["hl"] < 0.01),
        ("hfdb>-10 AND hl<0.01 AND zcr<0.07 AND td>0.05",
         lambda v: v["hfdb"] > -10.0 and v["hl"] < 0.01 and v["zcr"] < 0.07 and v["td"] > 0.05),
    ],
}

BLOCK_ROOM_BLEED_GUARD = {
    "name": "room_bleed_false_tailsafe_block",
    "description": "Block room_bleed sources from false TailSafe routing (RM003a)",
    "targets":     ["RM003a"],           # sources this should BLOCK from TailSafe
    # Expanded guard list: all TailSafe desired positive controls that fire on
    # low-sp predicates.  TS003 (sp=0.008, ter=0.747) fires sp<0.025 AND ter>0.35;
    # FB001b (sp=0.016, ter=0.675) same.  TS002a/b fire sp<0.025 AND zcr>0.15.
    "guards":      ["TS001d", "TS001e", "TS001f", "TS005a", "TS005b", "TS005c",
                    "VL002a", "VL002b", "VL002c", "VL003a",
                    "TS002a", "TS002b", "TS003", "FB001b"],  # must NOT block
    "desired_outcome": "block_TailSafe",
    "predicates": [
        ("sp<0.025 AND ter>0.35",
         lambda v: v["sp"] < 0.025 and v["ter"] > 0.35),
        ("sp<0.020 AND ter>0.30",
         lambda v: v["sp"] < 0.020 and v["ter"] > 0.30),
        ("sp<0.025 AND zcr>0.15",
         lambda v: v["sp"] < 0.025 and v["zcr"] > 0.15),
        ("sp<0.020 AND zcr>0.15 AND hl<0.01",
         lambda v: v["sp"] < 0.020 and v["zcr"] > 0.15 and v["hl"] < 0.01),
        ("sp<0.025 AND ter>0.35 AND zcr>0.12",
         lambda v: v["sp"] < 0.025 and v["ter"] > 0.35 and v["zcr"] > 0.12),
        ("hfdb<-15 AND sp<0.025",
         lambda v: v["hfdb"] < -15.0 and v["sp"] < 0.025),
        ("hfdb<-15 AND sp<0.025 AND zcr>0.10",
         lambda v: v["hfdb"] < -15.0 and v["sp"] < 0.025 and v["zcr"] > 0.10),
        ("sp<0.020 AND ts<0.25 AND zcr>0.15",
         lambda v: v["sp"] < 0.020 and v["ts"] < 0.25 and v["zcr"] > 0.15),
    ],
}

BLOCKS = [BLOCK_TAIL_HISS_ZCR, BLOCK_BOWED_SUSTAIN, BLOCK_ROOM_BLEED_GUARD]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _float(v: str) -> float | None:
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load_joined_primary(path: Path) -> dict[str, dict[str, Any]]:
    """Load joined CSV; filter to _patchj_val rows; key by case_id."""
    rows: dict[str, dict[str, Any]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("candidate_id", "").endswith("_patchj_val"):
                rows[row["case_id"]] = row
    return rows


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    with open(path, newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def load_routing_primary(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("candidate_id", "").endswith("_patchj_val"):
                rows[row["case_id"]] = row
    return rows


def build_source_table(
    joined: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, str]],
    routing: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_ids = set(labels.keys())
    for case_id in sorted(all_ids):
        lab = labels[case_id]
        if lab.get("audio_acquired", "").strip() != "yes":
            continue
        jrow = joined.get(case_id, {})
        rrow = routing.get(case_id, {})
        rec = {}
        for feat in RAW_FEATURES + DIAG_FEATURES:
            val = _float(jrow.get(feat, ""))
            if val is None:
                val = _float(rrow.get(feat, ""))
            rec[feat] = val
        # routing-level columns from routing summary
        for col in ["modal_rec_mode", "rec_tailsafe_rate", "rec_balanced_rate",
                    "rec_humsafe_rate", "rec_hisssafe_rate"]:
            rec[col] = rrow.get(col, "")
        rec["case_id"] = case_id
        rec["stage2_family"] = lab.get("stage2_family", "")
        rec["tree_inclusion"] = lab.get("tree_inclusion", "")
        rec["guard_role"] = lab.get("guard_role", "")
        rec["desired_mode_primary"] = lab.get("desired_mode_primary", "")
        rec["scope_status"] = lab.get("scope_status", "")
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Feature lookup helper
# ---------------------------------------------------------------------------

def feat_val(row: dict[str, Any], short: str) -> float | None:
    full = next((k for k, v in FEAT_SHORT.items() if v == short), None)
    if full:
        return row.get(full)
    return None


def build_feat_dict(row: dict[str, Any]) -> dict[str, float]:
    d: dict[str, float] = {}
    for full, short in FEAT_SHORT.items():
        v = row.get(full)
        d[short] = v if v is not None else float("nan")
    return d


# ---------------------------------------------------------------------------
# Predicate grid evaluation
# ---------------------------------------------------------------------------

def short_case(case_id: str) -> str:
    return case_id.split("_")[0].upper()


def eval_predicate_grid(
    block: dict[str, Any],
    source_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """For each predicate, compute TP/FP/guard violations and fired sources."""
    targets_short = set(t.upper() for t in block["targets"])
    guards_short = set(g.upper() for g in block["guards"])
    is_block = block["desired_outcome"] == "block_TailSafe"

    results: list[dict[str, Any]] = []
    for label, pred_fn in block["predicates"]:
        tp_sources: list[str] = []
        fp_sources: list[str] = []
        guard_viol: list[str] = []
        all_fired: list[str] = []

        for row in source_table:
            short = short_case(row["case_id"])
            fv = build_feat_dict(row)
            try:
                fires = pred_fn(fv)
            except Exception:
                fires = False

            if fires:
                all_fired.append(short)
                if is_block:
                    if short in targets_short:
                        tp_sources.append(short)
                    if short in guards_short:
                        guard_viol.append(short)
                        fp_sources.append(short)
                else:  # rescue predicate
                    if short in targets_short:
                        tp_sources.append(short)
                    if short in guards_short:
                        guard_viol.append(short)
                        fp_sources.append(short)

        n_tp = len(tp_sources)
        n_target = len(targets_short)
        n_fp = len(fp_sources)
        pass_ = n_fp == 0 and n_tp > 0
        results.append({
            "label":       label,
            "n_target":    n_target,
            "tp":          n_tp,
            "fp":          n_fp,
            "guard_viol":  guard_viol,
            "tp_sources":  tp_sources,
            "all_fired":   all_fired,
            "pass":        pass_,
        })
    return results


# ---------------------------------------------------------------------------
# Decision tree diagnostic
# ---------------------------------------------------------------------------

def run_tree_diagnostics(
    block: dict[str, Any],
    source_table: list[dict[str, Any]],
    max_depths: tuple[int, ...] = (3, 4),
) -> str:
    """Train shallow trees for block. Returns markdown string."""
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
    except ImportError:
        return "> sklearn not installed — tree diagnostics skipped.\n"

    import math

    targets_short = set(t.upper() for t in block["targets"])
    guards_short = set(g.upper() for g in block["guards"])
    is_block = block["desired_outcome"] == "block_TailSafe"

    # Select rows with all features available
    feat_cols = RAW_FEATURES  # no rec_* columns
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    labels_used: list[str] = []

    for row in source_table:
        short = short_case(row["case_id"])
        if short not in targets_short and short not in guards_short:
            continue
        vals = [row.get(f) for f in feat_cols]
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
            continue
        X_rows.append([float(v) for v in vals])  # type: ignore[arg-type]
        if is_block:
            y_rows.append(1 if short in targets_short else 0)
        else:
            y_rows.append(1 if short in targets_short else 0)
        labels_used.append(short)

    if len(X_rows) < 2 or len(set(y_rows)) < 2:
        return f"> Insufficient data for tree: {len(X_rows)} samples, classes={set(y_rows)}\n"

    feat_names = [FEAT_SHORT.get(f, f) for f in feat_cols]
    lines: list[str] = []
    for max_d in max_depths:
        clf = DecisionTreeClassifier(
            max_depth=max_d,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=0,
        )
        clf.fit(X_rows, y_rows)
        acc = clf.score(X_rows, y_rows)
        tree_text = export_text(clf, feature_names=feat_names, decimals=3)
        importances = sorted(
            zip(feat_names, clf.feature_importances_),
            key=lambda x: -x[1],
        )
        top_feats = [(n, imp) for n, imp in importances if imp > 0][:5]

        lines.append(f"\n### Tree depth={max_d} (samples={len(X_rows)}, classes={dict(zip(['neg','pos'],[y_rows.count(0),y_rows.count(1)]))})\n")
        lines.append(f"Training accuracy: {acc:.1%}\n\n")
        lines.append("```\n" + tree_text + "```\n\n")
        lines.append("Feature importances:\n")
        for name, imp in top_feats:
            lines.append(f"- `{name}`: {imp:.4f}\n")
        lines.append("\n")
        # Guard check
        viol: list[str] = []
        for row_x, _y_true, short in zip(X_rows, y_rows, labels_used):
            pred = clf.predict([row_x])[0]
            if pred == 1 and short in guards_short:
                viol.append(short)
        if viol:
            lines.append(f"Guard violations on this tree: {viol}\n\n")
        else:
            lines.append("Guard violations: none\n\n")

    return "".join(lines)


# ---------------------------------------------------------------------------
# Recommendation classification
# ---------------------------------------------------------------------------

RECOMMENDATION_CATEGORIES = [
    "ready_for_codex_runtime_review",
    "offline_promising_but_needs_more_sources",
    "rejected_due_guard_violation",
    "requires_new_feature",
]


def classify_block(
    block: dict[str, Any],
    grid_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify a block outcome into one of four categories."""
    any_pass = any(r["pass"] for r in grid_results)
    best = max(grid_results, key=lambda r: (r["tp"] - r["fp"], r["tp"]))
    n_target = grid_results[0]["n_target"] if grid_results else 0

    if any_pass:
        best_pass = max((r for r in grid_results if r["pass"]), key=lambda r: r["tp"])
        if best_pass["tp"] == best_pass["n_target"]:
            return {
                "category": "ready_for_codex_runtime_review",
                "best_predicate": best_pass["label"],
                "tp": best_pass["tp"],
                "fp": best_pass["fp"],
                "note": "All target sources captured, no guard violations.",
            }
        else:
            return {
                "category": "offline_promising_but_needs_more_sources",
                "best_predicate": best_pass["label"],
                "tp": best_pass["tp"],
                "fp": best_pass["fp"],
                "note": f"Only {best_pass['tp']}/{best_pass['n_target']} targets captured, no guard violations.",
            }
    # No clean pass
    all_viol_sources: set[str] = set()
    for r in grid_results:
        all_viol_sources.update(r["guard_viol"])
    if best["tp"] > 0:
        return {
            "category": "rejected_due_guard_violation",
            "best_predicate": best["label"],
            "tp": best["tp"],
            "fp": best["fp"],
            "note": f"Guard violations: {sorted(all_viol_sources)}. Need more discriminating features.",
        }
    return {
        "category": "requires_new_feature",
        "best_predicate": None,
        "tp": 0,
        "fp": 0,
        "note": "No predicate fires on any target source; requires new telemetry or feature dimension.",
    }


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def fmt_sources(srcs: list[str]) -> str:
    return ", ".join(srcs) if srcs else "—"


def write_md(
    path: Path,
    source_table: list[dict[str, Any]],
    block_results: list[dict[str, Any]],
    tree_mds: list[str],
    recommendations: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append("# Stage 5F — Raw-Feature Separability Analysis\n\n")
    lines.append("> **SCOPE:** Offline feature-separability diagnostic on 53-source rendered subset.\n")
    lines.append("> `rec_*` columns are excluded from predicate candidates (diagnostic only).\n")
    lines.append("> Results guide whether a Patch K predicate is worth Codex runtime review.\n")
    lines.append("> **Patch K remains blocked** until guard-clean predicates exist for all new residual groups.\n\n")

    # Feature availability
    lines.append("## 0. Feature Availability\n\n")
    lines.append("| Feature | Short | Available sources | Missing sources |\n")
    lines.append("|---|---|---:|---:|\n")
    for full, short in FEAT_SHORT.items():
        avail = sum(1 for r in source_table if r.get(full) is not None)
        missing = len(source_table) - avail
        lines.append(f"| `{full}` | `{short}` | {avail} | {missing} |\n")
    lines.append("\n")

    # Per-block results
    for i, (block, grid, tree_md, rec) in enumerate(
        zip(BLOCKS, block_results, tree_mds, recommendations)
    ):
        lines.append(f"## Block {i+1}: {block['name']}\n\n")
        lines.append(f"**Description:** {block['description']}\n\n")
        lines.append(f"- **Targets ({block['desired_outcome']}):** {', '.join(block['targets'])}\n")
        lines.append(f"- **Guard sources (must NOT fire):** {', '.join(block['guards'])}\n\n")

        # Predicate grid
        lines.append("### Predicate Grid\n\n")
        lines.append("| Predicate | TP | TP sources | FP | Guard violations | Pass |\n")
        lines.append("|---|---:|---|---:|---|---:|\n")
        for r in grid:
            pass_str = "✓" if r["pass"] else "✗"
            lines.append(
                f"| `{r['label']}` | {r['tp']}/{r['n_target']} | "
                f"{fmt_sources(r['tp_sources'])} | {r['fp']} | "
                f"{fmt_sources(r['guard_viol'])} | {pass_str} |\n"
            )
        lines.append("\n")

        # All sources fired by best-pass or best-tp predicate
        best_any = next((r for r in grid if r["pass"]), None) or max(
            grid, key=lambda r: (r["tp"] - r["fp"], r["tp"])
        )
        if best_any["all_fired"]:
            lines.append(f"Best predicate all-fired: {fmt_sources(best_any['all_fired'])}\n\n")

        # Tree diagnostics
        lines.append("### Shallow-Tree Diagnostics (raw features only, no rec_*)\n")
        lines.append(tree_md)

        # Recommendation
        lines.append("### Recommendation\n\n")
        r = rec
        lines.append(f"**Outcome:** `{r['category']}`\n\n")
        if r["best_predicate"]:
            lines.append(f"**Best predicate:** `{r['best_predicate']}` — TP={r['tp']}, FP={r['fp']}\n\n")
        lines.append(f"**Note:** {r['note']}\n\n")
        lines.append("---\n\n")

    # Summary recommendation table
    lines.append("## Summary: Recommendation Table\n\n")
    lines.append("| Block | Category | Best predicate | TP | FP | Note |\n")
    lines.append("|---|---|---|---:|---:|---|\n")
    for block, rec in zip(BLOCKS, recommendations):
        bp = f"`{rec['best_predicate']}`" if rec["best_predicate"] else "—"
        lines.append(
            f"| {block['name']} | `{rec['category']}` | {bp} | "
            f"{rec['tp']} | {rec['fp']} | {rec['note'][:80]} |\n"
        )
    lines.append("\n")

    # Global verdict
    n_ready = sum(1 for r in recommendations if r["category"] == "ready_for_codex_runtime_review")
    n_prom = sum(1 for r in recommendations if r["category"] == "offline_promising_but_needs_more_sources")
    n_rej = sum(1 for r in recommendations if r["category"] == "rejected_due_guard_violation")
    n_new = sum(1 for r in recommendations if r["category"] == "requires_new_feature")

    lines.append("## Final Verdict\n\n")
    lines.append(f"- ready_for_codex_runtime_review: {n_ready}\n")
    lines.append(f"- offline_promising_but_needs_more_sources: {n_prom}\n")
    lines.append(f"- rejected_due_guard_violation: {n_rej}\n")
    lines.append(f"- requires_new_feature: {n_new}\n\n")

    if n_ready == 0:
        lines.append("**No predicates are currently ready for Codex runtime review.**\n")
        lines.append("Patch K remains blocked.\n\n")
        lines.append("Recommended next actions:\n")
        lines.append("1. Acquire more independent sources for families with few training examples.\n")
        lines.append("2. Investigate whether a new structural feature (e.g., harmonicity ratio,\n")
        lines.append("   spectral envelope slope, or sub-band modulation) can separate bowed sustain\n")
        lines.append("   from harmonic guard sources.\n")
        lines.append("3. For room_bleed block: verify RM003a feature values on additional room sources\n")
        lines.append("   before proposing a predicate gate.\n")
    else:
        lines.append(f"**{n_ready} block(s) are ready for Codex runtime predicate review.**\n")
        lines.append("**Patch K remains blocked** until guard-clean predicates exist for ALL residual groups.\n\n")
        for block, rec in zip(BLOCKS, recommendations):
            if rec["category"] == "ready_for_codex_runtime_review":
                lines.append(f"- Block `{block['name']}`: `{rec['best_predicate']}`\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))


def write_source_csv(
    path: Path,
    source_table: list[dict[str, Any]],
) -> None:
    cols = [
        "case_id", "stage2_family", "desired_mode_primary", "scope_status",
        "guard_role", "tree_inclusion", "modal_rec_mode",
        "rec_tailsafe_rate", "rec_balanced_rate",
    ] + list(FEAT_SHORT.keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(source_table)


def write_guard_table(
    path: Path,
    block_results: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    cols = ["block", "predicate", "tp", "fp", "guard_violations", "pass", "category"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for block, grid, rec in zip(BLOCKS, block_results, recommendations):
            for r in grid:
                w.writerow({
                    "block":            block["name"],
                    "predicate":        r["label"],
                    "tp":               r["tp"],
                    "fp":               r["fp"],
                    "guard_violations": "|".join(r["guard_viol"]),
                    "pass":             r["pass"],
                    "category":         rec["category"],
                })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 5F raw-feature separability analysis.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--joined", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--routing-summary", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--guard-table", type=Path, required=True)
    args = parser.parse_args(argv)

    print("Loading data…")
    joined  = load_joined_primary(args.joined)
    labels  = load_labels(args.labels)
    routing = load_routing_primary(args.routing_summary)

    print(f"  Joined _patchj_val rows: {len(joined)}")
    print(f"  Labels (audio_acquired=yes): {sum(1 for v in labels.values() if v.get('audio_acquired','').strip()=='yes')}")

    print("Building source table…")
    source_table = build_source_table(joined, labels, routing)
    print(f"  Sources in table: {len(source_table)}")

    # Check feature availability
    missing_feats: list[str] = []
    for feat in RAW_FEATURES:
        n_avail = sum(1 for r in source_table if r.get(feat) is not None)
        if n_avail == 0:
            missing_feats.append(feat)
    if missing_feats:
        print(f"  WARNING: features with 0 values: {missing_feats}", file=sys.stderr)

    print("Evaluating predicate grids…")
    block_results: list[list[dict[str, Any]]] = []
    for block in BLOCKS:
        grid = eval_predicate_grid(block, source_table)
        block_results.append(grid)
        n_pass = sum(1 for r in grid if r["pass"])
        best_tp = max(r["tp"] for r in grid)
        print(f"  {block['name']}: {n_pass}/{len(grid)} predicates pass guard check, best_tp={best_tp}/{len(block['targets'])}")

    print("Running tree diagnostics…")
    tree_mds: list[str] = []
    for block in BLOCKS:
        tree_md = run_tree_diagnostics(block, source_table)
        tree_mds.append(tree_md)

    print("Classifying block recommendations…")
    recommendations: list[dict[str, Any]] = []
    for block, grid in zip(BLOCKS, block_results):
        rec = classify_block(block, grid)
        recommendations.append(rec)
        print(f"  {block['name']}: {rec['category']}")

    print("Writing outputs…")
    write_md(args.output_md, source_table, block_results, tree_mds, recommendations)
    write_source_csv(args.output_csv, source_table)
    write_guard_table(args.guard_table, block_results, recommendations)
    print(f"  MD:  {args.output_md}")
    print(f"  CSV: {args.output_csv}")
    print(f"  Guard table: {args.guard_table}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
