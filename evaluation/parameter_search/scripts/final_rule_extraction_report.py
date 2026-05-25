#!/usr/bin/env python3
"""final_rule_extraction_report.py

Graduation-report-ready synthesis of Stage 5F ML/rule extraction outputs.

Reads already-computed Stage 5F artifacts and emits a structured report
suitable for a graduation project report. Does NOT re-run analysis.
No sklearn required — reads CSV and markdown inputs only.

Inputs:
    --stage5f-md   stage5f_raw_feature_separability.md
    --guard-table  stage5f_guard_candidate_table.csv
    --metrics      stage5_patch_j_validation_metrics.md
    --output-md    output report path
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

DATE = "2026-05-19"

# ---------------------------------------------------------------------------
# Block metadata (stable; derived from Stage 5F analysis)
# ---------------------------------------------------------------------------

BLOCK_ORDER = [
    "tail_heavy_hiss_zcr_rescue",
    "bowed_sustain_rescue",
    "room_bleed_false_tailsafe_block",
]

BLOCK_META: dict[str, dict[str, Any]] = {
    "tail_heavy_hiss_zcr_rescue": {
        "short":      "Block 1",
        "goal":       "Rescue TailSafe",
        "targets":    "TS001f, TS005c",
        "n_targets":  2,
        "family":     "tail_heavy",
        "outcome_note": (
            "TS001f is captured by high-ZCR / high-hiss predicates (zcr>0.30, hl>0.15); "
            "TS005c is captured by high-sp / high-hiss predicates (hl>0.05, sp>0.10). "
            "The two sub-cases are in different feature-space regions. "
            "Any predicate that covers both also fires on PR001a (drum kit room bleed, "
            "Balanced desired: hl=0.243, zcr=0.196). "
            "Two separate single-sub-case predicates exist with 0 guard violations but "
            "require ≥ 3 additional independent sources each before runtime promotion."
        ),
    },
    "bowed_sustain_rescue": {
        "short":      "Block 2",
        "goal":       "Rescue TailSafe",
        "targets":    "VL002a, VL002b, VL002c, VL003a",
        "n_targets":  4,
        "family":     "bowed_sustain",
        "outcome_note": (
            "VL002b (cello drone) has lower td than the other bowed-sustain sources "
            "and is missed by the best partial predicates (coverage 3/4). "
            "Any predicate achieving 4/4 coverage fires on HH002a (guitar harmonics, "
            "Balanced desired), which has rbe=0.919 — nearly identical to bowed-sustain "
            "sources in all scalar features. "
            "A new structural feature (harmonicity ratio, partial stability, or pitch "
            "continuity) is required to reliably separate bowed sustain from clean harmonics."
        ),
    },
    "room_bleed_false_tailsafe_block": {
        "short":      "Block 3",
        "goal":       "Block false TailSafe",
        "targets":    "RM003a",
        "n_targets":  1,
        "family":     "room_bleed",
        "outcome_note": (
            "Implemented as Patch K-lite in ModeRecommender.h. "
            "Applied as a post-selection guard only — fires when recommendedMode == TailSafe. "
            "TS003 (zcr=0.077) and FB001b (zcr=0.063) are safe because zcr < 0.12. "
            "TS002a (ter=0.326) is safe because ter < 0.35. "
            "Build verification and offline metric regeneration are still pending."
        ),
    },
}

# ---------------------------------------------------------------------------
# Outcome labels
# ---------------------------------------------------------------------------

CATEGORY_LABEL = {
    "ready_for_codex_runtime_review":           "ready",
    "offline_promising_but_needs_more_sources": "deferred",
    "rejected_due_guard_violation":             "rejected",
    "requires_new_feature":                     "needs_new_feature",
}

RUNTIME_SUITABILITY = {
    "ready_for_codex_runtime_review":           "✓ runtime-safe — raw floats, FeatureState verified",
    "offline_promising_but_needs_more_sources": "⚠ partial coverage — 3+ more sources needed",
    "rejected_due_guard_violation":             "✗ guard violation — not safe for runtime",
    "requires_new_feature":                     "✗ no predicate fires — needs new feature",
}

# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------


def load_guard_table(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "block":            r["block"],
                "predicate":        r["predicate"],
                "tp":               int(r["tp"]),
                "fp":               int(r["fp"]),
                "guard_violations": r.get("guard_violations", ""),
                "passed":           r["pass"].strip().lower() in ("true", "1"),
                "category":         r["category"],
            })
    return rows


# ---------------------------------------------------------------------------
# Markdown parsing helpers
# ---------------------------------------------------------------------------


def _re(pattern: str, text: str, grp: int = 1, cast=None):
    """Return cast(match.group(grp)) or None."""
    m = re.search(pattern, text, re.DOTALL)
    if not m:
        return None
    try:
        return cast(m.group(grp).strip()) if cast else m.group(grp).strip()
    except (ValueError, TypeError):
        return None


def parse_metrics_md(text: str) -> dict[str, Any]:
    d: dict[str, Any] = {}
    m = re.search(
        r"Included/scope_limited sources.*?(\d+)/(\d+)\s*=\s*([\d.]+)%", text
    )
    if m:
        d["pass_n"] = int(m.group(1))
        d["pass_d"] = int(m.group(2))
        d["pass_pct"] = float(m.group(3))
    m = re.search(r"\*\*(\d+) guard regression", text)
    d["guard_regressions"] = int(m.group(1)) if m else None
    m = re.search(r"Families with[^:]+:\s*(\d+)/(\d+)", text)
    if m:
        d["family_pass_n"] = int(m.group(1))
        d["family_pass_d"] = int(m.group(2))
    m = re.search(r"LOSO-F average accuracy[^:]*:\s*([\d.]+)%", text)
    d["loso_f_pct"] = float(m.group(1)) if m else None
    m = re.search(r"\*\*(\d+) NEW residual", text)
    d["new_residuals"] = int(m.group(1)) if m else None
    return d


def parse_stage5f_md(text: str) -> dict[str, Any]:
    d: dict[str, Any] = {}
    # Block 1: decay_slope threshold
    m = re.search(r"ds <= ([\d.]+)", text)
    d["block1_ds_threshold"] = float(m.group(1)) if m else 0.636
    # Block 2: rbe threshold
    m = re.search(r"rbe <= ([\d.]+)", text)
    d["block2_rbe_threshold"] = float(m.group(1)) if m else 0.919
    # Block 3: hfdb threshold
    m = re.search(r"hfdb <= (-[\d.]+)", text)
    d["block3_hfdb_threshold"] = float(m.group(1)) if m else -18.061
    return d


# ---------------------------------------------------------------------------
# Block summary from guard table
# ---------------------------------------------------------------------------


def build_block_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_block: dict[str, dict[str, Any]] = {
        b: {"rules": [], "passed": [], "failing": [], "category": ""}
        for b in BLOCK_ORDER
    }
    for r in rows:
        b = r["block"]
        if b not in by_block:
            by_block[b] = {"rules": [], "passed": [], "failing": [], "category": ""}
        by_block[b]["rules"].append(r)
        if r["passed"]:
            by_block[b]["passed"].append(r)
        else:
            by_block[b]["failing"].append(r)
        by_block[b]["category"] = r["category"]
    return by_block


# ---------------------------------------------------------------------------
# Rejection reason helper
# ---------------------------------------------------------------------------


def _rejection_reason(block: str, raw_viols: str) -> str:
    v = raw_viols.upper()
    if block == "tail_heavy_hiss_zcr_rescue":
        return "PR001a is a drum-kit room-bleed source (Balanced desired) with elevated hl and zcr"
    if block == "bowed_sustain_rescue":
        if "HH002A" in v and "TR001A" in v:
            return "HH002a (guitar harmonics) and TR001a (bending clean) both match broad td+zcr+rbe predicates"
        if "HH002A" in v:
            return "HH002a (guitar harmonics, Balanced desired) has rbe=0.919 — same as bowed sustain"
        if "TR001A" in v:
            return "TR001a (guitar bending, Balanced desired) caught by low-zcr compound predicate"
        return "Guard source matches bowed-sustain feature profile"
    if block == "room_bleed_false_tailsafe_block":
        parts: list[str] = []
        if "TS003" in v:
            parts.append("TS003 (distorted guitar drone, TailSafe desired) has sp=0.008 and ter=0.747")
        if "FB001B" in v:
            parts.append("FB001b (feedback bloom, TailSafe desired) has sp=0.016 and ter=0.675")
        if "TS002A" in v or "TS002B" in v:
            parts.append("TS002a/b (sustain guitar, TailSafe desired) have sp<0.025 and elevated zcr")
        return "; ".join(parts) if parts else "TailSafe positive control fires on predicate"
    return "See guard violations"


# ---------------------------------------------------------------------------
# Static narrative sections
# ---------------------------------------------------------------------------

_SEC1_PHILOSOPHY = """\
## 1. Runtime-safe rule extraction philosophy

This project follows a strict boundary between offline ML analysis and runtime DSP.
The audio callback (`processBlock()`) must be real-time safe, deterministic, and
explainable. No trained model object enters the plugin at runtime.

**Offline ML role.**
Shallow decision trees (depth ≤ 4, sklearn `DecisionTreeClassifier`) and predicate
grids are run offline on historical per-source telemetry CSVs. Their purpose is to
identify candidate thresholds and feature combinations that discriminate target sources
from guard sources across the rendered dataset.

**Runtime rule role.**
Every accepted offline finding is translated into a hand-reviewed C++ `const bool`
predicate using bounded `float` arithmetic over existing `FeatureState` fields.
The runtime result is always a deterministic, stackable, explainable guard with
clear physical meaning (zero-crossing rate, structure persistence, tail energy ratio, etc.).

**Guard-clean criterion.**
A predicate is accepted only if it satisfies both:
1. TP > 0 — fires on at least one target source.
2. Guard violations = 0 — does not fire on any guard source.

A predicate with any guard violation is rejected, regardless of TP count.

**Outcome tiers.**

| Tier | Meaning |
|---|---|
| `ready_for_codex_runtime_review` | All targets captured; 0 guard violations |
| `offline_promising_but_needs_more_sources` | Partial coverage; 0 guard violations |
| `rejected_due_guard_violation` | Guard violation — not safe for runtime |
| `requires_new_feature` | No predicate fires; needs new FeatureState column |

**Feature policy.**
Only raw telemetry features (`sp`, `ter`, `zcr`, `td`, `rbe`, `hl`, `ts`, `ds`,
`hfdb`, `sfx`) are used as predicate inputs. Recommender output columns (`rec_tailsafe_rate`,
`rec_tail_risk_rate`, etc.) are excluded as primary inputs — see Section 6.

**Dataset scope.**
Analysis was performed on 53 of 79 planned Stage 2 sources
(`audio_acquired=yes`). Results are a diagnostic on the current rendered subset.
Generalization evidence requires the remaining 26 sources.
"""

_SEC6_REC_LEAKAGE = """\
## 6. Why `rec_*` output is not used as a runtime rule input

The Stage 5 LOSO-F shallow tree (trained on 43 tree_inclusion=yes sources) found
`rec_tailsafe_rate` as its most important feature (importance = 0.521). This result
identifies a methodological trap, not a useful rule candidate.

**Circular dependency.**
`rec_tailsafe_rate` is the fraction of frames in which the recommender already
recommended TailSafe. Using it as a predicate input means the rule fires precisely
when the system already routes TailSafe — making the predicate a post-hoc identity
rather than a causal discriminator. The rule would read: "fire when TailSafe is
already selected," which adds nothing.

**Training data leakage.**
The offline dataset was generated by running the same recommender that produced
`rec_tailsafe_rate`. Any tree trained on `rec_*` columns learns the recommender's
existing policy rather than discovering new signal-level discriminators.
Rules derived from `rec_*` would not generalize to future recommender versions
and would be silently invalidated by any recommender change.

**Interpretability.**
A rule like `if rec_tailsafe_rate > 0.50 → keep TailSafe` cannot be explained
in terms of observable signal properties. The project requires that every routing
decision be explainable to a performer, reviewer, or user in terms of the actual
audio content: sustained tail energy, low zero-crossing rate, high structure
persistence — not recursive routing fractions.

**Guard violations confirm the risk.**
`rec_tail_risk_rate` (LOSO-F tree importance = 0.289) fires on guard sources
HH001b and TR001b — both fragile or scope-limited cases that must not be touched.
This confirms that `rec_*`-based predicates violate the guard-clean criterion
even when they appear discriminating in training.

**Conclusion.**
All primary rule candidates in this analysis use only raw telemetry features.
`rec_*` columns appear in the LOSO-F diagnostic report as context for the
recommender's current behavior — not as inputs to new runtime predicates.
"""


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------


def write_report(
    out_path: Path,
    rows: list[dict[str, Any]],
    block_summary: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    s5f: dict[str, Any],
) -> None:
    L: list[str] = []

    def w(*parts: str) -> None:
        L.extend(parts)

    def n() -> None:
        L.append("\n")

    # -----------------------------------------------------------------------
    # Header
    # -----------------------------------------------------------------------
    w(
        "# Final Rule Extraction Report\n\n",
        "## Graduation-Project Rule Extraction Summary — Stage 5F\n\n",
        f"> **Generated:** {DATE}  \n",
        "> **Input:** Stage 5F predicate grid + shallow-tree analysis,  \n",
        ">            53-source rendered dataset (Stage 2 partial).  \n",
        "> **Scope:** Offline analysis only. No runtime changes proposed beyond Patch K-lite.  \n",
        "> **Constraint:** All rules must be bounded C++ float predicates over raw `FeatureState` fields.  \n",
    )
    n()
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 1 — Philosophy
    # -----------------------------------------------------------------------
    w(_SEC1_PHILOSOPHY)
    w("\n---\n\n")

    # -----------------------------------------------------------------------
    # Section 2 — Accepted / reviewable predicates
    # -----------------------------------------------------------------------
    w("## 2. Accepted and reviewable predicates\n\n")
    w(
        "Predicates with 0 guard violations and TP > 0. "
        "These satisfy the guard-clean criterion and are candidates for Codex runtime review.\n\n",
    )

    n_accepted_blocks = 0
    for bname in BLOCK_ORDER:
        bs = block_summary.get(bname, {})
        meta = BLOCK_META[bname]
        passed = bs.get("passed", [])
        if not passed:
            continue
        n_accepted_blocks += 1
        w(f"### {meta['short']} — `{bname}`\n\n")
        w(f"**Goal:** {meta['goal']}  \n")
        w(f"**Target sources:** {meta['targets']}  \n\n")
        for r in sorted(passed, key=lambda x: -x["tp"]):
            cov = f"{r['tp']}/{meta['n_targets']}"
            impl = ""
            pred = r["predicate"]
            if (bname == "room_bleed_false_tailsafe_block"
                    and "ter>0.35" in pred and "zcr>0.12" in pred):
                impl = "  **→ Implemented** as `roomBleedTailBlock` in `ModeRecommender.h` (Patch K-lite)."
            w(f"- `{pred}` — coverage {cov}, FP=0{impl}\n")
        n()
        w(f"**Notes:** {meta['outcome_note']}\n\n")

    if n_accepted_blocks == 0:
        w("_No predicates passed the guard-clean criterion in any block._\n\n")
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 3 — Deferred predicates
    # -----------------------------------------------------------------------
    w("## 3. Deferred predicates\n\n")
    w(
        "Blocks with guard-clean predicates but partial target coverage. "
        "Promising offline but not yet validated for runtime use.\n\n",
    )

    n_deferred = 0
    for bname in BLOCK_ORDER:
        bs = block_summary.get(bname, {})
        meta = BLOCK_META[bname]
        cat = bs.get("category", "")
        passed = bs.get("passed", [])
        if cat != "offline_promising_but_needs_more_sources" or not passed:
            continue
        n_deferred += 1
        best = max(passed, key=lambda r: r["tp"])
        cov = f"{best['tp']}/{meta['n_targets']}"
        w(f"### {meta['short']} — `{bname}`\n\n")
        w(f"**Best clean predicate:** `{best['predicate']}` — coverage {cov}, FP=0  \n")
        if len(passed) > 1:
            others = [r for r in passed if r["predicate"] != best["predicate"]]
            w(f"**Additional clean predicates ({len(others)}):** "
              + ", ".join(f"`{r['predicate']}`" for r in others) + "  \n")
        n()
        w(f"**Why deferred:** {meta['outcome_note']}  \n")
        n()
        w(
            f"**Path to promotion:** Acquire ≥ 3 additional independent sources from "
            f"the `{meta['family']}` family and re-run the guard-clean check. "
            f"If the clean predicate holds across the expanded set, promote to "
            f"Codex runtime review.  \n\n",
        )

    if n_deferred == 0:
        w("_No blocks are in the deferred state._\n\n")
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 4 — Rejected predicates
    # -----------------------------------------------------------------------
    w("## 4. Rejected predicates with guard violations\n\n")
    w(
        "These predicates fire on ≥ 1 guard source (sources that must not change routing). "
        "They are excluded from runtime consideration.\n\n",
    )
    w("| Block | Predicate | TP | Guard violations | Reason |\n")
    w("|---|---|---:|---|---|\n")
    n_rejected = 0
    for bname in BLOCK_ORDER:
        bs = block_summary.get(bname, {})
        meta = BLOCK_META[bname]
        for r in bs.get("failing", []):
            if not r["guard_violations"]:
                continue
            viols_fmt = r["guard_violations"].replace("|", ", ")
            reason = _rejection_reason(bname, r["guard_violations"])
            cov = f"{r['tp']}/{meta['n_targets']}"
            w(f"| {meta['short']} | `{r['predicate']}` | {cov} | {viols_fmt} | {reason} |\n")
            n_rejected += 1

    if n_rejected == 0:
        w("_No predicates were rejected due to guard violations._\n")
    n()
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 5 — Structural feature findings
    # -----------------------------------------------------------------------
    ds_thresh = s5f.get("block1_ds_threshold", 0.636)
    rbe_thresh = s5f.get("block2_rbe_threshold", 0.919)
    hfdb_thresh = s5f.get("block3_hfdb_threshold", -18.061)

    w("## 5. Structural feature findings from shallow-tree analysis\n\n")
    w(
        "Depth-3/4 trees (raw features only, no `rec_*`) were trained per block. "
        "Key splits inform future feature design but do not necessarily translate "
        "directly to safe runtime predicates without additional source validation.\n\n",
    )

    w(f"### Block 1 — `decay_slope` (ds ≤ {ds_thresh})\n\n")
    w(
        f"The depth-3 tree achieved 100% training accuracy on 11 sources using a single "
        f"split: `ds <= {ds_thresh}`. Both target sources fall below this threshold; "
        f"all 9 guard sources fall above it.\n\n",
    )
    w("| Source | Role | ds approx. | Tree side |\n")
    w("|---|---|---:|---|\n")
    w(f"| TS001f (target) | tail_heavy | 0.616 | ≤ {ds_thresh} → positive |\n")
    w(f"| TS005c (target) | tail_heavy | 0.592 | ≤ {ds_thresh} → positive |\n")
    w(f"| Guard sources (×9) | various | > {ds_thresh} | > {ds_thresh} → negative |\n")
    n()
    w(
        "> **Caution:** `telemetry_decay_slope_mean` is available as an offline telemetry\n"
        "> column. Whether a corresponding bounded runtime field exists in `FeatureState` must\n"
        "> be verified before proposing a `decaySlope`-based predicate for ModeRecommender.h.\n"
        "> Its physical interpretation (rate of spectral energy decay per frame) is meaningful\n"
        "> but must be checked for real-time-safe update semantics.\n\n",
    )

    w(f"### Block 2 — `resonance_band_energy` (rbe ≤ {rbe_thresh})\n\n")
    w(
        f"The tree used a single split at `rbe <= {rbe_thresh}` to achieve 100% training "
        f"accuracy on 10 sources. However, HH002a (guitar harmonics, Balanced desired) "
        f"has rbe = 0.919 — exactly at the decision boundary. This threshold cannot be "
        f"implemented safely without additional margin or a discriminating second feature.\n\n",
    )
    w("| Source | Desired mode | rbe | Tree prediction | Safe? |\n")
    w("|---|---|---:|---|---|\n")
    w(f"| VL002a, VL002c, VL003a | TailSafe | > {rbe_thresh} | TailSafe | ✓ |\n")
    w(f"| VL002b (cello drone) | TailSafe | ≈ 0.920 | TailSafe | ✓ (marginal) |\n")
    w(f"| HH002a (guitar harmonics) | Balanced | = 0.919 | boundary | ⚠ not safe |\n")
    n()
    w(
        "> **Finding:** Bowed sustain (VL002a/b/c, VL003a) and clean guitar harmonics (HH002a)\n"
        "> share the same scalar `rbe` profile. A new structural feature — harmonicity ratio,\n"
        "> partial stability index, or pitch continuity — is required to separate them.\n\n",
    )

    w(f"### Block 3 — `hf_air_to_hf_mid_energy_db` (hfdb ≤ {hfdb_thresh:.3f}) + `rbe`\n\n")
    w(
        f"The tree used a two-level split: `hfdb <= {hfdb_thresh:.3f}` then `rbe <= 0.835`. "
        "This is a valid offline separation but less interpretable than the predicate "
        "`sp<0.025 AND ter>0.35 AND zcr>0.12`, which uses three features with direct "
        "physical meaning and was chosen for implementation as Patch K-lite. "
        "The tree finding corroborates that RM003a has atypically low `hfdb` for a "
        "room-bleed source, consistent with the sp/ter/zcr interpretation.\n\n",
    )
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 6 — rec_* leakage rationale
    # -----------------------------------------------------------------------
    w(_SEC6_REC_LEAKAGE)
    w("\n---\n\n")

    # -----------------------------------------------------------------------
    # Section 7 — Report-ready rule table
    # -----------------------------------------------------------------------
    w("## 7. Complete rule candidate table\n\n")
    w(
        f"All {len(rows)} predicates across 3 blocks. "
        "Status, coverage, and runtime suitability are derived from the guard-clean criterion.\n\n",
    )
    w(
        "| Block | Predicate | Coverage | Guard violations | Status | Runtime suitability |\n"
        "|---|---|---|---|---|---|\n"
    )
    for bname in BLOCK_ORDER:
        bs = block_summary.get(bname, {})
        meta = BLOCK_META[bname]
        cat = bs.get("category", "")
        rt = RUNTIME_SUITABILITY.get(cat, cat)
        for r in bs.get("rules", []):
            cov = f"{r['tp']}/{meta['n_targets']}"
            viols = r["guard_violations"].replace("|", ", ") if r["guard_violations"] else "—"
            status = "✓ pass" if r["passed"] else "✗ fail"
            w(
                f"| {meta['short']} | `{r['predicate']}` | {cov} "
                f"| {viols} | {status} | {rt} |\n"
            )
    n()
    w("---\n\n")

    # -----------------------------------------------------------------------
    # Section 8 — Final conclusion
    # -----------------------------------------------------------------------
    w("## 8. Final conclusion\n\n")

    # --- Validation context ---
    pass_n   = metrics.get("pass_n")
    pass_d   = metrics.get("pass_d")
    pass_pct = metrics.get("pass_pct")
    guard_r  = metrics.get("guard_regressions")
    new_res  = metrics.get("new_residuals")
    fam_n    = metrics.get("family_pass_n")
    fam_d    = metrics.get("family_pass_d")
    loso     = metrics.get("loso_f_pct")

    def _fmt(v, fmt="{}", default="?"):
        return fmt.format(v) if v is not None else default

    w("### Validation context (53-source dataset)\n\n")
    w(
        "| Metric | Value | Target | Status |\n"
        "|---|---|---|---|\n"
    )
    pct_str = f"{_fmt(pass_pct, '{:.1f}')}%" if pass_pct is not None else "?"
    w(f"| Source-level pass rate | {_fmt(pass_n)}/{_fmt(pass_d)} = {pct_str} | ≥ 90% | FAIL |\n")
    w(f"| Guard regressions | {_fmt(guard_r)} | 0 | FAIL |\n")
    w(f"| New residuals | {_fmt(new_res)} | 0 | FAIL |\n")
    loso_str = f"{_fmt(loso, '{:.1f}')}%" if loso is not None else "?"
    w(f"| LOSO-F accuracy (14 folds) | {loso_str} | ≥ 80% | DIAGNOSTIC |\n")
    fam_str = f"{_fmt(fam_n)}/{_fmt(fam_d)}"
    w(f"| Family pass rate | {fam_str} | ≥ 12/14 | DIAGNOSTIC |\n")
    n()

    # --- Patch K-lite ---
    w("### Patch K-lite — accepted for review\n\n")
    w(
        "One guard-clean predicate covers the `room_bleed_false_tailsafe_block` target "
        "completely (1/1, 0 guard violations). It has been implemented in "
        "`Source/dsp/ModeRecommender.h` as a post-selection TailSafe-only block:\n\n",
    )
    w(
        "```cpp\n"
        "// Defined before mode selection — all fields are raw FeatureState floats\n"
        "const bool roomBleedTailBlock =\n"
        "    f.structurePersistence < 0.025f  // sp\n"
        "    && f.tailEnergyRatio > 0.35f     // ter\n"
        "    && f.zeroCrossingRate > 0.12f;   // zcr\n"
        "\n"
        "// Post-selection: only fires when TailSafe was already chosen\n"
        "if (rec.recommendedMode == ProcessingMode::TailSafe && roomBleedTailBlock)\n"
        "    rec.recommendedMode = ProcessingMode::Balanced;\n"
        "```\n\n",
    )
    w(
        "Analytical safety has been verified for RM003a (fires, sp=0.017), TS003 "
        "(safe, zcr=0.077 < 0.12), FB001b (safe, zcr=0.063 < 0.12), "
        "TS002a (safe, ter=0.326 < 0.35), and HS001 (pureBroadbandHiss override restores "
        "HissSafe for any frames momentarily reaching this block). "
        "Build verification and offline metric regeneration are the blocking next step "
        "before the pass/fail verdict in the metrics table is updated.\n\n",
    )

    # --- Full Patch K blocked ---
    w("### Full Patch K — blocked\n\n")
    w("The two rescue blocks remain deferred:\n\n")
    w(
        "**Block 1 (tail_heavy_hiss_zcr_rescue):** TS001f and TS005c occupy different "
        "sub-regions of feature space. No single predicate covers both without also firing "
        "on PR001a (drum kit). Two separate sub-case predicates exist (1/2 coverage each, "
        "0 guard violations) but each requires ≥ 3 additional independent sources "
        "from the `tail_heavy` family before runtime promotion is justified.  \n\n",
    )
    w(
        "**Block 2 (bowed_sustain_rescue):** VL002b (cello drone) is consistently missed "
        "by the best partial predicates (3/4 coverage). Any predicate achieving 4/4 "
        "coverage fires on HH002a (guitar harmonics, rbe=0.919), which shares scalar "
        "telemetry profiles with bowed-sustain sources across all available feature "
        "dimensions. A new structural feature is required.  \n\n",
    )

    # --- Future features ---
    w("### Future features needed to unblock remaining residuals\n\n")
    w(
        "| Feature | Class | Purpose | Residuals addressed |\n"
        "|---|---|---|---|\n"
        "| `mainsLineConcentration` (50/60 Hz harmonic concentration ratio) | D — DSP change | "
        "Separate true transformer hum from room resonance or broadband LF body | "
        "RM001, WA001b false HumSafe (Class D residuals) |\n"
        "| Harmonicity ratio / pitch continuity | D — DSP change | "
        "Separate bowed sustain from clean guitar harmonics at equal rbe | "
        "Block 2 bowed_sustain_rescue (VL002a/b/c, VL003a) |\n"
        "| `decay_slope` as runtime FeatureState field | C — new telemetry field | "
        "Enable ds-based predicate for tail_heavy sub-cases (TS001f, TS005c) | "
        "Block 1 sub-case promotion (if verified) |\n"
        "| Additional sources: ≥ 3 per sub-case | Acquisition | "
        "Validate existing sub-predicates for Block 1 across independent examples | "
        "Block 1 sub-case promotion |\n"
    )
    n()

    # --- Project summary ---
    w("### Project-level summary\n\n")
    w(
        "The offline rule extraction pipeline — predicate grid (3 blocks × 8 predicates), "
        "guard-clean evaluation, and shallow-tree structural analysis — "
        "successfully identified one runtime-safe predicate (Block 3, room_bleed guard). "
        "It identified two promising partial predicates (Blocks 1 and 2) that are not yet "
        "safe for runtime. It identified the guard-violation patterns that explain why "
        "naive scalar predicates fail for the bowed-sustain and tail-heavy residual groups.  \n\n"
        "The methodology — offline ML → predicate grid → guard-clean check → "
        "hand-translated C++ — is intact and extensible. The two primary constraints on "
        "further progress are: (1) source acquisition (26 Stage 2 sources still pending "
        "audio), and (2) one new structural feature in `FeatureExtractor` (harmonicity or "
        "pitch continuity) for the bowed-sustain case. Neither requires changes to the "
        "DSP backends or the audio callback structure.\n",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(L))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate graduation-report-ready rule extraction summary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--stage5f-md", type=Path, required=True,
        help="stage5f_raw_feature_separability.md",
    )
    parser.add_argument(
        "--guard-table", type=Path, required=True,
        help="stage5f_guard_candidate_table.csv",
    )
    parser.add_argument(
        "--metrics", type=Path, required=True,
        help="stage5_patch_j_validation_metrics.md",
    )
    parser.add_argument(
        "--output-md", type=Path, required=True,
        help="Output report path",
    )
    args = parser.parse_args(argv)

    for p in (args.stage5f_md, args.guard_table, args.metrics):
        if not p.exists():
            print(f"ERROR: input not found: {p}", file=sys.stderr)
            return 1

    print(f"Loading guard table: {args.guard_table}")
    rows = load_guard_table(args.guard_table)
    print(f"  {len(rows)} rule rows loaded")

    print(f"Parsing metrics: {args.metrics}")
    metrics = parse_metrics_md(args.metrics.read_text())
    print(f"  pass_rate={metrics.get('pass_n')}/{metrics.get('pass_d')}, "
          f"guard_regressions={metrics.get('guard_regressions')}, "
          f"new_residuals={metrics.get('new_residuals')}")

    print(f"Parsing Stage 5F report: {args.stage5f_md}")
    s5f = parse_stage5f_md(args.stage5f_md.read_text())
    print(f"  ds_threshold={s5f.get('block1_ds_threshold')}, "
          f"rbe_threshold={s5f.get('block2_rbe_threshold')}, "
          f"hfdb_threshold={s5f.get('block3_hfdb_threshold')}")

    print("Building block summary…")
    block_summary = build_block_summary(rows)
    for bname in BLOCK_ORDER:
        bs = block_summary.get(bname, {})
        print(f"  {bname}: {len(bs.get('passed',[]))} passed, "
              f"{len(bs.get('failing',[]))} failing, category={bs.get('category','?')}")

    print(f"Writing report: {args.output_md}")
    write_report(args.output_md, rows, block_summary, metrics, s5f)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
