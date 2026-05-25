#!/usr/bin/env python3
"""
final_evidence_pack.py — Generate graduation-report evidence pack from Stage 5 outputs.

Reads existing CSV/markdown outputs (no re-computation) and writes report-ready
tables plus optional PNG charts into final_evidence_pack/.

Usage:
    python3 final_evidence_pack.py \\
        --by-source   .../stage5_patch_j_validation_metrics_by_source.csv \\
        --metrics-md  .../stage5_patch_j_validation_metrics.md \\
        --guard-table .../stage5f_guard_candidate_table.csv \\
        --rec-summary .../product_broad_sweep_stage2_recommender_patch_j_summary.csv \\
        --final-report .../final_rule_extraction_report.md \\
        --output-dir  .../final_evidence_pack/
"""
from __future__ import annotations
import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DATE = "2026-05-19"

DATASET_SCOPE_CAVEAT = (
    "> **Dataset scope:** 53 of 79 planned Stage 2 sources (`audio_acquired=yes`). "
    "Synthetic derivative sources (tape-hiss variants, multi-part expansions of the "
    "same instrument session) are useful stress tests but **not** independent "
    "generalization evidence. Claims based on this dataset should be scoped "
    "accordingly in any report or presentation."
)

BLOCK_SHORT = {
    "tail_heavy_hiss_zcr_rescue":    "Block 1 — tail_heavy rescue",
    "bowed_sustain_rescue":           "Block 2 — bowed_sustain rescue",
    "room_bleed_false_tailsafe_block":"Block 3 — room_bleed block",
}

BLOCK_GOAL = {
    "tail_heavy_hiss_zcr_rescue":    "Rescue TailSafe for tail-heavy + hiss sources",
    "bowed_sustain_rescue":           "Rescue TailSafe for bowed-sustain sources",
    "room_bleed_false_tailsafe_block":"Block false TailSafe for room-bleed sources",
}

BLOCK_TARGETS = {
    "tail_heavy_hiss_zcr_rescue":    "TS001f, TS005c",
    "bowed_sustain_rescue":           "VL002a, VL002b, VL002c, VL003a",
    "room_bleed_false_tailsafe_block":"RM003a",
}

VIOLATION_NOTES = {
    "PR001A": "drum-kit room bleed (Balanced desired); elevated hl and zcr overlap tail-heavy sources",
    "HH002A": "guitar harmonics (Balanced desired); rbe=0.919 — identical to bowed-sustain scalar profile",
    "TR001A": "guitar bending clean (Balanced desired); broad td+zcr+hl predicate also fires on clean bends",
    "FB001B": "feedback bloom (TailSafe desired); sp=0.016 and ter=0.675 fall inside sp<0.025 AND ter>0.35",
    "TS003":  "distorted guitar drone (TailSafe desired); sp=0.008 and ter=0.747 — critical guard for Block 3",
    "TS002A": "sustain guitar (TailSafe desired); sp<0.025 and elevated zcr",
    "TS002B": "sustain guitar part 2 (TailSafe desired); same profile as TS002A",
}

SAFE_CLAIMS = [
    (
        "39/49 included/scope_limited sources route to desired mode",
        "79.6% source-level pass rate on 53-source rendered subset. "
        "Target is ≥ 90%; current rate reflects 26 sources still pending acquisition.",
    ),
    (
        "10/14 source families achieve ≥ 80% pass rate",
        "phrase_expression 4/4, transient_guard 7/7, feedback_bloom 2/2, "
        "sustain_tail 2/2, harmonic_drone 1/1, mixed_content 2/2, percussion 1/1, "
        "synth_pad 1/1, hum_guard 2/2, hiss_guard 5/6. Failing families: "
        "tail_heavy 7/9, bowed_sustain 1/5, room_bleed 1/3, ambient_texture 3/4.",
    ),
    (
        "Guard-clean criterion enforced on all 24 candidate predicates",
        "Any predicate with ≥ 1 guard violation is excluded from runtime. "
        "Of 24 candidates tested, 13 pass guard-clean (TP>0, violations=0); "
        "11 have guard violations and are rejected.",
    ),
    (
        "One guard-clean Block 3 predicate implemented as Patch K-lite",
        "`sp<0.025 AND ter>0.35 AND zcr>0.12` — TP=1/1, 0 guard violations. "
        "Implemented in ModeRecommender.h as `roomBleedTailBlock`. "
        "Safety verified analytically for RM003a, TS003, FB001b, TS002a, HS001.",
    ),
    (
        "LOSO-F validation run across 14 source families",
        "Leave-One-Source-Family-Out accuracy: 71.9% average (14 folds, depth-4 tree). "
        "Guard false-positive check is the primary safety output; accuracy is a diagnostic.",
    ),
    (
        "rec_* leakage excluded from primary rule inputs",
        "Recommender output columns (rec_tailsafe_rate, rec_tail_risk_rate, etc.) "
        "are excluded from predicate inputs. Using them creates circular dependency "
        "and training data leakage. All accepted predicates use raw telemetry features only.",
    ),
    (
        "Offline ML-to-C++ discipline maintained throughout",
        "offline shallow tree → hand-reviewed predicate → bounded float C++ expression. "
        "No trained model objects in the audio thread at any stage.",
    ),
]

DO_NOT_CLAIM = [
    (
        "The 53-source dataset provides independent generalization evidence",
        "Several sources are synthetic derivatives (tape-hiss variants of existing "
        "clips, multi-part expansions of same session). The 79.6% pass rate is a "
        "diagnostic on the current rendered subset, not a generalization claim.",
    ),
    (
        "71.9% LOSO-F accuracy proves the rule system generalizes",
        "LOSO-F folds hold out one source family at a time (often 1–3 sources). "
        "With only 14 families, each fold has high variance. This is a structural "
        "diagnostic, not a reliable generalization estimate.",
    ),
    (
        "Block 1 or Block 2 predicates are ready for runtime",
        "Block 1 covers only 1/2 targets (no single predicate covers both without "
        "violating PR001a). Block 2 covers 3/4 targets (VL002b missed); any 4/4 "
        "predicate fires on HH002a. Neither block is runtime-safe.",
    ),
    (
        "Patch K-lite resolves the guard regression fully",
        "RM003a no longer routes TailSafe on offline analysis. Build verification "
        "and offline metric regeneration are still pending before the FAIL verdict "
        "for guard regressions is updated.",
    ),
    (
        "The 53-source pass rate is a final product quality metric",
        "The dataset is 53/79 of the planned Stage 2 target. 26 sources remain "
        "pending audio acquisition. Final claims require the complete dataset.",
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_by_source(path: Path) -> list[dict[str, Any]]:
    rows = load_csv(path)
    out = []
    for r in rows:
        r["_pass"] = r.get("pass", "").strip().lower() == "yes"
        try:
            r["_ts_margin"] = float(r.get("tailsafe_margin", "") or "nan")
        except ValueError:
            r["_ts_margin"] = float("nan")
        try:
            r["_ts_rate"] = float(r.get("rec_tailsafe_rate", "") or "nan")
        except ValueError:
            r["_ts_rate"] = float("nan")
        try:
            r["_conf"] = float(r.get("rec_confidence_mean", "") or "nan")
        except ValueError:
            r["_conf"] = float("nan")
        out.append(r)
    return out


def load_guard_table(path: Path) -> list[dict[str, Any]]:
    rows = load_csv(path)
    out = []
    for r in rows:
        r["_pass"] = r.get("pass", "").strip().lower() == "true"
        try:
            r["_tp"] = int(r.get("tp", 0))
        except ValueError:
            r["_tp"] = 0
        try:
            r["_fp"] = int(r.get("fp", 0))
        except ValueError:
            r["_fp"] = 0
        r["_violations"] = [v.strip() for v in r.get("guard_violations", "").split("|") if v.strip()]
        out.append(r)
    return out


def parse_metrics_md(text: str) -> dict[str, Any]:
    m: dict[str, Any] = {}
    # pass rate
    hit = re.search(r"(\d+)/(\d+)\s*=\s*([\d.]+)%\s*\[FAIL\]", text)
    if hit:
        m["pass_n"] = int(hit.group(1))
        m["pass_d"] = int(hit.group(2))
        m["pass_pct"] = float(hit.group(3))
    # guard regressions
    hit = re.search(r"\*\*(\d+) guard regression", text)
    if hit:
        m["guard_regressions"] = int(hit.group(1))
    # new residuals
    hit = re.search(r"\*\*(\d+) NEW residual", text)
    if hit:
        m["new_residuals"] = int(hit.group(1))
    # loso-f
    hit = re.search(r"LOSO-F average accuracy.*?:\s*([\d.]+)%", text)
    if hit:
        m["loso_f_pct"] = float(hit.group(1))
    # family pass
    hit = re.search(r"Families with.*?:\s*(\d+)/(\d+)", text)
    if hit:
        m["fam_pass_n"] = int(hit.group(1))
        m["fam_pass_d"] = int(hit.group(2))
    # dataset
    hit = re.search(r"audio_acquired=yes\s*\|\s*(\d+)", text)
    if hit:
        m["n_acquired"] = int(hit.group(1))
    return m


def load_rec_summary_deduped(path: Path) -> dict[str, dict[str, str]]:
    """Deduplicate by case_id, keeping the first row (the validation candidate)."""
    rows = load_csv(path)
    seen: dict[str, dict[str, str]] = {}
    for r in rows:
        cid = r.get("case_id", "")
        if cid and cid not in seen:
            seen[cid] = r
    return seen


# ─────────────────────────────────────────────────────────────────────────────
# Table writers
# ─────────────────────────────────────────────────────────────────────────────

def md_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep)    + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def write_index(out_dir: Path, metrics: dict, n_sources: int, has_charts: bool) -> None:
    lines = [
        f"# AmpReturnNoiseFix — Graduation Evidence Pack",
        f"",
        f"**Generated:** {DATE}  ",
        f"**Source dataset:** {n_sources} sources (Stage 2 rendered subset of 79 planned)  ",
        f"**Pipeline stage:** Stage 5 (Patch J validation + Stage 5F rule extraction)",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"---",
        f"",
        f"## Aggregate Metrics",
        f"",
        f"| Metric | Value | Target | Status |",
        f"|---|---|---|---|",
    ]
    if "pass_n" in metrics:
        pct = f"{metrics.get('pass_pct', 0):.1f}%"
        lines.append(f"| Source-level pass rate | {metrics['pass_n']}/{metrics['pass_d']} = {pct} | ≥ 90% | **FAIL** |")
    if "guard_regressions" in metrics:
        status = "**FAIL**" if metrics["guard_regressions"] > 0 else "PASS"
        lines.append(f"| Guard regressions | {metrics['guard_regressions']} | 0 | {status} |")
    if "new_residuals" in metrics:
        lines.append(f"| New residuals (vs known) | {metrics['new_residuals']} | 0 | **FAIL** |")
    if "loso_f_pct" in metrics:
        lines.append(f"| LOSO-F accuracy | {metrics['loso_f_pct']:.1f}% | ≥ 80% | DIAGNOSTIC |")
    if "fam_pass_n" in metrics:
        lines.append(f"| Family pass rate | {metrics['fam_pass_n']}/{metrics['fam_pass_d']} | ≥ 12/14 | DIAGNOSTIC |")
    lines += [
        f"",
        f"---",
        f"",
        f"## Contents",
        f"",
        f"| File | Description |",
        f"|---|---|",
        f"| [mode_distribution_table.md](mode_distribution_table.md) | Mode routing counts by family |",
        f"| [source_outcome_table.md](source_outcome_table.md) | Per-source pass/fail with routing details |",
        f"| [residual_failure_table.md](residual_failure_table.md) | Failing sources with root-cause classification |",
        f"| [rule_extraction_table.md](rule_extraction_table.md) | All 24 candidate predicates with guard-clean status |",
        f"| [guard_violation_table.md](guard_violation_table.md) | Rejected predicates — guard violation details |",
        f"| [report_claims_table.md](report_claims_table.md) | Safe claims and do-not-claim sections |",
    ]
    if has_charts:
        lines += [
            f"| [mode_distribution_bar.png](mode_distribution_bar.png) | Mode routing bar chart |",
            f"| [family_pass_rate.png](family_pass_rate.png) | Pass rate by source family |",
            f"| [rule_predicate_status.png](rule_predicate_status.png) | Predicate status per block |",
            f"| [tailsafe_margin_watchlist.png](tailsafe_margin_watchlist.png) | TailSafe margin for fragile sources |",
        ]
    lines += [
        f"",
        f"---",
        f"",
        f"## Usage Notes",
        f"",
        f"- All tables are derived from existing CSV/markdown outputs. No re-computation.",
        f"- Synthetic derivative sources (tape-hiss variants, multi-part expansions) are",
        f"  included in counts but **labeled** in source_outcome_table.md.",
        f"- Pass/fail in source_outcome_table.md uses the source-level modal routing label,",
        f"  not per-frame accuracy.",
        f"- `rec_*` columns (recommender output rates) appear in source_outcome_table.md",
        f"  as context only. They are not used as rule inputs (see report_claims_table.md).",
    ]
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mode_distribution(out_dir: Path, by_source: list[dict]) -> None:
    # Overall count
    mode_counts: dict[str, int] = defaultdict(int)
    mode_pass: dict[str, int] = defaultdict(int)
    family_data: dict[str, dict] = defaultdict(lambda: {"total": 0, "pass": 0, "modes": defaultdict(int)})

    included = [r for r in by_source if r.get("scope_status", "") in ("included", "scope_limited")]
    for r in included:
        m = r.get("modal_rec_mode", "?")
        mode_counts[m] += 1
        if r["_pass"]:
            mode_pass[m] += 1
        fam = r.get("stage2_family", "?")
        family_data[fam]["total"] += 1
        if r["_pass"]:
            family_data[fam]["pass"] += 1
        family_data[fam]["modes"][m] += 1

    lines = [
        f"# Mode Distribution Table",
        f"",
        f"**Generated:** {DATE}",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"## Overall Modal Routing Distribution",
        f"",
        f"Included and scope-limited sources only (n={len(included)}).",
        f"",
    ]
    modes_sorted = sorted(mode_counts.keys(), key=lambda x: -mode_counts[x])
    hdr = ["Mode", "Count", "Passing", "Pass rate", "% of included"]
    rows = []
    for m in modes_sorted:
        cnt = mode_counts[m]
        p = mode_pass[m]
        pct_pass = f"{100 * p / cnt:.0f}%" if cnt else "—"
        pct_total = f"{100 * cnt / len(included):.0f}%" if included else "—"
        rows.append([m, str(cnt), str(p), pct_pass, pct_total])
    lines.append(md_table(hdr, rows))
    lines += [
        f"",
        f"## Pass Rate by Source Family",
        f"",
        f"Families with ≥ 80% pass rate are marked ✓; others ✗.",
        f"",
    ]
    fam_rows = []
    for fam in sorted(family_data.keys()):
        d = family_data[fam]
        n = d["total"]
        p = d["pass"]
        pct = 100 * p / n if n else 0
        mark = "✓" if pct >= 80 else "✗"
        dominant_mode = max(d["modes"], key=lambda m: d["modes"][m]) if d["modes"] else "?"
        fam_rows.append([f"{mark} {fam}", str(n), str(p), f"{pct:.0f}%", dominant_mode])
    lines.append(md_table(["Family", "Sources", "Passing", "Pass rate", "Dominant mode"], fam_rows))
    lines += [
        f"",
        f"## Deferred Sources (excluded from pass rate)",
        f"",
    ]
    deferred = [r for r in by_source if r.get("scope_status", "") == "deferred"]
    if deferred:
        d_rows = [[r.get("case_id", ""), r.get("stage2_family", ""), r.get("modal_rec_mode", ""), r.get("desired_mode_primary", "")] for r in deferred]
        lines.append(md_table(["Source", "Family", "Actual mode", "Desired"], d_rows))
    else:
        lines.append("_(none)_")
    (out_dir / "mode_distribution_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_source_outcome(out_dir: Path, by_source: list[dict]) -> None:
    lines = [
        f"# Source Outcome Table",
        f"",
        f"**Generated:** {DATE}",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"> Columns: **ts_rate** = rec_tailsafe_rate; **margin** = TailSafe margin over Balanced;",
        f"> **conf** = mean recommendation confidence; **flags** = fragility/classification flags.",
        f"> Sources marked `(synth)` are synthetic derivatives (tape-hiss variants or multi-part",
        f"> expansions of the same session); they count toward coverage but not independent generalization.",
        f"",
    ]
    hdr = ["Source", "Family", "Scope", "Desired", "Actual", "Pass", "ts_rate", "margin", "conf", "Flags"]

    def _synth_mark(cid: str) -> str:
        # tape-hiss variants end in _tapehiss; they're synthetic
        if "_tapehiss" in cid:
            return " (synth)"
        # part02/03/04 siblings when a part01 exists — conservative check
        if re.search(r"_part0[2-9]", cid):
            return " (synth)"
        if re.search(r"_part[1-9][0-9]", cid):
            return " (synth)"
        # _fx suffix (VL003a is VL001 with flanger effect)
        if "_fx" in cid:
            return " (synth)"
        return ""

    def _fmt_f(v: float) -> str:
        if v != v:  # nan check
            return "—"
        return f"{v:.3f}"

    rows = []
    for r in sorted(by_source, key=lambda x: (x.get("stage2_family", ""), x.get("case_id", ""))):
        cid = r.get("case_id", "")
        mark = _synth_mark(cid)
        p = "✓" if r["_pass"] else "✗"
        scope = r.get("scope_status", "")
        scope_short = scope[:8]
        flags = []
        rc = r.get("residual_classification", "").strip()
        ff = r.get("fragility_flags", "").strip()
        if rc:
            flags.append(rc[:60] + ("…" if len(rc) > 60 else ""))
        if ff:
            flags.append(ff)
        flag_str = "; ".join(flags) if flags else "—"
        rows.append([
            f"`{cid}`{mark}",
            r.get("stage2_family", ""),
            scope_short,
            r.get("desired_mode_primary", ""),
            r.get("modal_rec_mode", ""),
            p,
            _fmt_f(r["_ts_rate"]),
            _fmt_f(r["_ts_margin"]),
            _fmt_f(r["_conf"]),
            flag_str,
        ])
    lines.append(md_table(hdr, rows))
    lines += [
        f"",
        f"## Summary Counts",
        f"",
    ]
    incl = [r for r in by_source if r.get("scope_status", "") in ("included", "scope_limited")]
    n_pass = sum(1 for r in incl if r["_pass"])
    n_fail = len(incl) - n_pass
    synth = [r for r in incl if _synth_mark(r.get("case_id", ""))]
    lines += [
        f"- Included / scope-limited: **{len(incl)}** sources",
        f"- Passing: **{n_pass}** ({100 * n_pass / len(incl):.1f}%)" if incl else "",
        f"- Failing: **{n_fail}**",
        f"- Synthetic derivative sources (in count above): **{len(synth)}**",
        f"- Deferred (excluded from pass rate): **{len(by_source) - len(incl)}**",
    ]
    (out_dir / "source_outcome_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_residuals(out_dir: Path, by_source: list[dict]) -> None:
    lines = [
        f"# Residual Failure Table",
        f"",
        f"**Generated:** {DATE}",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"Sources that route to a different mode than desired (pass=no), "
        f"restricted to included and scope-limited sources.",
        f"",
    ]
    residuals = [
        r for r in by_source
        if not r["_pass"] and r.get("scope_status", "") in ("included", "scope_limited")
    ]

    # Group by classification type
    known: list[dict] = []
    new_r: list[dict] = []
    for r in residuals:
        rc = r.get("residual_classification", "").strip()
        if rc and "NEW RESIDUAL" not in rc:
            known.append(r)
        else:
            new_r.append(r)

    if known:
        lines += [f"## Known Residuals ({len(known)})", f""]
        hdr = ["Source", "Family", "Desired", "Actual", "Classification"]
        rows = [[
            f"`{r.get('case_id', '')}`",
            r.get("stage2_family", ""),
            r.get("desired_mode_primary", ""),
            r.get("modal_rec_mode", ""),
            r.get("residual_classification", "")[:120],
        ] for r in known]
        lines += [md_table(hdr, rows), ""]

    if new_r:
        lines += [f"## New Residuals ({len(new_r)}) — Require Investigation", f""]
        hdr = ["Source", "Family", "Desired", "Actual", "ts_rate", "margin"]
        rows = [[
            f"`{r.get('case_id', '')}`",
            r.get("stage2_family", ""),
            r.get("desired_mode_primary", ""),
            r.get("modal_rec_mode", ""),
            f"{r['_ts_rate']:.3f}" if r["_ts_rate"] == r["_ts_rate"] else "—",
            f"{r['_ts_margin']:.3f}" if r["_ts_margin"] == r["_ts_margin"] else "—",
        ] for r in new_r]
        lines += [md_table(hdr, rows), ""]

    lines += [
        f"## Root-Cause Summary",
        f"",
        f"| Root cause | Sources | Notes |",
        f"|---|---|---|",
        f"| false HumSafe (Class D — needs `mainsLineConcentration`) | RM001, WA001b | Room/broadband LF elevates humRatio; no runtime fix without new DSP feature |",
        f"| scope_limited TailSafe (ambientTailHissMemoryRescue) | HH001b | hissLevel insufficient for HissSafe; documented scope gap |",
        f"| false TailSafe (room bleed — Patch K-lite pending) | RM003a | Resolved offline by Patch K-lite; build verification pending |",
        f"| false Balanced (bowed sustain — Block 2 blocked) | VL002a, VL002b, VL002c, VL003a | Blocked: any 4/4 predicate fires on HH002a |",
        f"| false Balanced (tail-heavy + hiss — Block 1 partial) | TS001f, TS005c | Two sub-cases in different feature regions; 1/2 coverage each |",
    ]
    (out_dir / "residual_failure_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rule_extraction(out_dir: Path, guard_rows: list[dict]) -> None:
    lines = [
        f"# Rule Extraction Table — Stage 5F",
        f"",
        f"**Generated:** {DATE}",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"> **Guard-clean criterion:** TP > 0 AND guard violations = 0.",
        f"> Any predicate with ≥ 1 guard violation is excluded from runtime regardless of TP.",
        f"",
    ]

    blocks = ["tail_heavy_hiss_zcr_rescue", "bowed_sustain_rescue", "room_bleed_false_tailsafe_block"]
    for blk in blocks:
        blk_rows = [r for r in guard_rows if r.get("block", "") == blk]
        n_pass = sum(1 for r in blk_rows if r["_pass"])
        n_fail = len(blk_rows) - n_pass
        impl_note = ""
        if blk == "room_bleed_false_tailsafe_block":
            impl_note = " **→ One predicate implemented as Patch K-lite.**"

        lines += [
            f"## {BLOCK_SHORT.get(blk, blk)}",
            f"",
            f"**Goal:** {BLOCK_GOAL.get(blk, '')}  ",
            f"**Targets:** {BLOCK_TARGETS.get(blk, '')}  ",
            f"**Guard-clean:** {n_pass}/{len(blk_rows)} predicates pass  ",
            f"**Outcome:** {blk_rows[0].get('category', '') if blk_rows else ''}  ",
            f"{impl_note}",
            f"",
        ]

        hdr = ["Predicate", "Coverage", "FP", "Guard violations", "Pass", "Runtime status"]
        rows = []
        for r in blk_rows:
            tp = r.get("tp", "")
            fp = r.get("fp", "")
            viols = r.get("guard_violations", "").strip() or "—"
            passed = "✓" if r["_pass"] else "✗"
            cat = r.get("category", "")
            if cat == "ready_for_codex_runtime_review":
                rt = "✓ runtime-safe"
            elif cat == "offline_promising_but_needs_more_sources":
                rt = "⚠ more sources needed"
            else:
                rt = "✗ guard violation"
            rows.append([f"`{r.get('predicate', '')}`", str(tp), str(fp), viols, passed, rt])
        lines += [md_table(hdr, rows), ""]

    # Implementation detail for Patch K-lite
    lines += [
        f"## Implemented Predicate (Patch K-lite)",
        f"",
        f"```cpp",
        f"const bool roomBleedTailBlock =",
        f"    f.structurePersistence < 0.025f  // sp",
        f"    && f.tailEnergyRatio > 0.35f     // ter",
        f"    && f.zeroCrossingRate > 0.12f;   // zcr",
        f"",
        f"if (rec.recommendedMode == ProcessingMode::TailSafe && roomBleedTailBlock)",
        f"    rec.recommendedMode = ProcessingMode::Balanced;",
        f"```",
        f"",
        f"Post-selection position: after `interNotePhraseOverSelection`, before `pureBroadbandHiss` override.",
    ]
    (out_dir / "rule_extraction_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_guard_violations(out_dir: Path, guard_rows: list[dict]) -> None:
    lines = [
        f"# Guard Violation Table — Rejected Predicates",
        f"",
        f"**Generated:** {DATE}",
        f"",
        f"> These predicates were rejected because they fire on ≥ 1 guard source",
        f"> (a source whose routing must not be altered). They are listed here",
        f"> to document WHY naive scalar predicates fail, which informs future",
        f"> feature design requirements.",
        f"",
    ]
    rejected = [r for r in guard_rows if not r["_pass"] and r["_violations"]]
    blocks = ["tail_heavy_hiss_zcr_rescue", "bowed_sustain_rescue", "room_bleed_false_tailsafe_block"]
    for blk in blocks:
        blk_rej = [r for r in rejected if r.get("block", "") == blk]
        if not blk_rej:
            continue
        lines += [f"## {BLOCK_SHORT.get(blk, blk)}", f""]
        hdr = ["Predicate", "TP", "FP", "Violated guard(s)", "Why guard fires"]
        rows = []
        for r in blk_rej:
            viols = r["_violations"]
            why_parts = [VIOLATION_NOTES.get(v.upper(), v) for v in viols]
            why = "; ".join(why_parts)
            rows.append([
                f"`{r.get('predicate', '')}`",
                str(r["_tp"]),
                str(r["_fp"]),
                ", ".join(viols),
                why[:160] + ("…" if len(why) > 160 else ""),
            ])
        lines += [md_table(hdr, rows), ""]

    lines += [
        f"## What Guard Violations Tell Us",
        f"",
        f"| Violation pattern | Implication |",
        f"|---|---|",
        f"| HH002a (rbe=0.919) violated by Block 2 4/4 predicates | Bowed sustain and clean guitar harmonics share the same scalar rbe. A new structural feature (harmonicity ratio, pitch continuity) is required. |",
        f"| PR001a violated by the one Block 1 predicate that covers both targets | TS001f and TS005c occupy different sub-regions; no single predicate covers both without also matching drum-kit room bleed. |",
        f"| TS003 and FB001b violated by Block 3 predicates missing zcr guard | Adding `zcr>0.12` cleanly excludes both (zcr=0.077 and 0.063 respectively). |",
        f"| TS002a/b violated by broad Block 3 zcr predicates | TS002a has sp<0.025 and elevated zcr; the zcr guard must be paired with ter>0.35 to avoid catching sustain guitar. |",
    ]
    (out_dir / "guard_violation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report_claims(out_dir: Path, metrics: dict) -> None:
    lines = [
        f"# Report Claims Table",
        f"",
        f"**Generated:** {DATE}",
        f"",
        f"> This table defines what can and cannot be claimed in the graduation report",
        f"> based on the 53-source Stage 2 rendered subset.",
        f"",
        DATASET_SCOPE_CAVEAT,
        f"",
        f"---",
        f"",
        f"## Safe Claims",
        f"",
        f"The following claims are supported by the current evidence and are appropriate",
        f"for the graduation report and presentation.",
        f"",
    ]
    hdr = ["Claim", "Evidence"]
    rows = [[f"**{c}**", e] for c, e in SAFE_CLAIMS]
    lines += [md_table(hdr, rows), "", "---", ""]
    lines += [
        f"## Do Not Claim",
        f"",
        f"The following claims are **not** supported by the current evidence",
        f"and must not appear in the graduation report without additional qualification.",
        f"",
    ]
    rows_no = [[f"**Do not claim:** {c}", f"**Why not:** {e}"] for c, e in DO_NOT_CLAIM]
    lines += [md_table(["Statement", "Reason"], rows_no), "", "---", ""]
    lines += [
        f"## Reporting Language Guide",
        f"",
        f"| Avoid | Use instead |",
        f"|---|---|",
        f"| \"79.6% accuracy\" | \"79.6% source-level pass rate on the 53-source rendered subset\" |",
        f"| \"the system generalizes across sources\" | \"the system routes correctly on the 53-source Stage 2 partial dataset\" |",
        f"| \"Patch K resolves the guard regression\" | \"Patch K-lite addresses RM003a offline; build verification pending\" |",
        f"| \"ML-derived rules improve performance\" | \"one offline-derived predicate (Block 3) was implemented after guard-clean validation\" |",
        f"| \"LOSO-F proves generalization\" | \"LOSO-F (71.9%, 14 folds) is a structural diagnostic; variance is high at this scale\" |",
        f"| \"the recommender is validated\" | \"the recommender is evaluated on the 53-source subset; 26 sources are still pending\" |",
    ]
    (out_dir / "report_claims_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Optional charts (matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

def make_charts(out_dir: Path, by_source: list[dict], guard_rows: list[dict]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[charts] matplotlib not available — skipping PNG output", file=sys.stderr)
        return False

    included = [r for r in by_source if r.get("scope_status", "") in ("included", "scope_limited")]
    COL_PASS   = "#4CAF50"
    COL_FAIL   = "#E53935"
    COL_GUARD  = "#FF9800"
    COL_PART   = "#FFB74D"

    # ── 1. Mode distribution bar chart ────────────────────────────────────────
    mode_order = ["TailSafe", "Balanced", "HumSafe", "HissSafe"]
    mode_pass: dict[str, int] = defaultdict(int)
    mode_fail: dict[str, int] = defaultdict(int)
    for r in included:
        m = r.get("modal_rec_mode", "?")
        if m not in mode_order:
            mode_order.append(m)
        if r["_pass"]:
            mode_pass[m] += 1
        else:
            mode_fail[m] += 1

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(mode_order))
    p_vals = [mode_pass.get(m, 0) for m in mode_order]
    f_vals = [mode_fail.get(m, 0) for m in mode_order]
    ax.bar(x, p_vals, label="Passing", color=COL_PASS)
    ax.bar(x, f_vals, bottom=p_vals, label="Failing", color=COL_FAIL)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mode_order, fontsize=10)
    ax.set_ylabel("Sources")
    ax.set_title("Modal Routing Distribution — 53-source subset\n(included + scope_limited)", fontsize=10)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "mode_distribution_bar.png", dpi=120)
    plt.close(fig)

    # ── 2. Family pass rate horizontal bar chart ───────────────────────────────
    fam_data: dict[str, dict] = defaultdict(lambda: {"n": 0, "p": 0})
    for r in included:
        fam = r.get("stage2_family", "?")
        fam_data[fam]["n"] += 1
        if r["_pass"]:
            fam_data[fam]["p"] += 1

    fams_sorted = sorted(fam_data.keys(), key=lambda f: fam_data[f]["p"] / max(fam_data[f]["n"], 1))
    pct_vals = [100 * fam_data[f]["p"] / max(fam_data[f]["n"], 1) for f in fams_sorted]
    colors = [COL_PASS if v >= 80 else (COL_PART if v >= 50 else COL_FAIL) for v in pct_vals]

    fig, ax = plt.subplots(figsize=(7, max(4, len(fams_sorted) * 0.4)))
    y = range(len(fams_sorted))
    ax.barh(list(y), pct_vals, color=colors)
    ax.axvline(80, color="#888", linestyle="--", linewidth=1, label="80% target")
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{f} ({fam_data[f]['p']}/{fam_data[f]['n']})" for f in fams_sorted], fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Pass rate (%)")
    ax.set_title("Pass Rate by Source Family", fontsize=10)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "family_pass_rate.png", dpi=120)
    plt.close(fig)

    # ── 3. Rule predicate status per block ────────────────────────────────────
    blocks = ["tail_heavy_hiss_zcr_rescue", "bowed_sustain_rescue", "room_bleed_false_tailsafe_block"]
    block_labels = ["Block 1\ntail_heavy", "Block 2\nbowed_sustain", "Block 3\nroom_bleed"]
    pass_c, guardviol_c, other_fail_c = [], [], []
    for blk in blocks:
        blk_rows = [r for r in guard_rows if r.get("block", "") == blk]
        pass_c.append(sum(1 for r in blk_rows if r["_pass"]))
        guardviol_c.append(sum(1 for r in blk_rows if not r["_pass"] and r["_violations"]))
        other_fail_c.append(sum(1 for r in blk_rows if not r["_pass"] and not r["_violations"]))

    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(blocks))
    ax.bar(x, pass_c,      label="Guard-clean (pass)",       color=COL_PASS)
    ax.bar(x, guardviol_c, bottom=pass_c, label="Guard violation (fail)", color=COL_FAIL)
    ax.bar(x, other_fail_c, bottom=[p + g for p, g in zip(pass_c, guardviol_c)],
           label="Other fail", color=COL_PART)
    ax.set_xticks(list(x))
    ax.set_xticklabels(block_labels, fontsize=9)
    ax.set_ylabel("Predicate count")
    ax.set_title("Rule Predicate Status per Block", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "rule_predicate_status.png", dpi=120)
    plt.close(fig)

    # ── 4. TailSafe margin watchlist ──────────────────────────────────────────
    watchlist_ids = {
        "TS001c_guitar_ambient_tail_part03",
        "TS003_distorted_guitar_drone",
        "VL001_violin_long_note_flanger",
        "TR001b_guitar_bending_noise",
        "TS001b_guitar_ambient_tail_part02",
        "TS001f_steel_string_room_decay",
        "VL002b_cello_drone",
    }
    watch_rows = [r for r in by_source if r.get("case_id", "") in watchlist_ids]
    watch_rows.sort(key=lambda r: r["_ts_margin"] if r["_ts_margin"] == r["_ts_margin"] else -99)

    labels_w = [r.get("case_id", "").replace("_guitar_", "_gt_").replace("_violin_", "_vl_")[:32] for r in watch_rows]
    margins  = [r["_ts_margin"] if r["_ts_margin"] == r["_ts_margin"] else 0.0 for r in watch_rows]
    bar_colors = []
    for r, m in zip(watch_rows, margins):
        if not r["_pass"]:
            bar_colors.append(COL_FAIL)
        elif abs(m) < 0.02:
            bar_colors.append(COL_GUARD)
        else:
            bar_colors.append(COL_PASS)

    fig, ax = plt.subplots(figsize=(8, max(4, len(watch_rows) * 0.5)))
    y = range(len(watch_rows))
    ax.barh(list(y), margins, color=bar_colors)
    ax.axvline(0, color="#666", linewidth=0.8)
    ax.axvline(0.03, color="#888", linestyle="--", linewidth=1, label="margin=0.03 (critical)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels_w, fontsize=8)
    ax.set_xlabel("TailSafe margin (rec_tailsafe_rate − rec_balanced_rate)")
    ax.set_title("TailSafe Margin Watchlist", fontsize=10)
    ax.legend(fontsize=8)
    patches = [
        mpatches.Patch(color=COL_PASS,  label="Pass"),
        mpatches.Patch(color=COL_GUARD, label="Fragile (margin < 0.03)"),
        mpatches.Patch(color=COL_FAIL,  label="Fail"),
    ]
    ax.legend(handles=patches, fontsize=8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "tailsafe_margin_watchlist.png", dpi=120)
    plt.close(fig)

    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def default_path(base: Path, name: str) -> Path:
    return base / name


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    reports   = repo_root / "evaluation" / "parameter_search" / "reports"

    ap = argparse.ArgumentParser(description="Generate graduation evidence pack")
    ap.add_argument("--by-source",   default=str(reports / "stage5_patch_j_validation_metrics_by_source.csv"))
    ap.add_argument("--metrics-md",  default=str(reports / "stage5_patch_j_validation_metrics.md"))
    ap.add_argument("--guard-table", default=str(reports / "stage5f_guard_candidate_table.csv"))
    ap.add_argument("--rec-summary", default=str(reports / "product_broad_sweep_stage2_recommender_patch_j_summary.csv"))
    ap.add_argument("--final-report",default=str(reports / "final_rule_extraction_report.md"))
    ap.add_argument("--output-dir",  default=str(reports / "final_evidence_pack"))
    args = ap.parse_args(argv)

    # ── Load inputs ───────────────────────────────────────────────────────────
    print(f"[load] by-source: {args.by_source}")
    by_source = load_by_source(Path(args.by_source))
    print(f"       {len(by_source)} sources loaded")

    print(f"[load] guard-table: {args.guard_table}")
    guard_rows = load_guard_table(Path(args.guard_table))
    print(f"       {len(guard_rows)} predicate rows loaded")

    print(f"[load] metrics-md: {args.metrics_md}")
    metrics_text = Path(args.metrics_md).read_text(encoding="utf-8")
    metrics = parse_metrics_md(metrics_text)
    print(f"       parsed: {metrics}")

    # rec_summary and final_report loaded but used only for reference/context
    print(f"[load] rec-summary: {args.rec_summary}")
    rec_summary = load_rec_summary_deduped(Path(args.rec_summary))
    print(f"       {len(rec_summary)} unique case_ids in recommender summary")

    # ── Create output directory ───────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[out] writing to: {out_dir}")

    # ── Generate tables ───────────────────────────────────────────────────────
    print("[write] report_claims_table.md")
    write_report_claims(out_dir, metrics)

    print("[write] mode_distribution_table.md")
    write_mode_distribution(out_dir, by_source)

    print("[write] source_outcome_table.md")
    write_source_outcome(out_dir, by_source)

    print("[write] residual_failure_table.md")
    write_residuals(out_dir, by_source)

    print("[write] rule_extraction_table.md")
    write_rule_extraction(out_dir, guard_rows)

    print("[write] guard_violation_table.md")
    write_guard_violations(out_dir, guard_rows)

    # ── Optional charts ───────────────────────────────────────────────────────
    print("[charts] attempting matplotlib charts...")
    has_charts = make_charts(out_dir, by_source, guard_rows)

    # ── Index (last, so it knows whether charts were made) ────────────────────
    print("[write] index.md")
    write_index(out_dir, metrics, len(by_source), has_charts)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n[done] Generated files in {out_dir}:")
    for f in sorted(out_dir.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:45s}  {size_kb:6.1f} KB")

    return 0


if __name__ == "__main__":
    sys.exit(main())
