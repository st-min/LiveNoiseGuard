#!/usr/bin/env python3
"""Rule-based next-batch candidate recommender.

Reads the joined or model-table CSV from a completed sweep and proposes the
next small candidate CSV, plus a markdown rationale.

Decision tree (no ML — pure rules):
  1. Metric prevalidation: if data is too sparse or metrics are missing,
     recommend diagnostic fix rather than more sweep candidates.
  2. Monotonicity check: if benefit increases monotonically with a parameter
     and guardrails pass, recommend midpoint refinement or axis extension.
  3. Guardrail violation: if any candidate violates a guardrail, recommend
     guard-source validation before further expansion.
  4. Scalar-like response: if all candidates produce near-identical output,
     the parameter axis has no effect — recommend a diagnostic axis instead.
  5. Diminishing returns: if benefit increase per step is falling, recommend
     a narrower refinement or an orthogonal axis.

Usage:
  python evaluation/parameter_search/scripts/recommend_next_batch.py \\
    --input     evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv \\
    --config    evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \\
    --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \\
    --output-csv next_batch.csv \\
    --output-md  next_batch_rationale.md \\
    [--axis threshold_db] \\
    [--benefit hf_hiss_active_reduction_db] \\
    [--cost dulling_index]
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_AXIS    = "threshold_db"
DEFAULT_BENEFIT = "summary_hf_hiss_active_reduction_db"
DEFAULT_COST    = "summary_dulling_index"

BENEFIT_BETTER  = "higher"   # higher = more noise reduction = better
COST_BETTER     = "lower"    # lower dulling = better

MIN_ROWS_FOR_MONOTONICITY = 2
SCALAR_BENEFIT_RANGE_THRESHOLD = 0.3   # dB range below which response is "scalar-like"
DIMINISHING_STEP_FRACTION     = 0.4   # marginal gain < 40% of first step → diminishing


# ── Utilities ─────────────────────────────────────────────────────────────────

def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _fmt(v: object) -> str:
    if isinstance(v, float) and np.isnan(v):
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


# ── Recommender logic ─────────────────────────────────────────────────────────

class Recommendation:
    def __init__(self) -> None:
        self.action: str = "none"
        self.rationale: list[str] = []
        self.candidates: list[dict] = []
        self.warnings: list[str] = []

    def add(self, line: str) -> None:
        self.rationale.append(line)

    def warn(self, line: str) -> None:
        self.warnings.append(line)

    def to_markdown(self, axis: str, benefit_col: str) -> str:
        lines = [
            "# Next-Batch Recommendation",
            "",
            f"**Action:** {self.action}",
            "",
            "## Rationale",
            "",
        ]
        for r in self.rationale:
            lines.append(f"- {r}")
        if self.warnings:
            lines += ["", "## Warnings", ""]
            for w in self.warnings:
                lines.append(f"- ⚠ {w}")
        if self.candidates:
            lines += ["", "## Proposed Candidates", ""]
            import csv, io
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(self.candidates[0].keys()))
            w.writeheader()
            w.writerows(self.candidates)
            lines.append("```csv")
            lines.append(buf.getvalue().strip())
            lines.append("```")
        return "\n".join(lines) + "\n"


def load_guardrails(path: Optional[Path]) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open() as fh:
        return json.load(fh)


def check_guardrails(df: pd.DataFrame, guardrails: dict) -> list[str]:
    """Return list of violated guardrail descriptions."""
    violations: list[str] = []
    guard_sources = guardrails.get("guard_sources", {})
    for guard_case, rules in guard_sources.items():
        case_df = df[df.get("case_id", pd.Series("", index=df.index)) == guard_case]
        if case_df.empty:
            continue
        for rule_key, threshold in rules.items():
            if rule_key.startswith("min_"):
                col = "summary_" + rule_key[4:]
                vals = _numeric(case_df, col)
                bad = vals.dropna()
                if not bad.empty and (bad < threshold).any():
                    violations.append(
                        f"{guard_case}/{rule_key}: min required {threshold}, "
                        f"got {bad.min():.3f}"
                    )
            elif rule_key.startswith("max_"):
                col = "summary_" + rule_key[4:]
                vals = _numeric(case_df, col)
                bad = vals.dropna()
                if not bad.empty and (bad > threshold).any():
                    violations.append(
                        f"{guard_case}/{rule_key}: max allowed {threshold}, "
                        f"got {bad.max():.3f}"
                    )
    return violations


def _next_candidate_id(config_df: pd.DataFrame, axis: str, value: float) -> str:
    stub = f"{axis.replace('_', '')}_{value:.1f}".replace("-", "m").replace(".", "p")
    return f"auto_{stub}_{uuid.uuid4().hex[:4]}"


def recommend(
    df: pd.DataFrame,
    config_df: pd.DataFrame,
    guardrails: dict,
    axis: str,
    benefit_col: str,
    cost_col: str,
) -> Recommendation:
    rec = Recommendation()

    # ── 1. Prevalidation: data completeness ───────────────────────────────────
    complete_mask = df.get("data_completeness", pd.Series("", index=df.index)) == "complete"
    complete_count = int(complete_mask.sum())
    total = len(df)
    if complete_count < MIN_ROWS_FOR_MONOTONICITY:
        rec.action = "fix_missing_data"
        rec.add(
            f"Only {complete_count}/{total} candidates have complete data. "
            "Run missing renders/evaluations before attempting next-batch recommendations."
        )
        if benefit_col not in df.columns:
            rec.add(f"Benefit column '{benefit_col}' is absent — evaluation may not have run.")
        return rec

    work = df[complete_mask].copy()

    # ── 2. Metric prevalidation: check benefit column range ───────────────────
    benefits = _numeric(work, benefit_col).dropna()
    if benefits.empty:
        rec.action = "fix_metric"
        rec.add(
            f"Benefit column '{benefit_col}' is all NaN for complete candidates. "
            "The evaluator may not have produced this metric. Check score_profile."
        )
        return rec

    # ── 3. Guardrail check ────────────────────────────────────────────────────
    violations = check_guardrails(work, guardrails)
    if violations:
        rec.action = "guard_source_validation"
        rec.add("Guardrail violation(s) detected. Validate guard-source renders before expanding sweep:")
        for v in violations:
            rec.add(f"  {v}")
        rec.warn(
            "Do not expand the parameter grid until guard-source violations are explained. "
            "A violation may indicate the parameter is too aggressive for musical content."
        )
        return rec

    # ── 4. Sort by axis parameter ─────────────────────────────────────────────
    axis_col = axis  # raw column from candidate config
    if axis_col not in work.columns:
        rec.action = "no_axis"
        rec.warn(f"Axis column '{axis_col}' not found in data. Cannot recommend next candidates.")
        return rec

    axis_vals = _numeric(work, axis_col).dropna()
    if len(axis_vals) < MIN_ROWS_FOR_MONOTONICITY:
        rec.action = "fix_missing_data"
        rec.add(f"Too few numeric values for axis '{axis_col}' ({len(axis_vals)}).")
        return rec

    work = work[_numeric(work, axis_col).notna()].copy()
    work["_axis_val"] = _numeric(work, axis_col)
    work = work.sort_values("_axis_val")

    axis_sorted = work["_axis_val"].values
    benefit_sorted = _numeric(work, benefit_col).values
    cost_sorted    = _numeric(work, cost_col).values if cost_col in work.columns else np.full(len(work), np.nan)

    # ── 5. Scalar-like check ──────────────────────────────────────────────────
    benefit_range = float(np.nanmax(benefit_sorted) - np.nanmin(benefit_sorted))
    if benefit_range < SCALAR_BENEFIT_RANGE_THRESHOLD:
        rec.action = "explore_orthogonal_axis"
        rec.add(
            f"Benefit range across axis '{axis_col}' is only {benefit_range:.3f} dB "
            f"(threshold {SCALAR_BENEFIT_RANGE_THRESHOLD} dB). "
            "The parameter has minimal effect on the benefit metric."
        )
        rec.add(
            "Recommend exploring an orthogonal axis (e.g., wet_mix, release_ms) "
            "or a diagnostic axis (e.g., block_size, latency comparison)."
        )
        rec.warn(
            "If listening notes confirm a perceptible difference despite the small metric range, "
            "the benefit metric may not be perceptually aligned — investigate metric calibration."
        )
        return rec

    # ── 6. Monotonicity check ─────────────────────────────────────────────────
    # Check if benefit is monotonically ordered along the axis
    diffs = np.diff(benefit_sorted)
    nonnans = diffs[~np.isnan(diffs)]
    monotone_increasing = bool((nonnans >= 0).all())
    monotone_decreasing = bool((nonnans <= 0).all())
    monotone = monotone_increasing or monotone_decreasing

    # Determine best observed candidate
    best_idx_in_sorted = int(np.nanargmax(benefit_sorted)) if BENEFIT_BETTER == "higher" else int(np.nanargmin(benefit_sorted))
    best_axis_val = float(axis_sorted[best_idx_in_sorted])
    best_benefit  = float(benefit_sorted[best_idx_in_sorted])

    if monotone:
        # Check for diminishing returns
        steps = np.abs(nonnans)
        if len(steps) >= 2 and steps[0] > 0 and steps[-1] / steps[0] < DIMINISHING_STEP_FRACTION:
            rec.action = "narrow_refinement"
            rec.add(
                f"Benefit is monotone along '{axis_col}' but marginal gain is diminishing "
                f"(last step {steps[-1]:.3f} dB vs first step {steps[0]:.3f} dB, "
                f"ratio {steps[-1]/steps[0]:.2f} < {DIMINISHING_STEP_FRACTION})."
            )
            rec.add(
                f"Best observed: {axis_col}={best_axis_val}, {benefit_col}={best_benefit:.3f} dB."
            )
            rec.add("Recommend narrowing refinement around the best value or stopping this axis.")
        elif monotone_increasing and not np.isnan(axis_sorted[-1]):
            # Benefit still increasing at upper bound — recommend next step
            step = float(np.median(np.diff(axis_sorted)))
            next_val = float(axis_sorted[-1]) + step
            rec.action = "extend_axis_upper"
            rec.add(
                f"Benefit increases monotonically with '{axis_col}'. "
                f"Upper bound not yet reached. Recommending next step: {axis_col}={next_val:.1f}."
            )
            rec.add(f"Current upper bound: {axis_sorted[-1]:.1f}, step: {step:.1f}.")
            # Build candidate row from the last config row
            template = config_df.iloc[-1].to_dict()
            cid = _next_candidate_id(config_df, axis, next_val)
            template.update({
                "candidate_id": cid,
                axis_col: next_val,
                "priority": "high",
                "reason": f"auto: monotone benefit extension, {axis_col}={next_val:.1f}",
            })
            rec.candidates.append(template)
        elif monotone_decreasing and not np.isnan(axis_sorted[0]):
            step = float(np.median(np.diff(axis_sorted)))
            next_val = float(axis_sorted[0]) - step
            rec.action = "extend_axis_lower"
            rec.add(
                f"Benefit increases as '{axis_col}' decreases (monotone decreasing). "
                f"Recommending next step below lower bound: {axis_col}={next_val:.1f}."
            )
            template = config_df.iloc[0].to_dict()
            cid = _next_candidate_id(config_df, axis, next_val)
            template.update({
                "candidate_id": cid,
                axis_col: next_val,
                "priority": "high",
                "reason": f"auto: monotone benefit extension, {axis_col}={next_val:.1f}",
            })
            rec.candidates.append(template)
    else:
        # Non-monotone: benefit peaks somewhere in the interior
        rec.action = "midpoint_refinement"
        rec.add(
            f"Benefit is non-monotone along '{axis_col}'. "
            f"Best at {axis_col}={best_axis_val} ({benefit_col}={best_benefit:.3f} dB)."
        )
        # Suggest midpoints around the best
        if best_idx_in_sorted > 0 and best_idx_in_sorted < len(axis_sorted) - 1:
            lo = float(axis_sorted[best_idx_in_sorted - 1])
            hi = float(axis_sorted[best_idx_in_sorted + 1])
            mid_lo = (lo + best_axis_val) / 2.0
            mid_hi = (best_axis_val + hi) / 2.0
            rec.add(
                f"Recommending midpoints: {mid_lo:.1f} and {mid_hi:.1f} "
                f"(neighbours: {lo:.1f} and {hi:.1f})."
            )
            for val in [mid_lo, mid_hi]:
                template = config_df.iloc[0].to_dict()
                cid = _next_candidate_id(config_df, axis, val)
                template.update({
                    "candidate_id": cid,
                    axis_col: round(val, 1),
                    "priority": "high",
                    "reason": f"auto: midpoint refinement near best, {axis_col}={val:.1f}",
                })
                rec.candidates.append(template)
        else:
            rec.add("Best is at a boundary — recommend checking if bounds need extending.")

    # Cost guard — add note if cost is elevated at best benefit
    if not np.isnan(cost_sorted[best_idx_in_sorted]):
        best_cost = float(cost_sorted[best_idx_in_sorted])
        max_cost  = float(np.nanmax(cost_sorted))
        if best_cost > 0.8 * max_cost and max_cost > 0:
            rec.warn(
                f"Best candidate has high '{cost_col}' = {best_cost:.3f} "
                f"(max observed = {max_cost:.3f}). "
                "Consider whether the benefit justifies the cost."
            )

    if not rec.rationale:
        rec.add("No specific recommendation derived from current data.")

    return rec


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input",      required=True, type=Path,
                        help="Joined CSV from ingest_sweep_results.py")
    parser.add_argument("--config",     required=True, type=Path,
                        help="Original candidate CSV (used as template for new rows)")
    parser.add_argument("--guardrails", type=Path, default=None,
                        help="Guardrails JSON")
    parser.add_argument("--output-csv", type=Path, default=None,
                        help="Write proposed next-batch candidates to this CSV")
    parser.add_argument("--output-md",  type=Path, default=None,
                        help="Write markdown rationale to this path")
    parser.add_argument("--axis",    default=DEFAULT_AXIS,
                        help=f"Parameter axis being swept (default: {DEFAULT_AXIS})")
    parser.add_argument("--benefit", default=DEFAULT_BENEFIT,
                        help=f"Benefit metric column (default: {DEFAULT_BENEFIT})")
    parser.add_argument("--cost",    default=DEFAULT_COST,
                        help=f"Cost metric column (default: {DEFAULT_COST})")
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")
    if not args.config.exists():
        sys.exit(f"Config not found: {args.config}")

    df        = pd.read_csv(args.input)
    config_df = pd.read_csv(args.config)
    guardrails = load_guardrails(args.guardrails)

    rec = recommend(df, config_df, guardrails, args.axis, args.benefit, args.cost)

    md = rec.to_markdown(args.axis, args.benefit)
    print(md)

    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md)
        print(f"Rationale: {args.output_md}", file=sys.stderr)

    if args.output_csv and rec.candidates:
        out = pd.DataFrame(rec.candidates)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
        print(f"Next batch: {args.output_csv}  ({len(out)} candidates)", file=sys.stderr)
    elif args.output_csv:
        print(f"No candidates proposed (action={rec.action}).", file=sys.stderr)


if __name__ == "__main__":
    main()
