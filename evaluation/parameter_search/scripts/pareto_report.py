#!/usr/bin/env python3
"""Generate a simple Pareto/guardrail report for parameter-search results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a small dataframe as a GitHub-flavored markdown table.

    Avoids pandas.to_markdown so the offline scripts do not require the optional tabulate
    package. This is intentionally minimal and suited for compact reports.
    """
    if df.empty:
        return "_No rows._"

    def fmt(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            if pd.isna(value):
                return ""
            return format(float(value), floatfmt)
        if pd.isna(value):
            return ""
        return str(value).replace("\n", " ")

    headers = [str(c) for c in df.columns]
    rows = [[fmt(v) for v in row] for row in df.to_numpy()]
    widths = []
    for idx, header in enumerate(headers):
        cells = [row[idx] for row in rows]
        widths.append(max([len(header), *(len(c) for c in cells)]))

    def render_row(values: list[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(values)) + " |"

    lines = [
        render_row(headers),
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def numeric(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def is_dominated(benefit: pd.Series, cost: pd.Series, idx: int) -> bool:
    b = benefit.iloc[idx]
    c = cost.iloc[idx]
    if pd.isna(b) or pd.isna(c):
        return False
    for j in range(len(benefit)):
        if j == idx:
            continue
        bj = benefit.iloc[j]
        cj = cost.iloc[j]
        if pd.isna(bj) or pd.isna(cj):
            continue
        if bj >= b and cj <= c and (bj > b or cj < c):
            return True
    return False


def load_guardrails(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text())


def guardrail_flags(df: pd.DataFrame, guardrails: dict) -> pd.Series:
    flags = []
    wet_tol = guardrails.get("actual_wet_mix_tolerance")
    guard_sources = guardrails.get("guard_sources", {})

    wet_error = numeric(df, "actual_wet_mix_error")
    harmonic = numeric(df, "summary_harmonic_energy_retention_score")
    transient = numeric(df, "summary_transient_retention_score")
    dulling = numeric(df, "summary_dulling_index")
    hf_reduction = numeric(df, "summary_hf_hiss_active_reduction_db")

    for i, row in df.iterrows():
        row_flags = []
        if wet_tol is not None and pd.notna(wet_error.loc[i]) and abs(wet_error.loc[i]) > float(wet_tol):
            row_flags.append("actual_wet_mismatch")

        source_rules = guard_sources.get(str(row.get("case_id")), {})
        min_harm = source_rules.get("min_harmonic_energy_retention_score")
        min_trans = source_rules.get("min_transient_retention_score")
        max_dulling = source_rules.get("max_dulling_index")
        max_guard_reduction = source_rules.get("max_hf_hiss_active_reduction_db_for_guard")

        if min_harm is not None and pd.notna(harmonic.loc[i]) and harmonic.loc[i] < float(min_harm):
            row_flags.append("guard_harmonic_loss")
        if min_trans is not None and pd.notna(transient.loc[i]) and transient.loc[i] < float(min_trans):
            row_flags.append("guard_transient_loss")
        if max_dulling is not None and pd.notna(dulling.loc[i]) and dulling.loc[i] > float(max_dulling):
            row_flags.append("guard_dulling")
        if max_guard_reduction is not None and pd.notna(hf_reduction.loc[i]) and hf_reduction.loc[i] > float(max_guard_reduction):
            row_flags.append("guard_unwanted_hf_reduction")
        flags.append(";".join(row_flags))

    return pd.Series(flags, index=df.index)


def compute_metric_listening_disagreement(df: pd.DataFrame) -> pd.Series:
    """Flag candidates where the listening score and the objective metric diverge.

    metric_underreports: listener heard clear hiss reduction but metric shows < 0.5 dB.
    metric_overreports: listener heard no benefit but metric shows >= 2.0 dB.
    """
    if "hiss_reduction_audible_0_5" not in df.columns:
        return pd.Series("", index=df.index)
    listening = pd.to_numeric(df["hiss_reduction_audible_0_5"], errors="coerce")
    benefit = numeric(df, "summary_hf_hiss_active_reduction_db")
    results = []
    for i in df.index:
        ls = listening.loc[i] if i in listening.index else np.nan
        ms = benefit.loc[i] if i in benefit.index else np.nan
        if pd.isna(ls) or pd.isna(ms):
            results.append("")
        elif ls >= 4 and ms < 0.5:
            results.append("metric_underreports")
        elif ls <= 1 and ms >= 2.0:
            results.append("metric_overreports")
        else:
            results.append("")
    return pd.Series(results, index=df.index)


def prevalidation_section(df: pd.DataFrame, guardrails: dict) -> str:
    """Check whether the primary metric responds to the wet-mix range before trusting it."""
    pre = guardrails.get("prevalidation", {})
    if not pre:
        return ""
    low_id = pre.get("low_wet_candidate_id")
    high_id = pre.get("high_wet_candidate_id")
    expected_delta = float(pre.get("expected_min_metric_delta_db", 0.5))
    metric_col = "summary_hf_hiss_active_reduction_db"

    lines = ["## Prevalidation: Metric Responsiveness Check\n"]

    if "candidate_id" not in df.columns:
        lines.append("Cannot run prevalidation: `candidate_id` column not found.\n")
        return "\n".join(lines) + "\n"

    low_rows = df[df["candidate_id"].astype(str) == str(low_id)]
    high_rows = df[df["candidate_id"].astype(str) == str(high_id)]

    if low_rows.empty or high_rows.empty:
        missing = []
        if low_rows.empty:
            missing.append(f"`{low_id}`")
        if high_rows.empty:
            missing.append(f"`{high_id}`")
        lines.append(
            f"Prevalidation candidates {', '.join(missing)} are not part of this candidate config.\n"
        )
        lines.append(
            "They may exist in an earlier round table. "
            "The metric responsiveness check will run if they are included in the input CSV.\n"
        )
        return "\n".join(lines) + "\n"

    low_val = (
        pd.to_numeric(low_rows[metric_col].iloc[0], errors="coerce")
        if metric_col in low_rows.columns
        else np.nan
    )
    high_val = (
        pd.to_numeric(high_rows[metric_col].iloc[0], errors="coerce")
        if metric_col in high_rows.columns
        else np.nan
    )

    if pd.isna(low_val) or pd.isna(high_val):
        lines.append(
            f"Cannot compute delta: `{metric_col}` is missing for one or both "
            "prevalidation candidates.\n"
        )
        return "\n".join(lines) + "\n"

    delta = high_val - low_val
    lines.append(f"- `{low_id}` — {metric_col}: **{low_val:.3f} dB**")
    lines.append(f"- `{high_id}` — {metric_col}: **{high_val:.3f} dB**")
    lines.append(f"- Delta: **{delta:.3f} dB** (expected minimum: {expected_delta} dB)\n")

    if delta >= expected_delta:
        lines.append("**PASS** — metric is responsive to wet-mix change.\n")
    else:
        lines.append("**FAIL** — metric delta is below the expected minimum.\n")
        lines.append(
            "If listening confirms a clear improvement at high wet, the metric is not "
            "perceptually aligned. Fix or replace `hf_hiss_active_reduction_db` before "
            "using it as the primary optimization objective.\n"
        )

    return "\n".join(lines) + "\n"


def guardrail_violations_section(df: pd.DataFrame) -> str:
    if "guardrail_flags" not in df.columns:
        return ""
    violated = df[df["guardrail_flags"].astype(str) != ""].copy()
    lines = ["## Guardrail Violations\n"]
    if violated.empty:
        lines.append("No guardrail violations.\n")
    else:
        cols = [c for c in ["candidate_id", "case_id", "wet_mix", "guardrail_flags"] if c in violated.columns]
        lines.append(markdown_table(violated[cols]))
        lines.append("")
        lines.append(
            "**These candidates must not be used for rule extraction until violations are "
            "reviewed.** Determine whether the regression is within measurement noise or "
            "represents a real expression cost.\n"
        )
    return "\n".join(lines) + "\n"


def listening_recommendations_section(df: pd.DataFrame, ranked: pd.DataFrame) -> str:
    lines = [
        "## Recommended Listening Candidates\n",
        "Listen to these candidates *after* reviewing objective metrics. "
        "Do not audition all candidates.\n",
        "Listening is a pass/fail gate and metric-falsification check — not a score weight.\n",
    ]

    if "candidate_id" not in ranked.columns:
        lines.append("candidate_id column not present; cannot generate recommendations.\n")
        return "\n".join(lines) + "\n"

    reasons: dict[str, str] = {}

    # Best on Pareto frontier per case
    if "pareto_frontier" in ranked.columns:
        frontier = ranked[ranked["pareto_frontier"].astype(bool)]
        if "case_id" in frontier.columns and not frontier.empty:
            for _, group in frontier.groupby("case_id"):
                best = group.sort_values("pareto_benefit", ascending=False).head(1)
                for cid in best["candidate_id"]:
                    reasons[str(cid)] = "pareto_frontier_best_benefit"
        else:
            for cid in frontier["candidate_id"].head(2):
                reasons[str(cid)] = "pareto_frontier_best_benefit"

    # Guardrail suspects
    if "guardrail_flags" in ranked.columns:
        flagged = ranked[ranked["guardrail_flags"].astype(str) != ""]
        for cid in flagged["candidate_id"]:
            if str(cid) not in reasons:
                reasons[str(cid)] = "guardrail_flag"

    # Near dose-response knee: candidate where benefit steps most between adjacent wet values
    if all(c in ranked.columns for c in ("wet_mix", "pareto_benefit", "case_id")):
        wet_numeric = pd.to_numeric(ranked["wet_mix"], errors="coerce")
        for _case_id, group in ranked.assign(_wet_num=wet_numeric).groupby("case_id"):
            grp = group.sort_values("_wet_num")
            if len(grp) >= 2:
                deltas = grp["pareto_benefit"].diff().abs()
                if deltas.notna().any():
                    knee_loc = deltas.idxmax()
                    cid = grp.loc[knee_loc, "candidate_id"] if pd.notna(knee_loc) else None
                    if cid is not None and str(cid) not in reasons:
                        reasons[str(cid)] = "near_dose_response_knee"

    if not reasons:
        lines.append("No candidates selected — data may be missing for all candidates.\n")
        return "\n".join(lines) + "\n"

    selected = ranked[ranked["candidate_id"].astype(str).isin(reasons)].copy()
    selected["listen_reason"] = selected["candidate_id"].astype(str).map(reasons)
    cols = [
        c for c in [
            "candidate_id", "case_id", "wet_mix", "pareto_benefit",
            "pareto_frontier", "guardrail_flags", "listen_reason",
        ]
        if c in selected.columns
    ]
    lines.append(markdown_table(selected[cols], floatfmt=".3f"))
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--guardrails", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    guardrails = load_guardrails(args.guardrails)

    benefit = numeric(df, "summary_hf_hiss_active_reduction_db", 0.0)
    dulling = numeric(df, "summary_dulling_index", 0.0).clip(lower=0)
    harm_loss = (100.0 - numeric(df, "summary_harmonic_energy_retention_score", 100.0)).clip(lower=0)
    trans_loss = (100.0 - numeric(df, "summary_transient_retention_score", 100.0)).clip(lower=0)
    hf_loss = (100.0 - numeric(df, "summary_hf_energy_retention", 100.0)).clip(lower=0)
    cost = dulling + harm_loss + trans_loss + hf_loss

    df["pareto_benefit"] = benefit
    df["pareto_cost"] = cost
    df["pareto_frontier"] = [not is_dominated(benefit, cost, i) for i in range(len(df))]
    df["guardrail_flags"] = guardrail_flags(df, guardrails)
    df["metric_listening_disagreement"] = compute_metric_listening_disagreement(df)

    sort_cols = ["pareto_frontier", "guardrail_flags", "pareto_benefit"]
    ranked = df.sort_values(sort_cols, ascending=[False, True, False])

    columns = [
        "candidate_id",
        "case_id",
        "wet_mix",
        "telemetry_actual_wet_mix_mean",
        "wet_mix_check",
        "data_completeness",
        "ready_for_listening",
        "summary_hf_hiss_active_reduction_db",
        "summary_hf_energy_retention",
        "summary_dulling_index",
        "summary_harmonic_energy_retention_score",
        "summary_transient_retention_score",
        "pareto_cost",
        "pareto_frontier",
        "guardrail_flags",
        "metric_listening_disagreement",
    ]
    columns = [c for c in columns if c in ranked.columns]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        f.write("# Parameter Search Pareto Report\n\n")
        f.write(
            "Generated from joined parameter-search results. Does not replace listening "
            "validation; selects candidates worth listening to.\n\n"
        )

        pre_text = prevalidation_section(df, guardrails)
        if pre_text:
            f.write(pre_text)

        f.write("## Ranked Candidates\n\n")
        f.write(markdown_table(ranked[columns], floatfmt=".3f"))
        f.write("\n\n")

        f.write(guardrail_violations_section(ranked))

        f.write(listening_recommendations_section(df, ranked))

    print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
