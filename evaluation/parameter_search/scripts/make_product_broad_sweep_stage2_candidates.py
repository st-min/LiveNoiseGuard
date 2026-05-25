#!/usr/bin/env python3
"""Generate executable render candidate CSV for Stage 2 Patch J validation sweep.

Reads:
    evaluation/parameter_search/configs/product_broad_sweep_stage2_patch_j_validation.csv
    (policy/label CSV — NOT a run_parameter_batch config)

Writes:
    evaluation/parameter_search/configs/product_broad_sweep_stage2_patch_j_candidates.csv
    (executable render config — pass to run_parameter_batch.py --config)

By default only rows with audio_acquired=yes are emitted.
Pass --include-tbd to also include audio_acquired=tbd rows (new sources pending acquisition).

Usage:
    python3 evaluation/parameter_search/scripts/make_product_broad_sweep_stage2_candidates.py
    python3 evaluation/parameter_search/scripts/make_product_broad_sweep_stage2_candidates.py --include-tbd
    python3 evaluation/parameter_search/scripts/make_product_broad_sweep_stage2_candidates.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROUND_ID = "round_31_product_broad_sweep_stage2"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "evaluation" / "parameter_search" / "configs"

DEFAULT_LABELS = _CONFIGS_DIR / "product_broad_sweep_stage2_patch_j_validation.csv"
DEFAULT_OUTPUT = _CONFIGS_DIR / "product_broad_sweep_stage2_patch_j_candidates.csv"

# Fields required by candidate_schema.md (required + parameter fields)
SCHEMA_COLS: list[str] = [
    "candidate_id", "round_id", "case_id", "source_role",
    "mode", "wet_mix", "threshold_db", "release_ms", "high_band_gain_db",
    "render_name", "priority", "score_profile", "reason",
]

VALID_MODES: frozenset[str] = frozenset({"humsafe", "hisssafe", "tailsafe", "balanced"})

# patch_j_expected_mode label → render mode string
MODE_MAP: dict[str, str] = {
    "HumSafe":  "humsafe",
    "HissSafe": "hisssafe",
    "TailSafe": "tailsafe",
    "Balanced": "balanced",
}

# Default render parameters per mode (Stage 1 conventions)
MODE_PARAMS: dict[str, dict[str, object]] = {
    "humsafe":  {"wet_mix": 0.70, "threshold_db": -42.0, "release_ms": "hold", "high_band_gain_db":   0.0},
    "hisssafe": {"wet_mix": 0.88, "threshold_db": -38.0, "release_ms": "hold", "high_band_gain_db": -20.0},
    "tailsafe": {"wet_mix": 0.70, "threshold_db": -42.0, "release_ms": "hold", "high_band_gain_db":  -3.0},
    "balanced": {"wet_mix": 0.70, "threshold_db": -42.0, "release_ms": "hold", "high_band_gain_db":  -3.0},
}

# Stage 2 families whose TailSafe candidates use the shoegaze score profile
# (layered/drone/ambient sources — matches Stage 1 convention for TS003, FB001, SP001, VC001, WA001)
_SHOEGAZE_FAMILIES: frozenset[str] = frozenset({
    "feedback_bloom", "harmonic_drone", "synth_pad", "ambient_texture",
})

# Families whose Balanced candidates use the transient score profile
_TRANSIENT_FAMILIES: frozenset[str] = frozenset({
    "transient_guard", "phrase_expression",
})


def _short_case(case_id: str) -> str:
    """Return the lowercase prefix of a case_id (segment before first underscore).

    Examples:
        TS001c_guitar_ambient_tail_part03  →  ts001c
        VL002a_viola_long_bow              →  vl002a
    """
    return case_id.split("_")[0].lower()


def _score_profile(mode: str, stage2_family: str, expression_priority: str) -> str:
    """Derive score_profile string for a candidate."""
    if mode == "hisssafe":
        return "hiss"
    if mode == "humsafe":
        return "hum"
    if mode == "tailsafe":
        return "shoegaze" if stage2_family in _SHOEGAZE_FAMILIES else "tail"
    # balanced
    if stage2_family in _TRANSIENT_FAMILIES:
        return "transient"
    if expression_priority == "tail":
        return "tail"
    if stage2_family == "hiss_guard":
        return "hiss"
    return "default"


def _source_role(stage2_family: str, guard_role: str) -> str:
    _SUFFIXES: dict[str, str] = {
        "positive_control": "positive_ctrl",
        "negative_guard":   "guard",
        "ambiguous":        "ambiguous",
        "scope_limited":    "scope_limited",
        "deferred":         "deferred",
    }
    return f"{stage2_family}_{_SUFFIXES.get(guard_role, guard_role)}"


def _priority(label_confidence: str) -> str:
    return {"high": "high", "medium": "medium"}.get(label_confidence.strip(), "low")


def _primary_reason(mode: str, stage2_family: str, guard_role: str, expected_mode_raw: str) -> str:
    _ROLE_DESC: dict[str, str] = {
        "positive_control": "positive control",
        "negative_guard":   "guard",
        "ambiguous":        "ambiguous",
        "scope_limited":    "scope-limited",
        "deferred":         "deferred",
    }
    role_desc = _ROLE_DESC.get(guard_role, guard_role)
    return (
        f"Patch J validation ({role_desc}): {mode} on {stage2_family}; "
        f"expected routing {expected_mode_raw} under Patch J runtime."
    )


def _cmp_reason(stage2_family: str, guard_role: str, primary_mode: str) -> str:
    return (
        f"Patch J validation: Balanced comparison on {stage2_family} ({guard_role}); "
        f"check mode differential vs {primary_mode} primary candidate."
    )


def row_to_candidates(row: dict[str, str]) -> list[dict[str, object]]:
    """Return one or two candidate rows for a single label row.

    Comparison candidates are added conservatively (task spec Section 6):
    - TailSafe expected + positive_control + high/medium priority → add Balanced comparison
    - HissSafe expected (any guard_role) → add Balanced comparison
    - HumSafe expected or Balanced expected → primary candidate only
    """
    case_id = row["case_id"].strip()
    short = _short_case(case_id)
    stage2_family = row["stage2_family"].strip()
    guard_role = row["guard_role"].strip()
    label_confidence = row["label_confidence"].strip()
    expression_priority = row["expression_priority"].strip()
    expected_mode_raw = row["patch_j_expected_mode"].strip()

    mode = MODE_MAP[expected_mode_raw]   # caller guarantees key is valid
    params = MODE_PARAMS[mode]
    priority = _priority(label_confidence)
    source_role = _source_role(stage2_family, guard_role)
    score_prof = _score_profile(mode, stage2_family, expression_priority)

    primary: dict[str, object] = {
        "candidate_id":      f"{short}_{mode}_patchj_val",
        "round_id":          ROUND_ID,
        "case_id":           case_id,
        "source_role":       source_role,
        "mode":              mode,
        "wet_mix":           params["wet_mix"],
        "threshold_db":      params["threshold_db"],
        "release_ms":        params["release_ms"],
        "high_band_gain_db": params["high_band_gain_db"],
        "render_name":       f"{mode}_patchj_val.wav",
        "priority":          priority,
        "score_profile":     score_prof,
        "reason":            _primary_reason(mode, stage2_family, guard_role, expected_mode_raw),
    }

    candidates: list[dict[str, object]] = [primary]

    # Comparison candidate: Balanced render for differential evaluation
    add_cmp = (
        (mode == "tailsafe" and guard_role == "positive_control" and priority in ("high", "medium"))
        or mode == "hisssafe"
    )
    if add_cmp:
        bal_params = MODE_PARAMS["balanced"]
        cmp: dict[str, object] = {
            "candidate_id":      f"{short}_balanced_patchj_cmp",
            "round_id":          ROUND_ID,
            "case_id":           case_id,
            "source_role":       f"{stage2_family}_balanced_cmp",
            "mode":              "balanced",
            "wet_mix":           bal_params["wet_mix"],
            "threshold_db":      bal_params["threshold_db"],
            "release_ms":        bal_params["release_ms"],
            "high_band_gain_db": bal_params["high_band_gain_db"],
            "render_name":       "balanced_patchj_cmp.wav",
            "priority":          "low",
            "score_profile":     score_prof,  # inherit primary's profile for consistent comparison
            "reason":            _cmp_reason(stage2_family, guard_role, mode),
        }
        candidates.append(cmp)

    return candidates


def validate_candidates(candidates: list[dict[str, object]]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    for cand in candidates:
        cid = str(cand.get("candidate_id", ""))
        if cid in seen_ids:
            errors.append(f"Duplicate candidate_id: {cid!r}")
        seen_ids.add(cid)
        if str(cand.get("mode", "")) not in VALID_MODES:
            errors.append(f"Invalid mode {cand.get('mode')!r} in {cid!r}")
        if not cand.get("round_id"):
            errors.append(f"Empty round_id in {cid!r}")
        for col in SCHEMA_COLS:
            if col not in cand:
                errors.append(f"Missing schema column {col!r} in {cid!r}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Stage 2 Patch J validation render candidates from policy labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--include-tbd",
        action="store_true",
        help="Also emit rows with audio_acquired=tbd (default: skip — audio not yet acquired).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
        metavar="PATH",
        help="Path to Stage 2 policy/label CSV. Default: %(default)s",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="PATH",
        help="Path for the executable candidate CSV. Default: %(default)s",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary without writing output file.",
    )
    args = parser.parse_args(argv)

    labels_path: Path = args.labels
    output_path: Path = args.output

    if not labels_path.exists():
        print(f"ERROR: labels CSV not found: {labels_path}", file=sys.stderr)
        return 1

    with open(labels_path, newline="") as f:
        all_rows = list(csv.DictReader(f))

    if not all_rows:
        print("ERROR: labels CSV is empty.", file=sys.stderr)
        return 1

    # Filter by audio_acquired
    if args.include_tbd:
        filtered = all_rows
        n_skipped = 0
    else:
        filtered = [r for r in all_rows if r.get("audio_acquired", "").strip() == "yes"]
        n_skipped = len(all_rows) - len(filtered)

    # Generate candidates, warning and skipping rows with unknown modes
    candidates: list[dict[str, object]] = []
    n_mode_skipped = 0
    for row in filtered:
        expected_mode_raw = row.get("patch_j_expected_mode", "").strip()
        if expected_mode_raw not in MODE_MAP:
            print(
                f"WARNING: skipping {row.get('case_id', '?')!r} — "
                f"unrecognised patch_j_expected_mode {expected_mode_raw!r}",
                file=sys.stderr,
            )
            n_mode_skipped += 1
            continue
        candidates.extend(row_to_candidates(row))

    # Validate
    errors = validate_candidates(candidates)
    if errors:
        print("VALIDATION ERRORS:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    # Summary
    mode_counts: Counter[str] = Counter(str(c["mode"]) for c in candidates)
    n_primary = sum(1 for c in candidates if str(c["candidate_id"]).endswith("_patchj_val"))
    n_cmp = sum(1 for c in candidates if str(c["candidate_id"]).endswith("_patchj_cmp"))

    print(f"Stage 2 Patch J candidate generation complete.")
    print(f"  Labels CSV:               {labels_path}")
    print(f"  Labels read:              {len(all_rows)}")
    print(f"  Skipped (audio=tbd):      {n_skipped}")
    if n_mode_skipped:
        print(f"  Skipped (unknown mode):   {n_mode_skipped}")
    print(f"  Labels processed:         {len(filtered) - n_mode_skipped}")
    print(f"  Primary candidates:       {n_primary}")
    print(f"  Comparison candidates:    {n_cmp}")
    print(f"  Total candidates written: {len(candidates)}")
    print(f"  Mode distribution:")
    for mode in sorted(mode_counts):
        print(f"    {mode}: {mode_counts[mode]}")
    print(f"  Output: {output_path}")

    if args.dry_run:
        print("  [dry-run] Output file not written.")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEMA_COLS)
        writer.writeheader()
        writer.writerows(candidates)

    return 0


if __name__ == "__main__":
    sys.exit(main())
