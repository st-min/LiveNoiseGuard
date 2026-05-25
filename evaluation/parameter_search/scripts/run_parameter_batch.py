#!/usr/bin/env python3
"""Full offline parameter-search pipeline: render → evaluate → ingest → Pareto report.

Example (hiss threshold sweep, high-priority candidates only):

  python evaluation/parameter_search/scripts/run_parameter_batch.py \
    --config    evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \
    --renderer  build/Release/AmpReturnNoiseFix_Renderer \
    --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
    --score-profile hiss \
    --priority  high \
    --eval-root .

Steps executed:
  1. batch_render.py   — renders each candidate WAV + telemetry CSV
  2. run_expression_eval.py — scores each render vs reference
  3. ingest_sweep_results.py — joins candidate config, scores, and telemetry
  4. pareto_report.py  — generates Pareto report from joined table

Pass --dry-run to print all sub-commands without executing.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent
EVAL_DIR    = SCRIPTS_DIR.parent.parent  # evaluation/

EVAL_SCRIPT = SCRIPTS_DIR.parent.parent / "run_expression_eval.py"


def run(cmd: list[str], dry_run: bool) -> None:
    print("RUN  " + " ".join(str(c) for c in cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        sys.exit(f"Step failed (exit {result.returncode})")


def _run_eval_step(
    eval_root: Path,
    config: Path,
    renders_dir: Path,
    results_dir: Path,
    telemetry_dir: Path,
    python_executable: str,
    default_profile: str,
    dry_run: bool,
) -> None:
    """Run the expression evaluator, respecting per-case score_profile if present."""
    try:
        import pandas as pd
        config_df = pd.read_csv(config)
    except Exception:
        config_df = None

    has_per_case = (
        config_df is not None
        and "score_profile" in config_df.columns
        and config_df["score_profile"].notna().any()
        and config_df["score_profile"].astype(str).str.strip().ne("").any()
    )

    def _eval_cmd(input_root: Path, output_root: Path, profile: str, recursive: bool) -> list[str]:
        cmd = [
            python_executable, str(EVAL_SCRIPT),
            "--input-root",    str(input_root),
            "--output-root",   str(output_root),
            "--telemetry-root", str(telemetry_dir),
            "--reference-name", "reference.wav",
            "--score-profile",  profile,
        ]
        if recursive:
            cmd.append("--recursive")
        return cmd

    if not has_per_case:
        # Fast path: single recursive pass for homogeneous batches.
        run(_eval_cmd(renders_dir, results_dir, default_profile, recursive=True), dry_run)
        return

    # Build mapping: case_id → set of resolved profiles (blank → CLI default).
    case_profile_sets: dict[str, set[str]] = {}
    for _, row in config_df.iterrows():  # type: ignore[union-attr]
        case_id = str(row["case_id"])
        raw = str(row.get("score_profile", "")).strip()
        resolved = raw if raw else default_profile
        case_profile_sets.setdefault(case_id, set()).add(resolved)

    # Validate: each case_id must resolve to exactly one profile.
    conflicts = {cid: ps for cid, ps in case_profile_sets.items() if len(ps) > 1}
    if conflicts:
        for cid, ps in sorted(conflicts.items()):
            print(
                f"ERROR: mixed score_profile values within one case_id are not "
                f"supported: {cid} -> {sorted(ps)}. "
                "Split into separate batches or case directories.",
                file=sys.stderr,
            )
        sys.exit(1)

    # One resolved profile per case_id.
    case_profiles: dict[str, str] = {cid: next(iter(ps)) for cid, ps in case_profile_sets.items()}

    # Group cases by profile; run evaluator once per profile group.
    # Evaluator is pointed at the full renders_dir with --recursive so it
    # scores every case it finds.  Results for cases with the wrong profile
    # are harmless (not used by ingest); they are overwritten when a second
    # profile group is processed.
    # For batches where each case needs a distinct profile, we instead run the
    # evaluator once per case, pointing at the case-specific renders subdir.
    profile_to_cases: dict[str, list[str]] = {}
    for case_id, profile in case_profiles.items():
        profile_to_cases.setdefault(profile, []).append(case_id)

    if len(profile_to_cases) == 1:
        # All same (resolved) profile — single recursive pass.
        only_profile = next(iter(profile_to_cases))
        run(_eval_cmd(renders_dir, results_dir, only_profile, recursive=True), dry_run)
    else:
        # Mixed profiles: run once per (case_id, profile) pair using the
        # case-specific renders subdir.  output-root uses the per-case subdir
        # so summary.csv lands at results_dir/case_id/summary.csv (where
        # ingest_sweep_results.py expects it).
        print(
            f"INFO: mixed score_profile column detected "
            f"({len(profile_to_cases)} profiles) — running per-case evaluation."
        )
        for profile, cases in sorted(profile_to_cases.items()):
            for case_id in cases:
                case_renders = renders_dir / case_id
                case_results = results_dir / case_id
                if not case_renders.exists() and not dry_run:
                    print(f"  SKIP {case_id}: renders dir not found at {case_renders}",
                          file=sys.stderr)
                    continue
                run(_eval_cmd(case_renders, case_results, profile, recursive=False), dry_run)


def derive_round_id(config: Path) -> str:
    """Read round_id from the first data row of the config CSV."""
    try:
        with config.open(newline="") as fh:
            row = next(csv.DictReader(fh), None)
    except OSError:
        return ""
    if row is None:
        return ""
    return str(row.get("round_id", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config",     required=True, type=Path,
                        help="Candidate CSV (parameter_search/configs/…)")
    parser.add_argument("--renderer",   required=True, type=Path,
                        help="Path to AmpReturnNoiseFix_Renderer binary")
    parser.add_argument("--guardrails", type=Path, default=None,
                        help="Guardrails JSON for Pareto report (optional)")
    parser.add_argument("--eval-root",  type=Path, default=Path("."),
                        help="Project root directory (default: cwd)")
    parser.add_argument("--source-root", type=Path, default=None,
                        help="Source WAV root (default: <eval-root>/evaluation/round_01_freesound/01_sources_curated)")
    parser.add_argument("--score-profile",
                        choices=["default", "tail", "hiss", "hum", "transient", "shoegaze"],
                        default="hiss",
                        help="Evaluator score profile (default: hiss)")
    parser.add_argument("--priority", choices=["high", "medium", "low", "all"],
                        default="all",
                        help="Only render candidates matching this priority (default: all)")
    parser.add_argument("--block-size", type=int, default=512,
                        help="Block size passed to renderer (default: 512)")
    parser.add_argument("--python", default=sys.executable,
                        help="Python executable for pipeline subcommands "
                             "(default: current interpreter)")
    parser.add_argument("--overwrite",  action="store_true",
                        help="Re-render existing WAVs")
    parser.add_argument("--dry-run",    action="store_true",
                        help="Print sub-commands without executing")
    parser.add_argument("--skip-render",   action="store_true",
                        help="Skip batch_render step (assume WAVs already exist)")
    parser.add_argument("--skip-eval",     action="store_true",
                        help="Skip run_expression_eval step")
    parser.add_argument("--skip-ingest",   action="store_true",
                        help="Skip ingest_sweep_results step")
    parser.add_argument("--skip-pareto",   action="store_true",
                        help="Skip pareto_report step")
    args = parser.parse_args()

    eval_root = args.eval_root.resolve()
    config    = args.config.resolve()

    round_id = derive_round_id(config)
    if not round_id:
        sys.exit("ERROR: could not determine round_id from config CSV")

    round_dir    = eval_root / "evaluation" / round_id
    renders_dir  = round_dir / "renders"
    results_dir  = round_dir / "results"
    telemetry_dir = round_dir / "telemetry"

    config_stem = config.stem
    joined_csv  = eval_root / "evaluation" / "parameter_search" / "results" / f"{config_stem}_joined.csv"
    report_md   = eval_root / "evaluation" / "parameter_search" / "reports" / f"{config_stem}_pareto.md"

    joined_csv.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Render ────────────────────────────────────────────────────────
    if not args.skip_render:
        cmd = [
            args.python,
            str(SCRIPTS_DIR / "batch_render.py"),
            "--config",     str(config),
            "--renderer",   str(args.renderer),
            "--eval-root",  str(eval_root),
            "--block-size", str(args.block_size),
            "--priority",   args.priority,
        ]
        if args.source_root:
            cmd += ["--source-root", str(args.source_root)]
        if args.overwrite:
            cmd.append("--overwrite")
        if args.dry_run:
            cmd.append("--dry-run")
        run(cmd, dry_run=False)  # batch_render handles its own dry-run flag

    # ── Step 2: Evaluate ──────────────────────────────────────────────────────
    if not args.skip_eval:
        _run_eval_step(
            eval_root, config, renders_dir, results_dir, telemetry_dir,
            args.python, args.score_profile, args.dry_run,
        )

    # ── Step 3: Ingest ────────────────────────────────────────────────────────
    if not args.skip_ingest:
        cmd = [
            args.python,
            str(SCRIPTS_DIR / "ingest_sweep_results.py"),
            "--config",        str(config),
            "--results-root",  str(results_dir),
            "--telemetry-root", str(telemetry_dir),
            "--output",        str(joined_csv),
        ]
        run(cmd, dry_run=args.dry_run)

    # ── Step 4: Pareto report ─────────────────────────────────────────────────
    if not args.skip_pareto:
        cmd = [
            args.python,
            str(SCRIPTS_DIR / "pareto_report.py"),
            "--input",  str(joined_csv),
            "--output", str(report_md),
        ]
        if args.guardrails:
            cmd += ["--guardrails", str(args.guardrails.resolve())]
        run(cmd, dry_run=args.dry_run)

    if not args.dry_run:
        print(f"\nDone. Pareto report: {report_md}")
    else:
        print("\n[dry-run complete — no commands executed]")


if __name__ == "__main__":
    main()
