#!/usr/bin/env python3
"""Batch render all candidate rows from a parameter-search CSV.

Calls AmpReturnNoiseFix_Renderer for each candidate row and places output at:
  evaluation/<round_id>/renders/<case_id>/<render_name>
  evaluation/<round_id>/telemetry/<case_id>/<render_stem>.csv

Source WAVs are looked up at:
  evaluation/round_01_freesound/01_sources_curated/<case_id>/reference.wav
Pass --source-root to override.

Example:
  python evaluation/parameter_search/scripts/batch_render.py \\
    --config evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \\
    --renderer build/Release/AmpReturnNoiseFix_Renderer \\
    --eval-root .
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SOURCES_DEFAULT_SUBPATH = "evaluation/round_01_freesound/01_sources_curated"


def parse_hold(value: object) -> bool:
    """Return True when the candidate CSV value means 'keep default'."""
    return str(value).strip().lower() in ("hold", "nan", "")


def build_render_command(
    renderer: Path,
    source_wav: Path,
    out_wav: Path,
    telem_csv: Path,
    row: "pd.Series",
    block_size: int,
) -> list[str]:
    mode = str(row.get("mode", "hisssafe")).lower()
    cmd: list[str] = [
        str(renderer),
        "--input",  str(source_wav),
        "--output", str(out_wav),
        "--mode",   mode,
        "--block-size", str(block_size),
        "--telemetry", str(telem_csv),
    ]
    if not parse_hold(row.get("wet_mix", "hold")):
        cmd += ["--wet-mix", str(row["wet_mix"])]
    if not parse_hold(row.get("threshold_db", "hold")):
        cmd += ["--threshold-db", str(row["threshold_db"])]
    if not parse_hold(row.get("release_ms", "hold")):
        cmd += ["--release-ms", str(row["release_ms"])]
    if not parse_hold(row.get("high_band_gain_db", "hold")):
        cmd += ["--high-band-gain-db", str(row["high_band_gain_db"])]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path,
                        help="Candidate CSV file")
    parser.add_argument("--renderer", required=True, type=Path,
                        help="Path to AmpReturnNoiseFix_Renderer binary")
    parser.add_argument("--eval-root", type=Path, default=Path("."),
                        help="Project root directory (default: cwd)")
    parser.add_argument("--source-root", type=Path, default=None,
                        help="Source WAV root dir (default: <eval-root>/" + SOURCES_DEFAULT_SUBPATH + ")")
    parser.add_argument("--block-size", type=int, default=512,
                        help="Audio block size in samples (default: 512)")
    parser.add_argument("--priority", choices=["high", "medium", "low", "all"],
                        default="all",
                        help="Only render candidates matching this priority")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-render even if the output WAV already exists")
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")

    if not args.renderer.exists() and not args.dry_run:
        sys.exit(
            f"Renderer not found: {args.renderer}\n"
            "Build first:\n"
            "  cmake --build build --config Release --target AmpReturnNoiseFix_Renderer"
        )

    candidates = pd.read_csv(args.config)
    eval_root  = args.eval_root.resolve()
    source_root = (args.source_root or (eval_root / SOURCES_DEFAULT_SUBPATH)).resolve()

    ran = skipped = failed = 0

    for _, row in candidates.iterrows():
        candidate_id = str(row.get("candidate_id", "<unknown>"))
        case_id      = str(row.get("case_id", ""))
        round_id     = str(row.get("round_id", ""))
        render_name  = str(row.get("render_name", ""))
        priority     = str(row.get("priority", "")).lower()

        if args.priority != "all" and priority != args.priority:
            skipped += 1
            continue

        if not case_id or not round_id or not render_name:
            print(f"SKIP {candidate_id}: missing case_id/round_id/render_name", file=sys.stderr)
            skipped += 1
            continue

        source_wav = source_root / case_id / "reference.wav"
        if not source_wav.exists():
            print(f"SKIP {candidate_id}: source not found at {source_wav}", file=sys.stderr)
            skipped += 1
            continue

        render_dir = eval_root / "evaluation" / round_id / "renders" / case_id
        telem_dir  = eval_root / "evaluation" / round_id / "telemetry" / case_id
        render_dir.mkdir(parents=True, exist_ok=True)
        telem_dir.mkdir(parents=True, exist_ok=True)

        # Evaluator expects reference.wav alongside each render in the renders/<case_id>/ dir.
        ref_link = render_dir / "reference.wav"
        if not ref_link.exists() and not args.dry_run:
            try:
                ref_link.symlink_to(source_wav.resolve())
            except OSError:
                import shutil
                shutil.copy2(str(source_wav), str(ref_link))

        out_wav   = render_dir / render_name
        telem_csv = telem_dir / (Path(render_name).stem + ".csv")

        if out_wav.exists() and not args.overwrite and not args.dry_run:
            print(f"EXISTS  {candidate_id} -> {out_wav.name}  (use --overwrite to re-render)")
            skipped += 1
            continue

        cmd = build_render_command(
            args.renderer, source_wav, out_wav, telem_csv, row, args.block_size
        )

        print(f"RENDER  {candidate_id}")
        print(f"        {' '.join(str(c) for c in cmd)}")

        if args.dry_run:
            ran += 1
            continue

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR exit={result.returncode}: {result.stderr.strip()}", file=sys.stderr)
            failed += 1
        else:
            if result.stdout.strip():
                print(f"  {result.stdout.strip()}")
            ran += 1

    print(f"\nSummary: {ran} rendered, {skipped} skipped, {failed} failed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
