#!/usr/bin/env python3
"""
Stage edited references and original sources into a round folder.

This helper reads source_intake_plan.csv and copies:
- originals to 00_inbox_freesound/<bucket>/ and 01_sources_curated/<case_id>/original.<ext>
- edited WAV references to 01_sources_curated/<case_id>/reference.wav
- edited WAV references to renders/<case_id>/reference.wav

The script is intentionally conservative:
- it copies by default, never moves unless --move is provided
- it will not overwrite existing files unless --overwrite is provided
- unmatched files are reported instead of guessed into the round
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


SUPPORTED_ORIGINAL_EXTENSIONS = {
    ".wav", ".wave",
    ".aif", ".aiff",
    ".flac",
    ".m4a", ".mp4", ".aac",
}


@dataclass(frozen=True)
class PlanRow:
    source_filename: str
    inbox_bucket: str
    case_id: str
    eval_role: str
    expected_mode: str
    primary_profile: str
    round_priority: str
    notes: str

    @property
    def source_stem(self) -> str:
        return Path(self.source_filename).stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage original sources and edited reference.wav files into an evaluation round."
    )
    parser.add_argument(
        "--staging-root", type=Path, required=True,
        help=(
            "Folder containing original source files and edited reference WAVs. "
            "Reference names should include either the case ID or source stem plus 'reference'."
        ),
    )
    parser.add_argument(
        "--round-root", type=Path, default=Path("evaluation/round_01_freesound"),
        help="Round folder to populate (default: evaluation/round_01_freesound).",
    )
    parser.add_argument(
        "--plan-csv", type=Path, default=None,
        help="Plan CSV path. Defaults to <round-root>/source_intake_plan.csv.",
    )
    parser.add_argument(
        "--priority",
        choices=["all", "core", "core_plus", "extended"],
        default="all",
        help=(
            "Limit staged files by round priority. 'core_plus' includes core and core_plus. "
            "'extended' includes only extended. Default: all."
        ),
    )
    parser.add_argument(
        "--move", action="store_true",
        help="Move matched files from staging-root instead of copying. Copy is the default.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing staged files. Default is to keep existing files.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print planned actions without copying or moving files.",
    )
    parser.add_argument(
        "--report-csv", type=Path, default=None,
        help="Optional report path. Defaults to <round-root>/staging_report.csv.",
    )
    return parser.parse_args()


def load_plan(path: Path, priority: str) -> List[PlanRow]:
    rows: List[PlanRow] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row = PlanRow(
                source_filename=raw["source_filename"],
                inbox_bucket=raw["inbox_bucket"],
                case_id=raw["suggested_case_id"],
                eval_role=raw.get("eval_role", ""),
                expected_mode=raw.get("expected_mode", ""),
                primary_profile=raw.get("primary_profile", ""),
                round_priority=raw.get("round_priority", ""),
                notes=raw.get("notes", ""),
            )
            if priority == "core" and row.round_priority != "core":
                continue
            if priority == "core_plus" and row.round_priority not in {"core", "core_plus"}:
                continue
            if priority == "extended" and row.round_priority != "extended":
                continue
            rows.append(row)
    return rows


def iter_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            yield path


def normalized_name(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def find_original(files: List[Path], row: PlanRow) -> Optional[Path]:
    exact = [p for p in files if p.name == row.source_filename]
    if exact:
        return exact[0]

    target_stem = normalized_name(row.source_stem)
    candidates = [
        p for p in files
        if p.suffix.lower() in SUPPORTED_ORIGINAL_EXTENSIONS
        and normalized_name(p.stem) == target_stem
        and "reference" not in normalized_name(p.stem)
    ]
    return candidates[0] if candidates else None


def reference_tokens(row: PlanRow) -> Tuple[str, str]:
    return normalized_name(row.case_id), normalized_name(row.source_stem)


def find_reference(files: List[Path], row: PlanRow) -> Optional[Path]:
    case_token, source_token = reference_tokens(row)
    candidates: List[Path] = []
    for path in files:
        if path.suffix.lower() != ".wav":
            continue
        stem = normalized_name(path.stem)
        explicit_case_reference = stem == case_token
        named_reference = "reference" in stem or stem.endswith("_ref")
        if not explicit_case_reference and not named_reference:
            continue
        if explicit_case_reference or case_token in stem or source_token in stem:
            candidates.append(path)
    return sorted(candidates, key=lambda p: (len(p.name), p.name))[0] if candidates else None


def copy_or_move(src: Path, dst: Path, *, move: bool, overwrite: bool, dry_run: bool) -> str:
    if dst.exists() and not overwrite:
        return "kept_existing"
    if dry_run:
        return "would_move" if move else "would_copy"

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and overwrite:
        dst.unlink()
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)
    return "moved" if move else "copied"


def ensure_case_metadata(row: PlanRow, case_dir: Path, *, dry_run: bool) -> None:
    metadata_path = case_dir / "metadata.md"
    license_path = case_dir / "license.txt"
    if dry_run:
        return
    case_dir.mkdir(parents=True, exist_ok=True)
    if not metadata_path.exists():
        metadata_path.write_text(
            "\n".join([
                f"# {row.case_id}",
                "",
                "## Category",
                row.eval_role,
                "",
                "## Source",
                "- Freesound title:",
                "- Freesound URL:",
                "- Author:",
                "- License:",
                "- Download date:",
                "",
                "## Source files",
                f"- original: {row.source_filename}",
                "- reference.wav:",
                "",
                "## Intended test",
                f"- {row.eval_role}",
                "",
                "## Expected best mode",
                row.expected_mode,
                "",
                "## Score profile",
                row.primary_profile,
                "",
                "## Notes",
                row.notes,
                "",
            ]),
            encoding="utf-8",
        )
    if not license_path.exists():
        license_path.write_text(
            "\n".join([
                "Freesound title:",
                "Freesound URL:",
                "Author:",
                "License:",
                "Download date:",
                "Notes:",
                "",
            ]),
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    round_root = args.round_root
    plan_csv = args.plan_csv or (round_root / "source_intake_plan.csv")
    report_csv = args.report_csv or (round_root / "staging_report.csv")

    if not args.staging_root.exists():
        raise FileNotFoundError(f"staging root does not exist: {args.staging_root}")
    if not plan_csv.exists():
        raise FileNotFoundError(f"plan CSV does not exist: {plan_csv}")

    rows = load_plan(plan_csv, args.priority)
    files = list(iter_files(args.staging_root))
    report_rows: List[Dict[str, str]] = []
    matched_paths = set()

    for row in rows:
        original = find_original(files, row)
        reference = find_reference(files, row)

        case_dir = round_root / "01_sources_curated" / row.case_id
        render_dir = round_root / "renders" / row.case_id
        inbox_dir = round_root / "00_inbox_freesound" / row.inbox_bucket

        ensure_case_metadata(row, case_dir, dry_run=args.dry_run)
        if not args.dry_run:
            render_dir.mkdir(parents=True, exist_ok=True)
            inbox_dir.mkdir(parents=True, exist_ok=True)

        original_status = "missing"
        reference_status = "missing"
        if original is not None:
            matched_paths.add(original.resolve())
            original_status = copy_or_move(
                original,
                case_dir / f"original{original.suffix.lower()}",
                move=False,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            original_status += "+" + copy_or_move(
                original,
                inbox_dir / original.name,
                move=args.move,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

        if reference is not None:
            matched_paths.add(reference.resolve())
            reference_status = copy_or_move(
                reference,
                render_dir / "reference.wav",
                move=False,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            reference_status += "+" + copy_or_move(
                reference,
                case_dir / "reference.wav",
                move=args.move,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

        report_rows.append({
            "case_id": row.case_id,
            "source_filename": row.source_filename,
            "round_priority": row.round_priority,
            "original_found": str(original) if original else "",
            "reference_found": str(reference) if reference else "",
            "original_status": original_status,
            "reference_status": reference_status,
        })

    for path in files:
        if path.resolve() in matched_paths:
            continue
        report_rows.append({
            "case_id": "",
            "source_filename": "",
            "round_priority": "",
            "original_found": str(path),
            "reference_found": "",
            "original_status": "unmatched",
            "reference_status": "",
        })

    if not args.dry_run:
        report_csv.parent.mkdir(parents=True, exist_ok=True)
        with report_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)

    matched_cases = sum(
        1 for r in report_rows
        if r["case_id"] and r["original_status"] != "missing" and r["reference_status"] != "missing"
    )
    missing_refs = [r["case_id"] for r in report_rows if r["case_id"] and r["reference_status"] == "missing"]
    missing_originals = [r["case_id"] for r in report_rows if r["case_id"] and r["original_status"] == "missing"]

    print(f"Plan rows considered: {len(rows)}")
    print(f"Fully staged cases: {matched_cases}")
    print(f"Missing originals: {', '.join(missing_originals) if missing_originals else 'none'}")
    print(f"Missing references: {', '.join(missing_refs) if missing_refs else 'none'}")
    if args.dry_run:
        print("Dry run only; no files were copied or moved.")
    else:
        print(f"Wrote staging report: {report_csv}")


if __name__ == "__main__":
    main()
