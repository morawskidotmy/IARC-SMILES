"""Validate SMILES data quality in the IARC-SMILES dataset.

Runs every ``data/group*.smi`` file through CleanMol (RDKit-powered) and
fails on:

- SMILES that RDKit cannot parse
- duplicate SMILES within a file

Report-only: data files are never rewritten.

Usage: uv run python scripts/validate.py [--data-dir data]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cleanmol import CleanMolPipeline, PipelineConfig


def load_rows(path: Path) -> list[tuple[str, str]]:
    """Load a .smi file as a list of (smiles, name) tuples."""
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) < 2:
            raise ValueError(f"{path}:{lineno}: expected 'SMILES<TAB>name', got {line!r}")
        rows.append((parts[0].strip(), parts[1].strip()))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory containing group*.smi files (default: data/)",
    )
    args = parser.parse_args()

    smi_files = sorted(args.data_dir.glob("group*.smi"))
    if not smi_files:
        print(f"No group*.smi files found in {args.data_dir}")
        return 1

    errors: list[str] = []
    warnings: list[str] = []
    canonical_sets: dict[str, set[str]] = {}

    for path in smi_files:
        try:
            rows = load_rows(path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        config = PipelineConfig(smiles_column="smiles", deduplicate=True)
        result = CleanMolPipeline(config).run_from_smiles([smiles for smiles, _ in rows])

        for record in result.report.invalid:
            index = record.index
            name = rows[index][1] if index < len(rows) else "?"
            errors.append(f"{path.name}: invalid SMILES {record.smiles!r} for '{name}'")

        for record in result.report.duplicates:
            errors.append(f"{path.name}: duplicate SMILES {record.canonical_smiles!r}")

        canonical_sets[path.name] = set(result.dataframe["smiles"])

    if errors:
        print("Validation failed:")
        for message in errors:
            print(f"  {message}")
        sys.exit(1)

    print(f"All {len(smi_files)} group files valid ({sum(len(s) for s in canonical_sets.values())} entries).")
    for message in warnings:
        print(f"  warning: {message}")

    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write("## Data validation\n\n✅ All SMILES valid, no duplicates\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
