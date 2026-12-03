#!/usr/bin/env python
"""Rebuild metadata.csv from already-aligned images, without SCface.

Use this when the aligned 120x120 crops are present but metadata.csv was lost
(a partial download, a cleared Drive folder, an interrupted export). Nothing is
re-aligned; the layout and filenames carry all the information the CSV holds:

    data/processed/world/<sid>/<stem>.jpg      World (ImageFolder for training)
    data/processed/dev/gallery/<stem>.jpg      Dev gallery
    data/processed/dev/probe/<stem>.jpg        Dev probes
    data/processed/test/gallery|probe/...      Test

    python scripts/rebuild_metadata.py
    python scripts/rebuild_metadata.py --processed-dir path/to/processed

Paths are written relative to the project root, so the CSV stays portable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.preprocess_scface import parse_name, subject_split  # noqa: E402
from src.paths import add_path_arguments, paths_from_args  # noqa: E402

EXPECTED = {("world", "gallery"): 43, ("world", "probe"): 645,
            ("dev", "gallery"): 44, ("dev", "probe"): 660,
            ("test", "gallery"): 43, ("test", "probe"): 645}


def find_processed(paths, override: str | None) -> Path:
    if override:
        directory = Path(override).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        return directory
    if paths.processed.is_dir():
        return paths.processed
    # Tolerate a flattened layout, e.g. project/processed instead of project/data/processed
    for candidate in sorted(paths.project_root.rglob("processed")):
        if candidate.is_dir():
            print(f"NOTE: using {candidate} (not the default {paths.processed})")
            return candidate
    raise FileNotFoundError(
        f"No 'processed' directory found under {paths.project_root}.\n"
        "The aligned images are missing, so metadata cannot be rebuilt. Run:\n"
        "  python scripts/preprocess_scface.py --scface-root <SCface dir>"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(ap)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--out", default=None, help="Output CSV (default: <project>/data/splits/metadata.csv)")
    args = ap.parse_args()

    paths = paths_from_args(args).ensure_dirs()
    processed = find_processed(paths, args.processed_dir)
    print("Scanning", processed)

    records, skipped = [], []
    for image in sorted(processed.rglob("*.jpg")):
        try:
            sid, role, camera, distance = parse_name(image.stem)
        except ValueError as exc:
            skipped.append(f"{image.name}: {exc}")
            continue

        # Trust the filename for identity, and cross-check it against the folder.
        split = subject_split(sid)
        parts = image.relative_to(processed).parts
        folder_split = parts[0] if parts else ""
        if folder_split in {"world", "dev", "test"} and folder_split != split:
            skipped.append(f"{image.name}: in '{folder_split}/' but subject {sid} is '{split}'")
            continue

        try:
            relative = image.resolve().relative_to(paths.project_root)
            stored = str(relative).replace("\\", "/")
        except ValueError:
            stored = str(image.resolve())

        records.append(dict(image_path=stored, subject_id=sid, split=split,
                            role=role, camera=camera, distance_label=distance))

    if not records:
        raise RuntimeError(f"No recognisable images found under {processed}")

    metadata = pd.DataFrame.from_records(records)
    counts = metadata.groupby(["split", "role"]).size().to_dict()
    print(metadata.groupby(["split", "role"]).size().to_string())

    if counts != EXPECTED:
        print(f"\nWARNING: counts differ from the full dataset.\n"
              f"  found    {counts}\n  expected {EXPECTED}\n"
              "Some images did not survive the copy. Results computed from a "
              "partial dataset are not comparable to the full protocol.")
    else:
        print("\nAll 2080 images accounted for.")

    if skipped:
        print(f"\n{len(skipped)} file(s) skipped; first few:")
        for line in skipped[:10]:
            print("  ", line)

    out = Path(args.out).expanduser().resolve() if args.out else paths.metadata
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(out, index=False)
    print("\nWrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
