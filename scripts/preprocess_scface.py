#!/usr/bin/env python
"""Build the aligned SCface dataset and metadata.csv.

Reproduces the notebook's preprocessing exactly: 130 cropped frontal mugshots
as gallery, 1,950 visible-light probes (cameras 1-5, distances 1-3), eye-based
similarity alignment to 120x120, subject-disjoint World/Dev/Test partitions.

    python scripts/preprocess_scface.py --scface-root /path/to/SCface_database
    python scripts/preprocess_scface.py            # downloads via kagglehub

Run this once; every later stage reads metadata.csv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import add_path_arguments, paths_from_args  # noqa: E402

try:
    from tqdm.auto import tqdm
except ImportError:  # keep the script runnable without tqdm
    def tqdm(it, **_kw):
        return it

GALLERY_RE = re.compile(r"(\d+)_frontal")
PROBE_RE = re.compile(r"(\d+)_cam([1-5])_([1-3])")
IMAGE_SUFFIXES = {".jpg", ".jpeg"}

WORLD = set(range(1, 44))
DEV = set(range(44, 88))
TEST = set(range(88, 131))
assert WORLD.isdisjoint(DEV) and WORLD.isdisjoint(TEST) and DEV.isdisjoint(TEST)

DISTANCE_M = {1: 4.2, 2: 2.6, 3: 1.0}


def subject_split(subject_id: int) -> str:
    if subject_id in WORLD:
        return "world"
    if subject_id in DEV:
        return "dev"
    if subject_id in TEST:
        return "test"
    raise ValueError(f"Unknown subject ID: {subject_id}")


def parse_name(stem: str):
    """-> (subject_id, role, camera, distance_index)."""
    m = GALLERY_RE.fullmatch(stem)
    if m:
        return int(m.group(1)), "gallery", None, None
    m = PROBE_RE.fullmatch(stem)
    if m:
        return int(m.group(1)), "probe", int(m.group(2)), int(m.group(3))
    raise ValueError(f"Unexpected filename: {stem}")


def align_face(image: np.ndarray, points: np.ndarray, output_size: int = 120) -> np.ndarray:
    """Eye-based similarity transform: rotation + uniform scale + translation."""
    src = np.asarray(points[:2], dtype=np.float32)
    dst = np.asarray([[0.38 * output_size, 0.38 * output_size],
                      [0.62 * output_size, 0.38 * output_size]], dtype=np.float32)
    u, v = src[1] - src[0], dst[1] - dst[0]
    denom = float(np.linalg.norm(u))
    if denom < 1e-6:
        raise ValueError("Coincident eye coordinates.")
    scale = float(np.linalg.norm(v)) / denom
    angle = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    A = np.array([[c, -s], [s, c]], dtype=np.float32)
    t = dst.mean(axis=0) - A @ src.mean(axis=0)
    M = np.column_stack((A, t))
    return cv2.warpAffine(image, M, (output_size, output_size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def locate_database(scface_root: str | None) -> Path:
    """Find SCface_database, downloading it via kagglehub when not supplied."""
    if scface_root:
        root = Path(scface_root).expanduser().resolve()
        for candidate in (root, root / "SCface_database"):
            if (candidate / "all.txt").is_file():
                return candidate
        hits = list(root.rglob("all.txt"))
        if hits:
            return hits[0].parent
        raise FileNotFoundError(f"Could not find all.txt under {root}")

    import kagglehub  # imported lazily so the flag path needs no kaggle install
    print("Downloading SCface via kagglehub ...")
    root = Path(kagglehub.dataset_download("yazkarajih/scface"))
    db = root / "SCface_database"
    if not (db / "all.txt").is_file():
        hits = list(root.rglob("all.txt"))
        if not hits:
            raise FileNotFoundError(f"all.txt not found under {root}")
        db = hits[0].parent
    return db


def load_landmarks(db_root: Path) -> dict[str, np.ndarray]:
    """all.txt: image stem followed by four (x, y) pairs; the first two are eyes."""
    annotation_path = db_root / "all.txt"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotation file: {annotation_path}")
    landmarks: dict[str, np.ndarray] = {}
    with annotation_path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            name = parts[0]
            pts = np.asarray([float(x) for x in parts[1:]], dtype=np.float32).reshape(4, 2)
            if name in landmarks and not np.array_equal(landmarks[name], pts):
                raise ValueError(f"Conflicting annotations for {name}")
            landmarks[name] = pts
    return landmarks


def collect_images(db_root: Path) -> tuple[list[Path], list[Path]]:
    gallery_dir = db_root / "mugshot_frontal_cropped_all"
    probe_dir = db_root / "surveillance_cameras_all"
    for d in (gallery_dir, probe_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing directory: {d}")
    gallery = sorted(p for p in gallery_dir.iterdir()
                     if p.is_file() and GALLERY_RE.fullmatch(p.stem)
                     and p.suffix.lower() in IMAGE_SUFFIXES)
    probes = sorted(p for p in probe_dir.iterdir()
                    if p.is_file() and PROBE_RE.fullmatch(p.stem)
                    and p.suffix.lower() in IMAGE_SUFFIXES)
    return gallery, probes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(ap)
    ap.add_argument("--scface-root", default=None,
                    help="Local SCface directory (omit to download via kagglehub)")
    ap.add_argument("--image-size", type=int, default=120)
    ap.add_argument("--force", action="store_true", help="Rebuild even if metadata.csv exists")
    args = ap.parse_args()

    paths = paths_from_args(args).ensure_dirs()
    print(paths.describe(), "\n")

    if paths.metadata.is_file() and not args.force:
        existing = pd.read_csv(paths.metadata)
        print(f"metadata.csv already exists with {len(existing)} rows - nothing to do.")
        print("Pass --force to rebuild.")
        return 0

    db_root = locate_database(args.scface_root)
    print("SCface database:", db_root)

    gallery_images, probe_images = collect_images(db_root)
    print(f"Gallery images: {len(gallery_images)} | Probe images: {len(probe_images)}")
    if (len(gallery_images), len(probe_images)) != (130, 1950):
        print("WARNING: expected 130 gallery and 1950 probe images. "
              "Check the dataset copy before trusting any results.")
    images = gallery_images + probe_images
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Duplicate image stems")

    landmarks = load_landmarks(db_root)
    missing = [p.name for p in images if p.stem not in landmarks]
    if missing:
        raise ValueError(f"Missing landmarks for {len(missing)} images, e.g. {missing[:5]}")
    print("Landmarks available for all selected images.")

    records, failures = [], []
    for path in tqdm(images, desc="Preprocessing"):
        try:
            sid, role, camera, distance = parse_name(path.stem)
            split = subject_split(sid)
            dest = (paths.processed / "world" / f"{sid:03d}") if split == "world" \
                else (paths.processed / split / role)
            dest.mkdir(parents=True, exist_ok=True)
            out = dest / f"{path.stem}.jpg"

            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                raise ValueError(f"Failed to read image: {path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            aligned = align_face(image_rgb, landmarks[path.stem], args.image_size)
            Image.fromarray(aligned).save(out, quality=95)

            records.append(dict(image_path=str(out), subject_id=sid, split=split,
                                role=role, camera=camera, distance_label=distance))
        except Exception as exc:                       # collect, then fail once
            failures.append((str(path), str(exc)))

    if failures:
        for path, err in failures[:10]:
            print(f"  FAILED {path}: {err}")
        raise RuntimeError(f"{len(failures)} image(s) failed")

    metadata = pd.DataFrame.from_records(records)
    if not metadata.image_path.is_unique:
        raise ValueError("Duplicate output paths")

    counts = metadata.groupby(["split", "role"]).size().to_dict()
    expected = {("world", "gallery"): 43, ("world", "probe"): 645,
                ("dev", "gallery"): 44, ("dev", "probe"): 660,
                ("test", "gallery"): 43, ("test", "probe"): 645}
    if counts != expected:
        print(f"WARNING: split counts {counts} != expected {expected}")

    # Store paths relative to the project root so the CSV survives being moved.
    metadata["image_path"] = [
        str(Path(p).resolve().relative_to(paths.project_root)).replace("\\", "/")
        for p in metadata.image_path
    ]
    metadata.to_csv(paths.metadata, index=False)
    print(metadata.groupby(["split", "role"]).size())
    print("\nWrote", paths.metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
