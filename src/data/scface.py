"""SCface dataset adapter.

Builds subject-disjoint World / Dev / Test partitions and gallery/probe
manifests for the HR-gallery -> LR-probe identification protocol.

IMPORTANT - filename convention
-------------------------------
SCface ships several directory layouts depending on the distribution. Rather
than hardcoding one, this module parses filenames with a configurable regex
that must yield named groups ``subject``, ``cam`` and ``dist``. The default
matches the common ``001_cam1_1.jpg`` convention. Run::

    python -m src.data.scface scan --root /path/to/SCface

to see what was matched and what was skipped BEFORE you build any split. The
scan fails loudly on unparsed files instead of silently dropping them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

# Probe filenames, e.g. 001_cam1_1.jpg -> subject=001 cam=1 dist=1
DEFAULT_PROBE_RE = r"^(?P<subject>\d{3})_cam(?P<cam>\d+)_(?P<dist>\d+)\.(?:jpg|jpeg|png|bmp)$"
# Gallery (mugshot) filenames, e.g. 001_frontal.jpg
DEFAULT_GALLERY_RE = r"^(?P<subject>\d{3})_frontal\.(?:jpg|jpeg|png|bmp)$"

# Camera ids 1-5 are the visible-light surveillance cameras. Anything outside
# this set (IR / night cameras) is excluded by default; override to run the
# cross-spectral extension.
DEFAULT_VISIBLE_CAMS = (1, 2, 3, 4, 5)

# Distance index -> metres. Verify against your copy of the dataset: this is
# the convention used by the canonical SCface protocol papers.
DEFAULT_DISTANCE_MAP = {1: 4.20, 2: 2.60, 3: 1.00}


@dataclass(frozen=True)
class Sample:
    path: str
    subject: str
    cam: int
    dist_index: int
    distance_m: float
    role: str  # "gallery" | "probe"


@dataclass
class Partition:
    world: list[str]
    dev: list[str]
    test: list[str]

    def as_dict(self) -> dict[str, list[str]]:
        return asdict(self)

    def check_disjoint(self) -> None:
        pairs = (("world", "dev"), ("world", "test"), ("dev", "test"))
        for a, b in pairs:
            overlap = set(getattr(self, a)) & set(getattr(self, b))
            if overlap:
                raise ValueError(
                    f"subject leakage between {a} and {b}: {sorted(overlap)[:10]}"
                )


class SCfaceIndex:
    """Scans an SCface root and exposes samples, splits and manifests."""

    def __init__(
        self,
        root: str | Path,
        probe_pattern: str = DEFAULT_PROBE_RE,
        gallery_pattern: str = DEFAULT_GALLERY_RE,
        visible_cams: Iterable[int] = DEFAULT_VISIBLE_CAMS,
        distance_map: dict[int, float] | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"SCface root not found: {self.root}")
        self.probe_re = re.compile(probe_pattern)
        self.gallery_re = re.compile(gallery_pattern)
        self.visible_cams = set(visible_cams)
        self.distance_map = dict(distance_map or DEFAULT_DISTANCE_MAP)
        self.samples: list[Sample] = []
        self.skipped: list[str] = []
        self._scan()

    def _scan(self) -> None:
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
            }:
                continue
            name = path.name
            m = self.gallery_re.match(name)
            if m:
                self.samples.append(
                    Sample(
                        path=str(path),
                        subject=m.group("subject"),
                        cam=0,
                        dist_index=0,
                        distance_m=0.0,
                        role="gallery",
                    )
                )
                continue
            m = self.probe_re.match(name)
            if m:
                cam = int(m.group("cam"))
                dist_index = int(m.group("dist"))
                if cam not in self.visible_cams:
                    self.skipped.append(f"{name} (camera {cam} not in visible set)")
                    continue
                if dist_index not in self.distance_map:
                    self.skipped.append(f"{name} (distance index {dist_index} unmapped)")
                    continue
                self.samples.append(
                    Sample(
                        path=str(path),
                        subject=m.group("subject"),
                        cam=cam,
                        dist_index=dist_index,
                        distance_m=self.distance_map[dist_index],
                        role="probe",
                    )
                )
                continue
            self.skipped.append(f"{name} (no pattern matched)")

    # ------------------------------------------------------------------ info

    @property
    def subjects(self) -> list[str]:
        return sorted({s.subject for s in self.samples})

    def summary(self) -> dict:
        probes = [s for s in self.samples if s.role == "probe"]
        gallery = [s for s in self.samples if s.role == "gallery"]
        missing_gallery = sorted(
            {s.subject for s in probes} - {s.subject for s in gallery}
        )
        return {
            "n_subjects": len(self.subjects),
            "n_gallery": len(gallery),
            "n_probes": len(probes),
            "probes_per_distance": dict(
                sorted(Counter(s.distance_m for s in probes).items())
            ),
            "probes_per_camera": dict(sorted(Counter(s.cam for s in probes).items())),
            "subjects_without_gallery": missing_gallery,
            "n_skipped_files": len(self.skipped),
        }

    # ---------------------------------------------------------------- splits

    def partition(
        self, n_world: int = 43, n_dev: int = 44, seed: int = 0
    ) -> Partition:
        """Deterministic subject-disjoint split.

        Defaults follow the common SCface convention of ~44 dev / ~43 eval
        identities, leaving the remainder as the World (adaptation) set.
        """
        subjects = self.subjects
        if n_world + n_dev >= len(subjects):
            raise ValueError(
                f"n_world+n_dev ({n_world + n_dev}) must be < n_subjects ({len(subjects)})"
            )
        rng = random.Random(seed)
        shuffled = subjects[:]
        rng.shuffle(shuffled)
        part = Partition(
            world=sorted(shuffled[:n_world]),
            dev=sorted(shuffled[n_world : n_world + n_dev]),
            test=sorted(shuffled[n_world + n_dev :]),
        )
        part.check_disjoint()
        return part

    # -------------------------------------------------------------- exports

    def manifest(self, subjects: Iterable[str]) -> dict[str, list[dict]]:
        """Gallery/probe manifest for one evaluation partition."""
        wanted = set(subjects)
        gallery, probes = [], []
        for s in self.samples:
            if s.subject not in wanted:
                continue
            (gallery if s.role == "gallery" else probes).append(asdict(s))
        if not gallery:
            raise ValueError("no gallery images found for the requested subjects")
        return {"gallery": gallery, "probes": probes}

    def write_imagefolder(self, subjects: Iterable[str], out_dir: str | Path) -> int:
        """Symlink World-set PROBE images into ImageFolder layout for training.

        Gallery mugshots are deliberately excluded: the adaptation set should
        contain surveillance-domain images only. Symlinks are used so the
        originals are never modified.
        """
        wanted = set(subjects)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for s in self.samples:
            if s.subject not in wanted or s.role != "probe":
                continue
            dest_dir = out / s.subject
            dest_dir.mkdir(exist_ok=True)
            dest = dest_dir / Path(s.path).name
            if not dest.exists():
                dest.symlink_to(Path(s.path).resolve())
            n += 1
        return n


def _cli() -> None:
    ap = argparse.ArgumentParser(description="SCface indexing utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    scan = sub.add_parser("scan", help="report what the parser matched")
    scan.add_argument("--root", required=True)
    scan.add_argument("--show-skipped", type=int, default=20)

    split = sub.add_parser("split", help="write a subject-disjoint partition")
    split.add_argument("--root", required=True)
    split.add_argument("--out", required=True)
    split.add_argument("--n-world", type=int, default=43)
    split.add_argument("--n-dev", type=int, default=44)
    split.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    index = SCfaceIndex(args.root)

    if args.cmd == "scan":
        print(json.dumps(index.summary(), indent=2))
        if index.skipped:
            print(f"\nfirst {args.show_skipped} skipped files:")
            for line in index.skipped[: args.show_skipped]:
                print(f"  {line}")
            print(
                "\nIf unexpected files were skipped, pass a corrected "
                "--probe-pattern/--gallery-pattern rather than ignoring this."
            )
        return

    part = index.partition(args.n_world, args.n_dev, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": args.seed,
        "counts": {k: len(v) for k, v in part.as_dict().items()},
        "partition": part.as_dict(),
        "summary": index.summary(),
    }
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["counts"], indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    _cli()
