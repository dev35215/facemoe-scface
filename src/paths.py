"""Repo-relative path resolution. No absolute paths anywhere in the codebase.

Everything is derived from this file's own location, so the repository runs
unchanged after `git clone` on Windows, Linux, macOS or Colab.

Layout assumed (matches the exported project tree)::

    <repo root>/
        src/                  this package
        scripts/              entry points
        project/              DATA ROOT - git-ignored
            data/processed/   aligned 120x120 images
            data/splits/      metadata.csv
            weights/          downloaded checkpoints
            checkpoints/      stage1_seed*/ stage2_seed*/ ablations/
            results/          csv outputs
            figures/          png outputs
        FaceMoE/              upstream clone - git-ignored

Override any of it without editing code::

    FACEMOE_PROJECT_ROOT=/mnt/d/facemoe-data python scripts/stage0_zero_shot.py
    python scripts/stage0_zero_shot.py --project-root ./project

On Colab, point the data root at Drive and keep the code in the repo::

    import os
    os.environ["FACEMOE_PROJECT_ROOT"] = "/content/drive/MyDrive/Colab Notebooks/Deep Learning Project"
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FACEMOE_REPO_URL = "https://github.com/Kartik-3004/FaceMoE.git"

# Files/dirs that mark the repository root when walking upwards.
_ROOT_MARKERS = (".git", "requirements.txt", "pyproject.toml", "scripts")


def _discover_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if any((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate
    return start


@dataclass(frozen=True)
class ProjectPaths:
    repo_root: Path
    project_root: Path
    facemoe_src: Path

    # ---- derived locations (all under project_root) ----
    @property
    def data(self) -> Path:
        return self.project_root / "data"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def splits(self) -> Path:
        return self.data / "splits"

    @property
    def metadata(self) -> Path:
        return self.splits / "metadata.csv"

    @property
    def weights(self) -> Path:
        return self.project_root / "weights"

    @property
    def checkpoints(self) -> Path:
        return self.project_root / "checkpoints"

    @property
    def results(self) -> Path:
        return self.project_root / "results"

    @property
    def figures(self) -> Path:
        return self.project_root / "figures"

    # ---- helpers ----
    def ensure_dirs(self) -> "ProjectPaths":
        for d in (self.processed, self.splits, self.weights,
                  self.checkpoints, self.results, self.figures):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def describe(self) -> str:
        rows = [
            ("repo root", self.repo_root),
            ("project root", self.project_root),
            ("FaceMoE source", self.facemoe_src),
            ("processed images", self.processed),
            ("metadata.csv", self.metadata),
            ("weights", self.weights),
            ("checkpoints", self.checkpoints),
            ("results", self.results),
        ]
        width = max(len(name) for name, _ in rows)
        lines = [
            f"{name:<{width}}  {'OK     ' if path.exists() else 'MISSING'}  {path}"
            for name, path in rows
        ]
        return "\n".join(lines)

    def require_metadata(self) -> Path:
        """Return metadata.csv, or raise with an actionable message."""
        if self.metadata.is_file():
            return self.metadata
        hint = [
            f"metadata.csv not found at: {self.metadata}",
            "",
            self.describe(),
            "",
            "Most likely one of:",
            "  1. The data root is wrong. Pass --project-root <dir>, where <dir>",
            "     is the folder that CONTAINS data/, weights/, results/.",
            "  2. Preprocessing has not run here yet. Build it with:",
            "       python scripts/preprocess_scface.py --scface-root <SCface dir>",
            "     (omit --scface-root to download the dataset via kagglehub)",
        ]
        if self.project_root.is_dir():
            children = sorted(p.name for p in self.project_root.iterdir())[:12]
            hint += ["", f"Contents of {self.project_root}: {children}"]
        raise FileNotFoundError("\n".join(hint))

    def ensure_facemoe_src(self, clone: bool = True) -> Path:
        """Put the upstream FaceMoE package on sys.path, cloning if needed."""
        if not (self.facemoe_src / "backbones").is_dir():
            if not clone:
                raise FileNotFoundError(
                    f"FaceMoE source not found at {self.facemoe_src}. "
                    f"Clone it with: git clone {FACEMOE_REPO_URL} {self.facemoe_src}"
                )
            self.facemoe_src.parent.mkdir(parents=True, exist_ok=True)
            print(f"Cloning FaceMoE into {self.facemoe_src} ...")
            subprocess.run(
                ["git", "clone", "--depth", "1", FACEMOE_REPO_URL, str(self.facemoe_src)],
                check=True,
            )
        src = str(self.facemoe_src)
        if src not in sys.path:
            sys.path.insert(0, src)
        return self.facemoe_src


def _path_parts(raw: str) -> tuple[str, ...]:
    """Split a path string recorded on any OS into components."""
    from pathlib import PurePosixPath, PureWindowsPath

    text = str(raw)
    if "\\" in text and "/" not in text:
        return PureWindowsPath(text).parts
    return PurePosixPath(text.replace("\\", "/")).parts


def resolve_image_path(raw: str, paths: "ProjectPaths") -> Path:
    """Map an image path recorded in metadata.csv onto this machine.

    A metadata.csv written in Colab stores absolute Drive paths, which do not
    exist after the project is copied elsewhere. Rather than trusting them, the
    portion after `processed/` is re-rooted onto the current processed
    directory. Kept here, free of torch, so it is importable and testable
    anywhere.
    """
    direct = Path(raw)
    if direct.is_file():
        return direct

    relative = paths.project_root / str(raw).replace("\\", "/")
    if relative.is_file():
        return relative

    parts = _path_parts(raw)
    if "processed" in parts:
        tail = parts[parts.index("processed") + 1:]
        if tail:
            candidate = paths.processed.joinpath(*tail)
            if candidate.is_file():
                return candidate

    candidate = next(paths.processed.rglob(Path(str(raw)).name), None)
    return candidate if candidate is not None else direct


def get_paths(
    project_root: str | Path | None = None,
    repo_root: str | Path | None = None,
    facemoe_src: str | Path | None = None,
) -> ProjectPaths:
    """Resolve paths. Precedence: argument > environment variable > default."""
    repo = Path(
        repo_root
        or os.environ.get("FACEMOE_REPO_ROOT")
        or _discover_repo_root(Path(__file__).resolve().parent)
    ).expanduser().resolve()

    project = Path(
        project_root or os.environ.get("FACEMOE_PROJECT_ROOT") or (repo / "project")
    ).expanduser().resolve()

    source = Path(
        facemoe_src or os.environ.get("FACEMOE_SRC") or (repo / "FaceMoE")
    ).expanduser().resolve()

    return ProjectPaths(repo_root=repo, project_root=project, facemoe_src=source)


def add_path_arguments(parser) -> None:
    """Attach the standard path flags to an argparse parser."""
    parser.add_argument("--project-root", default=None,
                        help="Folder containing data/, weights/, results/ "
                             "(default: <repo>/project, or $FACEMOE_PROJECT_ROOT)")
    parser.add_argument("--repo-root", default=None, help="Override repository root detection")
    parser.add_argument("--facemoe-src", default=None,
                        help="Path to the upstream FaceMoE clone (default: <repo>/FaceMoE)")


def paths_from_args(args) -> ProjectPaths:
    return get_paths(args.project_root, args.repo_root, args.facemoe_src)


# Convenience for notebooks: `from src.paths import PATHS`
PATHS = get_paths()


if __name__ == "__main__":
    print(PATHS.describe())
