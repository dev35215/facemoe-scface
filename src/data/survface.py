"""QMUL-SurvFace adapter: second (unseen) evaluation domain + UI set source.

Two distinct jobs, deliberately kept apart:

1. ``UIHarvester`` builds the *unrecognizable identities* (UI) set needed by
   the recognizability-index losses. It draws ONLY from SurvFace's TRAINING
   partition (5,319 subjects), never the test partition.

2. ``SurvFaceEval`` exposes the TEST partition (10,254 subjects, including
   non-mated distractor probes) for zero-shot open-set evaluation.

The identity partitions shipped with SurvFace are disjoint, so harvesting UI
faces from train cannot contaminate the test evaluation. ``assert_disjoint``
enforces this at runtime rather than trusting the layout.

Note on alignment: SurvFace crops are already tiny (~24x20 on average) and
ship without landmark annotations, so landmark-based alignment is not
available. Images are resized directly; record this as a protocol deviation
from the SCface pipeline when reporting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def assert_disjoint(train_ids: set[str], test_ids: set[str]) -> None:
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(
            "SurvFace train/test identity overlap detected "
            f"({len(overlap)} ids, e.g. {sorted(overlap)[:5]}). "
            "Harvesting UI faces from train would leak into evaluation."
        )


# ----------------------------------------------------------------- UI set


@dataclass
class UISelectionRule:
    """Reproducible rule for deciding which crops count as unrecognizable.

    The original formulation harvests unlabelled low-quality detections, on the
    reasoning that most faces detected in surveillance video are unrecognizable.
    We approximate that with an explicit, auditable filter so the selection can
    be reproduced exactly.
    """

    max_pixels: int = 16 * 16  # crops smaller than this are candidates
    blur_percentile: float = 10.0  # keep the blurriest decile of candidates
    k: int = 5000  # UI sample count used to estimate mu/sigma
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "max_pixels": self.max_pixels,
            "blur_percentile": self.blur_percentile,
            "k": self.k,
            "seed": self.seed,
        }


def laplacian_variance(gray: np.ndarray) -> float:
    """Blur proxy: variance of a 4-neighbour Laplacian. Lower = blurrier."""
    g = np.asarray(gray, dtype=np.float64)
    lap = (
        -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    )
    return float(lap.var()) if lap.size else 0.0


class UIHarvester:
    """Select UI candidates from the SurvFace TRAINING partition only."""

    def __init__(self, train_root: str | Path, rule: UISelectionRule | None = None):
        self.train_root = Path(train_root)
        if not self.train_root.is_dir():
            raise FileNotFoundError(self.train_root)
        self.rule = rule or UISelectionRule()

    def harvest(self, test_ids: set[str] | None = None) -> list[str]:
        from PIL import Image

        paths = _list_images(self.train_root)
        if test_ids is not None:
            train_ids = {p.parent.name for p in paths}
            assert_disjoint(train_ids, test_ids)

        candidates: list[tuple[float, str]] = []
        for p in paths:
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    if w * h > self.rule.max_pixels:
                        continue
                    gray = np.asarray(im.convert("L"), dtype=np.float64)
            except Exception:  # unreadable crop: skip, but do not fail the run
                continue
            candidates.append((laplacian_variance(gray), str(p)))

        if not candidates:
            raise RuntimeError(
                "no UI candidates found; relax max_pixels or check the root path"
            )
        scores = np.array([c[0] for c in candidates])
        cutoff = np.percentile(scores, self.rule.blur_percentile)
        blurry = [path for score, path in candidates if score <= cutoff]

        rng = np.random.default_rng(self.rule.seed)
        if len(blurry) > self.rule.k:
            idx = rng.choice(len(blurry), size=self.rule.k, replace=False)
            blurry = [blurry[i] for i in sorted(idx)]
        return blurry

    def write(self, out_path: str | Path, test_ids: set[str] | None = None) -> int:
        files = self.harvest(test_ids)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"rule": self.rule.to_dict(), "n": len(files), "files": files}, indent=2
            )
        )
        return len(files)


def verify_ui_cluster(ui_embeddings: np.ndarray, reference: np.ndarray) -> dict:
    """Sanity check that the harvested UI faces actually form a tight cluster.

    If mean pairwise cosine similarity among UI embeddings is not clearly
    higher than among reference (ordinary) embeddings, the UI set is not
    behaving as the method assumes and every downstream RI number is suspect.
    Report this check in the appendix.
    """

    def mean_pairwise(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
        s = x @ x.T
        iu = np.triu_indices(len(x), k=1)
        return float(s[iu].mean()) if len(iu[0]) else float("nan")

    ui = mean_pairwise(ui_embeddings)
    ref = mean_pairwise(reference)
    return {
        "ui_mean_pairwise_cos": ui,
        "reference_mean_pairwise_cos": ref,
        "separation": ui - ref,
        "passes": bool(ui - ref > 0.05),
    }
