"""Identification and verification metrics for LR face recognition.

All functions take a similarity matrix S with shape (n_probes, n_gallery),
higher = more similar (cosine similarity on L2-normalised embeddings).

Closed-set   : rank-N identification accuracy, CMC curve.
Open-set     : TPIR @ FPIR, using non-mated probes to set the threshold.
Verification : TAR @ FAR over genuine/impostor pairs.
Uncertainty  : identity-level bootstrap CIs, paired McNemar test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------- closed set


def rank_hits(
    sim: np.ndarray, probe_ids: np.ndarray, gallery_ids: np.ndarray
) -> np.ndarray:
    """Return the 1-indexed rank of the correct identity for each probe.

    Ties are resolved pessimistically (the correct identity is placed last
    among equal scores), so a degenerate all-equal similarity matrix cannot
    inflate rank-1.
    """
    sim = np.asarray(sim, dtype=np.float64)
    probe_ids = np.asarray(probe_ids)
    gallery_ids = np.asarray(gallery_ids)
    if sim.shape != (len(probe_ids), len(gallery_ids)):
        raise ValueError(
            f"similarity shape {sim.shape} does not match "
            f"({len(probe_ids)}, {len(gallery_ids)})"
        )

    ranks = np.empty(len(probe_ids), dtype=np.int64)
    for i, pid in enumerate(probe_ids):
        mated = gallery_ids == pid
        if not mated.any():
            ranks[i] = -1  # non-mated probe: no correct answer exists
            continue
        best_mated = sim[i, mated].max()
        # pessimistic tie handling: count equal scores as better
        n_better = int((sim[i, ~mated] >= best_mated).sum())
        ranks[i] = n_better + 1
    return ranks


def rank_n_accuracy(ranks: np.ndarray, n: int = 1) -> float:
    ranks = np.asarray(ranks)
    mated = ranks > 0
    if not mated.any():
        return float("nan")
    return float((ranks[mated] <= n).mean())


def cmc_curve(ranks: np.ndarray, max_rank: int) -> np.ndarray:
    return np.array([rank_n_accuracy(ranks, n) for n in range(1, max_rank + 1)])


# ----------------------------------------------------------------- open set


def tpir_at_fpir(
    sim_mated: np.ndarray,
    mated_ids: np.ndarray,
    gallery_ids: np.ndarray,
    sim_nonmated: np.ndarray,
    fpir: float = 0.01,
    rank: int = 1,
) -> tuple[float, float]:
    """True-positive identification rate at a target false-positive rate.

    The decision threshold is set from the top-1 scores of NON-MATED probes so
    that a fraction `fpir` of them would be (wrongly) accepted. Returns
    (tpir, threshold).
    """
    nonmated_top = np.asarray(sim_nonmated, dtype=np.float64).max(axis=1)
    if len(nonmated_top) == 0:
        raise ValueError("open-set evaluation requires non-mated probes")
    # threshold such that `fpir` of non-mated probes exceed it
    threshold = float(np.quantile(nonmated_top, 1.0 - fpir))

    ranks = rank_hits(sim_mated, mated_ids, gallery_ids)
    top_scores = np.asarray(sim_mated, dtype=np.float64).max(axis=1)
    accepted = top_scores >= threshold
    correct = (ranks > 0) & (ranks <= rank)
    return float((accepted & correct).mean()), threshold


# -------------------------------------------------------------- verification


def tar_at_far(
    genuine_scores: np.ndarray, impostor_scores: np.ndarray, far: float = 1e-3
) -> tuple[float, float]:
    impostor_scores = np.asarray(impostor_scores, dtype=np.float64)
    genuine_scores = np.asarray(genuine_scores, dtype=np.float64)
    threshold = float(np.quantile(impostor_scores, 1.0 - far))
    return float((genuine_scores >= threshold).mean()), threshold


# -------------------------------------------------------------- uncertainty


@dataclass
class Interval:
    mean: float
    lo: float
    hi: float

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return f"{self.mean * 100:.2f} [{self.lo * 100:.2f}, {self.hi * 100:.2f}]"


def bootstrap_rank_n(
    ranks: np.ndarray,
    probe_ids: np.ndarray,
    n: int = 1,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Identity-level bootstrap CI for rank-N accuracy.

    Resamples IDENTITIES, not probes: probes of the same subject are highly
    correlated, so probe-level resampling understates the interval.
    """
    ranks = np.asarray(ranks)
    probe_ids = np.asarray(probe_ids)
    mask = ranks > 0
    ranks, probe_ids = ranks[mask], probe_ids[mask]
    uniq = np.unique(probe_ids)
    by_id = {u: ranks[probe_ids == u] for u in uniq}

    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        pooled = np.concatenate([by_id[u] for u in drawn])
        stats[b] = (pooled <= n).mean()
    return Interval(
        mean=float((ranks <= n).mean()),
        lo=float(np.quantile(stats, alpha / 2)),
        hi=float(np.quantile(stats, 1 - alpha / 2)),
    )


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact-ish McNemar test on paired per-probe correctness.

    Use this to decide whether fine-tuned beats zero-shot, rather than eyeballing
    the gap against a 3-seed standard deviation.
    """
    from math import comb

    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    b01 = int((a & ~b).sum())  # a right, b wrong
    b10 = int((~a & b).sum())  # b right, a wrong
    n = b01 + b10
    if n == 0:
        return {"b01": 0.0, "b10": 0.0, "p_value": 1.0}
    k = min(b01, b10)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return {"b01": float(b01), "b10": float(b10), "p_value": float(min(1.0, 2 * tail))}


# ------------------------------------------------------------------ grouping


def by_group(
    ranks: np.ndarray, groups: np.ndarray, probe_ids: np.ndarray, n: int = 1
) -> dict:
    """Rank-N accuracy and bootstrap CI per group (e.g. per capture distance)."""
    ranks, groups, probe_ids = map(np.asarray, (ranks, groups, probe_ids))
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[g] = bootstrap_rank_n(ranks[m], probe_ids[m], n=n)
    return out


def cosine_similarity(probe_emb: np.ndarray, gallery_emb: np.ndarray) -> np.ndarray:
    """L2-normalise both sides and return the full similarity matrix."""

    def norm(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

    return norm(probe_emb) @ norm(gallery_emb).T
