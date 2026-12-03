"""Router instrumentation and inference-time routing ablations.

Three capabilities:

* ``RouterProbe``  - forward hooks that record gate logits, so you can report
  expert utilization, routing entropy and load-balance CV per layer.
* ``override_k`` / ``uniform_routing`` - context managers for the NO-TRAIN
  ablation that bounds how much routing matters at all before you spend GPU
  hours on router fine-tuning.
* ``routing_drift`` - KL divergence and top-1 flip rate between two recorded
  routing states (e.g. zero-shot vs adapted).

Hooks attach by regex, matching the name-agnostic approach in introspect.py.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import numpy as np

try:  # torch is optional for the pure-numpy analysis functions
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

ROUTER_NAME_RE = r"router|gate|gating"


class RouterProbe:
    """Collect per-layer gate logits during forward passes."""

    def __init__(self, model, name_pattern: str = ROUTER_NAME_RE):
        self.model = model
        self.pattern = re.compile(name_pattern, re.IGNORECASE)
        self._handles: list = []
        self.logits: dict[str, list] = {}

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            if torch is not None and isinstance(t, torch.Tensor) and t.dim() >= 2:
                self.logits.setdefault(name, []).append(t.detach().float().cpu())

        return hook

    def __enter__(self) -> "RouterProbe":
        for name, module in self.model.named_modules():
            if self.pattern.search(name):
                self._handles.append(module.register_forward_hook(self._make_hook(name)))
        if not self._handles:
            raise RuntimeError(
                "no router modules matched. Run `python -m src.models.introspect "
                "audit` and pass a corrected name_pattern."
            )
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def stacked(self) -> dict[str, np.ndarray]:
        out = {}
        for name, chunks in self.logits.items():
            arr = torch.cat(chunks, dim=0).numpy() if torch else np.concatenate(chunks)
            out[name] = arr.reshape(-1, arr.shape[-1])  # (tokens, n_experts)
        return out


# ------------------------------------------------------------------ analysis


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def utilization(logits: np.ndarray, k: int = 2) -> np.ndarray:
    """Fraction of tokens for which each expert is in the top-k."""
    logits = np.asarray(logits)
    n_experts = logits.shape[-1]
    topk = np.argsort(-logits, axis=-1)[:, :k]
    counts = np.bincount(topk.reshape(-1), minlength=n_experts)
    return counts / max(len(logits), 1)


def routing_entropy(logits: np.ndarray) -> float:
    """Mean per-token entropy of the gate distribution, in nats.

    0 means every token is committed to one expert; log(N) means the router is
    indifferent. Track this across epochs: a collapsing value is the classic
    small-data MoE failure.
    """
    p = softmax(logits)
    return float((-(p * np.log(np.clip(p, 1e-12, None))).sum(axis=-1)).mean())


def load_balance_cv(logits: np.ndarray, k: int = 2) -> float:
    """Coefficient of variation of expert load. 0 = perfectly balanced."""
    u = utilization(logits, k)
    return float(u.std() / u.mean()) if u.mean() > 0 else float("nan")


def routing_drift(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """Compare two routing states over the SAME tokens in the same order."""
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != after.shape:
        raise ValueError("drift requires matching token counts and expert counts")
    p, q = softmax(before), softmax(after)
    kl = float((p * (np.log(np.clip(p, 1e-12, None)) - np.log(np.clip(q, 1e-12, None)))).sum(axis=-1).mean())
    flip = float((p.argmax(-1) != q.argmax(-1)).mean())
    return {"kl_divergence": kl, "top1_flip_rate": flip}


def summarise(stacked: dict[str, np.ndarray], k: int = 2) -> dict[str, dict]:
    return {
        name: {
            "utilization": utilization(lg, k).tolist(),
            "entropy": routing_entropy(lg),
            "load_balance_cv": load_balance_cv(lg, k),
            "n_tokens": int(len(lg)),
        }
        for name, lg in stacked.items()
    }


# --------------------------------------------------------------- ablations


@contextmanager
def override_k(model, k: int, attr_candidates=("k", "top_k", "num_selected")):
    """Temporarily change top-k at inference. k=n_experts makes the MoE dense."""
    patched = []
    for _name, module in model.named_modules():
        for attr in attr_candidates:
            if hasattr(module, attr) and isinstance(getattr(module, attr), int):
                patched.append((module, attr, getattr(module, attr)))
                setattr(module, attr, k)
                break
    if not patched:
        raise RuntimeError(
            f"no module exposed any of {attr_candidates}; inspect the MoE layer "
            "and extend attr_candidates."
        )
    try:
        yield len(patched)
    finally:
        for module, attr, old in patched:
            setattr(module, attr, old)


@contextmanager
def uniform_routing(model, name_pattern: str = ROUTER_NAME_RE, seed: int = 0):
    """Replace gate logits with constant values so routing carries no signal.

    If accuracy barely moves under this, token routing is not load-bearing on
    your data - which is a finding, and a cheap one.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch required")
    pattern = re.compile(name_pattern, re.IGNORECASE)
    handles = []

    def hook(_m, _i, output):
        t = output[0] if isinstance(output, (tuple, list)) else output
        flat = torch.zeros_like(t)
        return (flat, *output[1:]) if isinstance(output, (tuple, list)) else flat

    for name, module in model.named_modules():
        if pattern.search(name):
            handles.append(module.register_forward_hook(hook))
    if not handles:
        raise RuntimeError("no router modules matched for uniform_routing")
    try:
        yield len(handles)
    finally:
        for h in handles:
            h.remove()
