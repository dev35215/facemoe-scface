"""Name-agnostic parameter discovery and freeze policies.

The upstream FaceMoE source could not be inspected while this was written, so
nothing here hardcodes module names. Instead, parameter groups are matched by
configurable regex patterns, and an audit CLI prints exactly what each policy
would train so you can verify before burning a training run.

Run the audit FIRST:

    python -m src.models.introspect audit --checkpoint weights/.../model.pt
    python -m src.models.introspect audit --checkpoint ... --policy router_only
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field

# Default patterns. Verify with `audit` and override in YAML if they miss.
DEFAULT_PATTERNS: dict[str, list[str]] = {
    "router": [r"\brouter\b", r"\bgate\b", r"w_gate", r"gating"],
    "experts": [r"\bexperts?\b", r"expert_\d+", r"\bmoe\b"],
    "norm": [r"\bnorm\d*\b", r"layernorm", r"\bln\d*\b", r"\bbn\d*\b"],
    "head": [r"\bhead\b", r"embedding", r"feature\b", r"\bfc\b", r"proj_out"],
    "classifier": [r"classifier", r"cosface", r"arcface", r"partial_fc", r"\bkernel\b"],
    "last_stage": [r"layers\.3\.", r"stages\.3\.", r"blocks\.3\."],
    "ri_head": [r"perceptibility", r"\bri_head\b", r"recognizability"],
}

# Which groups each policy unfreezes.
POLICIES: dict[str, tuple[str, ...]] = {
    "zero_shot": (),
    "classifier_only": ("classifier",),
    "router_only": ("router", "classifier"),
    "partial": ("last_stage", "experts", "router", "norm", "head", "classifier"),
    "partial_ri": (
        "last_stage",
        "experts",
        "router",
        "norm",
        "head",
        "classifier",
        "ri_head",
    ),
    "full": ("*",),
}


@dataclass
class GroupMatcher:
    patterns: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_PATTERNS.items()}
    )

    def groups_for(self, name: str) -> list[str]:
        hits = []
        for group, pats in self.patterns.items():
            if any(re.search(p, name, flags=re.IGNORECASE) for p in pats):
                hits.append(group)
        return hits

    def classify(self, names) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {g: [] for g in self.patterns}
        out["_unmatched"] = []
        for n in names:
            hits = self.groups_for(n)
            if hits:
                for g in hits:
                    out[g].append(n)
            else:
                out["_unmatched"].append(n)
        return out


def apply_policy(
    model, policy: str, matcher: GroupMatcher | None = None
) -> dict[str, int]:
    """Set requires_grad according to `policy`. Returns parameter counts."""
    if policy not in POLICIES:
        raise KeyError(f"unknown policy {policy!r}; choose from {sorted(POLICIES)}")
    matcher = matcher or GroupMatcher()
    wanted = POLICIES[policy]
    train_all = wanted == ("*",)

    trainable = frozen = 0
    per_group: dict[str, int] = {}
    for name, p in model.named_parameters():
        groups = matcher.groups_for(name)
        on = train_all or any(g in wanted for g in groups)
        p.requires_grad_(bool(on))
        if on:
            trainable += p.numel()
            for g in groups or ["_other"]:
                per_group[g] = per_group.get(g, 0) + p.numel()
        else:
            frozen += p.numel()

    if trainable == 0 and policy != "zero_shot":
        raise RuntimeError(
            f"policy {policy!r} froze every parameter. The default regexes did "
            "not match this model's names - run the audit CLI and override "
            "`patterns` in your config."
        )
    return {"trainable": trainable, "frozen": frozen, "per_group": per_group}


def active_parameters(total_params: int, n_experts: int, k: int, expert_params: int) -> int:
    """Parameters actually used for one token under top-k routing.

    Report this ALONGSIDE the total, never instead of it: sparsity is not a
    wall-clock saving without fused kernels, and claiming otherwise is the
    easiest way to lose credibility in the efficiency section.
    """
    if not 0 < k <= n_experts:
        raise ValueError("require 0 < k <= n_experts")
    inactive = expert_params * (n_experts - k) / n_experts
    return int(total_params - inactive)


def _load_state_dict_keys(path: str) -> list[str]:
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict_backbone", "state_dict", "model", "backbone"):
            if key in obj and isinstance(obj[key], dict):
                print(f"[info] using nested key {key!r}")
                return list(obj[key].keys())
        return list(obj.keys())
    raise TypeError(f"unexpected checkpoint type: {type(obj)}")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="inspect parameter groups")
    sub = ap.add_subparsers(dest="cmd", required=True)
    audit = sub.add_parser("audit", help="show which names match which groups")
    audit.add_argument("--checkpoint", required=True)
    audit.add_argument("--policy", default=None)
    audit.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    names = _load_state_dict_keys(args.checkpoint)
    matcher = GroupMatcher()
    classified = matcher.classify(names)

    print(f"{len(names)} parameter tensors\n")
    for group, members in classified.items():
        print(f"{group:<12} {len(members):>5}")
        for m in members[: args.show]:
            print(f"               {m}")
        if len(members) > args.show:
            print(f"               ... +{len(members) - args.show} more")
    if classified["_unmatched"]:
        print(
            "\n[warn] unmatched tensors exist. That is expected for ordinary "
            "attention/MLP weights, but scan the list for anything router- or "
            "expert-like that the patterns missed."
        )
    if args.policy:
        wanted = POLICIES[args.policy]
        selected = [
            n for n in names if wanted == ("*",) or set(matcher.groups_for(n)) & set(wanted)
        ]
        print(
            f"\npolicy {args.policy!r} would train {len(selected)}/{len(names)} tensors"
        )
        print(json.dumps(selected[:20], indent=2))


if __name__ == "__main__":
    _cli()
