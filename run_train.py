#!/usr/bin/env python
"""FaceMoE -> SCface, Stage 1 and Stage 2 training. One file, one command.

    python run_train.py --stage 1          # CosFace classifier warm-up
    python run_train.py --stage 2          # partial fine-tuning

Both stages train on the World identities only (1-43) and select on the
Development identities (44-87). The Test split is never touched here; score it
once at the end with `python run_stage0.py --split test`.

Three seeds, one at a time (each writes its own checkpoint, so a disconnect
only costs the seed in flight):

    python run_train.py --stage 1 --seeds 0 1 2
    python run_train.py --stage 2 --seeds 0 1 2
    python run_train.py --summarize             # mean +/- std over finished seeds

Optional ablations from the project specification:

    python run_train.py --stage 2 --full-ft     # full-model FT, 5 epochs, LR 5e-6
    python run_stage0.py --checkpoint briar     # BRIAR initialisation (zero-shot)

Stage 1 configuration: 10 epochs, 2 warm-up, LR 1e-3, batch 16.
Stage 2 configuration: 15 epochs, 1 warm-up, LR 1e-5, batch 8, AdamW,
polynomial decay (power 2), AMP, gradient clipping at 5, random horizontal
flip, BatchNorm statistics frozen.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

# Shared helpers, so there is exactly one copy of the path and eval logic.
from run_stage0 import (  # noqa: E402
    WORLD,
    Paths,
    build_and_load,
    ensure_facemoe_src,
    evaluate,
    fetch_checkpoint,
    load_metadata,
    step,
)

# ---------------------------------------------------------------- stage config

S1 = dict(epochs=10, warmup_epochs=2, lr=1e-3, batch_size=16, weight_decay=0.1)
S2 = dict(epochs=15, warmup_epochs=1, lr=1e-5, batch_size=8, weight_decay=0.1,
          poly_power=2.0, grad_clip=5.0, patience=None, hflip=True, amp=True)
FULL_FT = dict(epochs=5, warmup_epochs=1, lr=5e-6, batch_size=8)

MOE_EXPERT_KEYS = ("expert",)
MOE_ROUTER_KEYS = ("gate", "gating", "router", "wg")
NORM_TYPES = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)
HEAD_PREFIX = "feature_layer."


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosface_loss(embeddings, labels, weight, scale: float = 64.0, margin: float = 0.4):
    cosine = F.linear(F.normalize(embeddings.float(), dim=1),
                      F.normalize(weight, dim=1)).clamp(-1, 1)
    target = F.one_hot(labels, num_classes=cosine.shape[1])
    return F.cross_entropy(scale * (cosine - margin * target), labels), cosine


def world_dataset(paths: Paths, hflip: bool = False) -> datasets.ImageFolder:
    """Aligned World images in ImageFolder layout (one folder per identity)."""
    processed = paths.find_processed() or paths.processed
    world_dir = processed / "world"
    if not world_dir.is_dir():
        raise FileNotFoundError(
            f"World training images not found at {world_dir}.\n"
            "Run `python run_stage0.py` first - it builds the aligned dataset."
        )
    tf = transforms.Compose(
        ([transforms.RandomHorizontalFlip()] if hflip else []) + [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ])
    dataset = datasets.ImageFolder(world_dir, transform=tf)
    ids = {int(name) for name in dataset.classes}
    if not ids:
        raise RuntimeError(f"No identity folders under {world_dir}")
    if not ids.issubset(WORLD):
        raise RuntimeError(f"Non-World identities in the training folder: {sorted(ids - WORLD)}")
    if ids != WORLD:
        print(f"  WARNING: {len(ids)} of {len(WORLD)} World identities present")
    return dataset


def set_train_mode(model) -> None:
    """Train mode everywhere, except BatchNorm keeps its pretrained statistics."""
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.eval()


def patch_swin_moe_for_amp(model) -> int:
    """Cast fp16 gate values to gate_lookup's dtype. Idempotent."""
    import backbones.swin_moe as swin_moe

    src_file = Path(swin_moe.__file__)
    src = src_file.read_text()
    old = "gate_lookup[flat_pair_id] = flat_gate_vals\n"
    new = "gate_lookup[flat_pair_id] = flat_gate_vals.to(gate_lookup.dtype)  # AMP fix\n"
    if new not in src:
        if src.count(old) != 1:
            raise RuntimeError("Expected gate_lookup line not found exactly once in swin_moe.py")
        src_file.write_text(src.replace(old, new))
        print("  Patched", src_file)
    swin_moe = importlib.reload(swin_moe)
    rebound = 0
    for module in model.modules():
        cls = type(module)
        if cls.__module__ == swin_moe.__name__ and hasattr(swin_moe, cls.__name__):
            module.__class__ = getattr(swin_moe, cls.__name__)
            rebound += 1
    return rebound


# ------------------------------------------------------- trainable selection


def find_final_stage_prefix(model) -> str:
    import re

    candidates = [n for n, m in model.named_modules()
                  if isinstance(m, (nn.ModuleList, nn.Sequential)) and len(m) == 4
                  and all(hasattr(s, "blocks") for s in m)]
    if candidates:
        name = min(candidates, key=len)
        return f"{name}.{len(model.get_submodule(name)) - 1}."
    found: dict[str, set[int]] = {}
    for n, _ in model.named_parameters():
        m = re.match(r"(.*?)\.?(\d+)\.blocks\.\d+\.", n)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)))
    if not found:
        raise RuntimeError("Could not locate the Swin stage container")
    prefix = max(found, key=lambda p: len(found[p]))
    return f"{prefix}.{max(found[prefix])}."


def select_trainable(model, final_stage_prefix: str) -> dict[str, str]:
    """{parameter name: group} for the Stage 2 groups in the specification."""
    norm_names = set()
    for mname, module in model.named_modules():
        if isinstance(module, NORM_TYPES):
            for pname, _ in module.named_parameters(recurse=False):
                norm_names.add(f"{mname}.{pname}" if mname else pname)

    groups: dict[str, str] = {}
    for name, _ in model.named_parameters():
        low = name.lower()
        if name.startswith(HEAD_PREFIX):
            groups[name] = "embedding_head"
        elif name.startswith(final_stage_prefix):
            groups[name] = "final_stage"
        elif any(k in low for k in MOE_EXPERT_KEYS):
            groups[name] = "moe_experts"
        elif any(k in low for k in MOE_ROUTER_KEYS):
            groups[name] = "moe_router"
        elif name in norm_names:
            groups[name] = "normalization"
    for required in ("final_stage", "moe_experts", "moe_router", "normalization",
                     "embedding_head"):
        if required not in groups.values():
            raise RuntimeError(f"Group {required!r} selected no parameters")
    return groups


def group_audit(model, groups: dict[str, str]) -> pd.DataFrame:
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    audit = (pd.Series({n: params[n].numel() for n in groups})
             .groupby(pd.Series(groups)).agg(["count", "sum"])
             .rename(columns={"count": "tensors", "sum": "parameters"}))
    audit.loc["TOTAL trainable"] = audit.sum()
    audit["% of model"] = (100 * audit["parameters"] / total).round(2)
    return audit


# ------------------------------------------------------------------- stage 1


def train_stage1(paths: Paths, device, checkpoint: Path, seed: int,
                 metadata: pd.DataFrame) -> dict:
    set_seed(seed)
    out_dir = paths.project_root / "checkpoints" / f"stage1_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = world_dataset(paths, hflip=False)
    print(f"  Training images: {len(dataset)} | identities: {len(dataset.classes)}")

    model = build_and_load(paths, checkpoint, device)
    model.eval().requires_grad_(False)          # backbone stays frozen throughout

    frozen_head = {k: v.detach().cpu().clone()
                   for k, v in model.feature_layer.state_dict().items()}

    loader = DataLoader(dataset, batch_size=S1["batch_size"], shuffle=True,
                        drop_last=True, num_workers=0, pin_memory=True,
                        generator=torch.Generator().manual_seed(seed))

    classifier = nn.Parameter(
        torch.empty(len(dataset.classes), 512, device=device).normal_(0.0, 0.01))
    optimizer = torch.optim.AdamW([classifier], lr=S1["lr"],
                                  weight_decay=S1["weight_decay"])
    warmup_steps = S1["warmup_epochs"] * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, warmup_steps)))

    log = []
    for epoch in range(1, S1["epochs"] + 1):
        loss_sum = correct = seen = 0
        for images, labels in tqdm(loader, desc=f"  seed {seed} | S1 {epoch}/{S1['epochs']}",
                                   leave=False):
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                out = model(images)
                out = out[0] if isinstance(out, (tuple, list)) else out
            loss, cosine = cosface_loss(out, labels, classifier)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (cosine.argmax(1) == labels).sum().item()
            seen += labels.size(0)
        row = dict(epoch=epoch, loss=loss_sum / seen, train_acc=correct / seen,
                   lr=scheduler.get_last_lr()[0])
        log.append(row)
        print("  " + json.dumps({k: round(v, 6) if isinstance(v, float) else v
                                 for k, v in row.items()}))

    for key, value in model.feature_layer.state_dict().items():
        if not torch.equal(value.detach().cpu(), frozen_head[key]):
            raise RuntimeError(f"Frozen feature layer changed: {key}")

    settings = dict(seed=seed, stage=1, **S1, cosface_scale=64.0, cosface_margin=0.4,
                    checkpoint=str(checkpoint), identities=len(dataset.classes))
    tmp = out_dir / "checkpoint_gpu_0.tmp"
    torch.save({"epoch": S1["epochs"],
                "state_dict_backbone": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "state_dict_softmax_fc": {"weight": classifier.detach().cpu()},
                "class_to_idx": dataset.class_to_idx,
                "settings": settings}, tmp)
    tmp.replace(out_dir / "checkpoint_gpu_0.pt")
    pd.DataFrame(log).to_csv(out_dir / "stage1_log.csv", index=False)

    # Conversion check: model.pt -> checkpoint_gpu_0.pt (state_dict_backbone key). Reload the
    # converted file and confirm it reproduces Stage 0 zero-shot before any adaptation.
    del model
    model = build_and_load(paths, out_dir / "checkpoint_gpu_0.pt", device)
    dev = evaluate(model, metadata, "dev", device, 32, 0)
    print(f"  Dev Rank-1 (converted checkpoint): {dev['rank1']:.2f} | Rank-5 {dev['rank5']:.2f}")
    ref = next((f for f in paths.results.glob("stage0_overall_*_dev.csv")
                if Path(pd.read_csv(f).checkpoint[0]).name == checkpoint.name
                and Path(pd.read_csv(f).checkpoint[0]).parent.name == checkpoint.parent.name), None)
    if ref is not None:
        z = pd.read_csv(ref).iloc[0]
        if abs(z.rank1 - dev["rank1"]) > 1e-6 or abs(z.rank5 - dev["rank5"]) > 1e-6:
            raise RuntimeError(f"Converted checkpoint does not reproduce zero-shot "
                               f"({z.rank1:.2f}/{z.rank5:.2f} in {ref.name})")
        print(f"  Verified: matches Stage 0 zero-shot ({ref.name})")
    else:
        print("  NOTE: run `python run_stage0.py` first to verify against Stage 0.")
    print("  Saved:", out_dir / "checkpoint_gpu_0.pt")
    del model, optimizer, classifier
    torch.cuda.empty_cache()
    return dict(stage=1, seed=seed, dev_rank1=dev["rank1"], dev_rank5=dev["rank5"])


# ------------------------------------------------------------------- stage 2


def train_stage2(paths: Paths, device, seed: int, metadata: pd.DataFrame,
                 full_ft: bool = False) -> dict:
    cfg = dict(S2)
    if full_ft:
        cfg.update(FULL_FT, patience=None)
    label = "full_ft" if full_ft else "stage2"

    set_seed(seed)
    torch.backends.cudnn.benchmark = False

    stage1_file = paths.project_root / "checkpoints" / f"stage1_seed{seed}" / "checkpoint_gpu_0.pt"
    if not stage1_file.is_file():
        raise FileNotFoundError(
            f"Stage 1 checkpoint missing for seed {seed}: {stage1_file}\n"
            f"Run: python run_train.py --stage 1 --seeds {seed}")
    out_dir = paths.project_root / "checkpoints" / (
        f"ablations/full_ft_seed{seed}" if full_ft else f"stage2_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = world_dataset(paths, hflip=cfg["hflip"])
    model = build_and_load(paths, stage1_file, device)
    rebound = patch_swin_moe_for_amp(model)
    print(f"  AMP patch: {rebound} modules rebound")

    ck = torch.load(stage1_file, map_location="cpu", weights_only=False)
    if ck["class_to_idx"] != dataset.class_to_idx:
        raise RuntimeError("Class index mismatch with Stage 1")
    classifier = nn.Parameter(ck["state_dict_softmax_fc"]["weight"].clone().to(device))
    del ck

    if full_ft:
        model.requires_grad_(True)
        groups = {n: "all" for n, _ in model.named_parameters()}
        print("  Full fine-tuning: every parameter unfrozen")
    else:
        prefix = find_final_stage_prefix(model)
        groups = select_trainable(model, prefix)
        model.requires_grad_(False)
        for name, param in model.named_parameters():
            if name in groups:
                param.requires_grad_(True)
        print("  Final stage prefix:", prefix)
        print(group_audit(model, groups).to_string())

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    fingerprint = {n: p.detach().double().sum().item()
                   for n, p in model.named_parameters() if n not in groups}

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if (param.ndim <= 1 or groups.get(name) == "normalization")
             else decay).append(param)
    optimizer = torch.optim.AdamW([
        {"params": decay + [classifier], "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=cfg["lr"], foreach=False)  # same math; avoids ~1 GB of temporaries so Stage 2 fits in 8 GB

    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                        drop_last=True, num_workers=0, pin_memory=True,
                        generator=torch.Generator().manual_seed(seed))
    total_steps = cfg["epochs"] * len(loader)
    warmup_steps = cfg["warmup_epochs"] * len(loader)

    def poly(step_index: int) -> float:
        if step_index < warmup_steps:
            return (step_index + 1) / max(1, warmup_steps)
        progress = (step_index - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 1.0 - progress) ** cfg["poly_power"]

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, poly)
    amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    dev0 = evaluate(model, metadata, "dev", device, 32, 0)
    print(f"  epoch 0 | Dev Rank-1 {dev0['rank1']:.2f} | Rank-5 {dev0['rank5']:.2f}")
    log = [dict(epoch=0, loss=float("nan"), train_acc=float("nan"), lr=0.0,
                dev_rank1=dev0["rank1"], dev_rank5=dev0["rank5"], epoch_time_s=0.0)]
    best_key, best_epoch, best_state, stale = (dev0["rank1"], dev0["rank5"]), 0, None, 0

    for epoch in range(1, cfg["epochs"] + 1):
        set_train_mode(model)
        t0 = time.time()
        loss_sum = correct = seen = 0
        for images, labels in tqdm(loader, leave=False,
                                   desc=f"  seed {seed} | {label} {epoch}/{cfg['epochs']}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(images)
            out = out[0] if isinstance(out, (tuple, list)) else out
            loss, cosine = cosface_loss(out, labels, classifier)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + [classifier],
                cfg["grad_clip"], foreach=False)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            # free grads before the next forward, not after it: keeps peak under 8 GB
            optimizer.zero_grad(set_to_none=True)

            loss_sum += loss.item() * labels.size(0)
            correct += (cosine.argmax(1) == labels).sum().item()
            seen += labels.size(0)

        torch.cuda.empty_cache()  # return training-time cache so eval doesn't spill to system RAM
        dev = evaluate(model, metadata, "dev", device, 32, 0)
        row = dict(epoch=epoch, loss=loss_sum / seen, train_acc=correct / seen,
                   lr=scheduler.get_last_lr()[0], dev_rank1=dev["rank1"],
                   dev_rank5=dev["rank5"], epoch_time_s=time.time() - t0)
        log.append(row)
        print("  " + json.dumps({k: round(v, 6) if isinstance(v, float) else v
                                 for k, v in row.items()}))

        if (dev["rank1"], dev["rank5"]) > best_key:
            best_key, best_epoch, stale = (dev["rank1"], dev["rank5"]), epoch, 0
            best_state = dict(
                backbone={k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
                fc=classifier.detach().cpu().clone())
        else:
            stale += 1
        pd.DataFrame(log).to_csv(out_dir / f"{label}_log.csv", index=False)
        if cfg["patience"] is not None and stale >= cfg["patience"]:
            print(f"  Early stop: no Dev improvement for {cfg['patience']} epochs")
            break

    moved = [n for n, p in model.named_parameters()
             if n not in groups and p.detach().double().sum().item() != fingerprint[n]]
    if moved:
        raise RuntimeError(f"Frozen parameters changed: {moved[:5]}")

    if best_state is not None:
        model.load_state_dict(best_state["backbone"], strict=True)
        with torch.no_grad():
            classifier.copy_(best_state["fc"].to(device))
    else:
        print("  WARNING: no epoch beat epoch 0 on Dev; keeping the Stage 1 initialisation.")

    dev_best = evaluate(model, metadata, "dev", device, 32, 0)
    settings = dict(seed=seed, stage=2, ablation=label, **{k: v for k, v in cfg.items()},
                    best_epoch=best_epoch, epochs_run=len(log) - 1,
                    trainable_params=n_trainable, total_params=total_params,
                    bn_running_stats="frozen (eval mode)", init_checkpoint=str(stage1_file),
                    selection="max Dev Rank-1, tie-break Rank-5")

    tmp = out_dir / "checkpoint_gpu_0.tmp"
    torch.save({"epoch": best_epoch,
                "state_dict_backbone": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "state_dict_softmax_fc": {"weight": classifier.detach().cpu()},
                "class_to_idx": dataset.class_to_idx,
                "trainable_groups": groups,
                "settings": settings}, tmp)
    tmp.replace(out_dir / "checkpoint_gpu_0.pt")
    (out_dir / f"{label}_settings.json").write_text(json.dumps(settings, indent=2, default=str))

    result = dict(stage=2, ablation=label, seed=seed, best_epoch=best_epoch,
                  dev_rank1=best_key[0], dev_rank5=best_key[1],
                  dev0_rank1=dev0["rank1"], dev0_rank5=dev0["rank5"],
                  trainable_params=n_trainable, total_params=total_params,
                  checkpoint=str(out_dir / "checkpoint_gpu_0.pt"))
    pd.DataFrame([result]).to_csv(paths.results / f"{label}_dev_summary_seed{seed}.csv",
                                 index=False)
    dev_best["by_distance"].assign(seed=seed, model=label).to_csv(
        paths.results / f"{label}_dev_distance_seed{seed}.csv", index=False)
    print(f"  best epoch {best_epoch} | Dev Rank-1 {best_key[0]:.2f} | Rank-5 {best_key[1]:.2f}")
    print("  Saved:", out_dir / "checkpoint_gpu_0.pt")

    del model, optimizer, scaler, best_state, classifier
    torch.cuda.empty_cache()
    return result


# ----------------------------------------------------------------- summarise


def summarize(paths: Paths, split: str = "dev") -> None:
    for label in ("stage2", "full_ft"):
        rows = sorted(paths.results.glob(f"{label}_{split}_summary_seed*.csv"))
        if not rows:
            continue
        summary = pd.concat([pd.read_csv(f) for f in rows], ignore_index=True)
        metrics = [f"{split}_rank1", f"{split}_rank5"]
        print(f"\n{label} ({split}): {len(summary)} seed(s)")
        cols = [c for c in ["seed", "best_epoch", *metrics] if c in summary]
        print(summary[cols].to_string(index=False))
        if len(summary) > 1:
            for metric in metrics:
                print(f"  {metric}: {summary[metric].mean():.2f} "
                      f"+/- {summary[metric].std(ddof=1):.2f}")
        else:
            print("  (std needs at least two seeds)")
        summary.to_csv(paths.results / f"{label}_{split}_summary.csv", index=False)

        dists = sorted(paths.results.glob(f"{label}_{split}_distance_seed*.csv"))
        if dists:
            combined = pd.concat([pd.read_csv(f) for f in dists], ignore_index=True)
            print(combined.groupby("distance_m")[["rank1", "rank5"]]
                  .agg(["mean", "std"]).round(2).to_string())
            combined.to_csv(paths.results / f"{label}_{split}_distance_results.csv", index=False)


def test_once(paths: Paths, device, metadata: pd.DataFrame) -> None:
    """Score every finished Stage 2 / full-FT seed on the held-out Test split, once.

    A seed whose Test CSV already exists is never re-scored, so the Test split cannot
    leak into model selection by repeated evaluation.
    """
    from run_stage0 import save_failure_cases

    ckroot = paths.project_root / "checkpoints"
    for label, pattern in (("stage2", "stage2_seed*/checkpoint_gpu_0.pt"),
                           ("full_ft", "ablations/full_ft_seed*/checkpoint_gpu_0.pt")):
        for ck in sorted(ckroot.glob(pattern)):
            seed = int(ck.parent.name.rsplit("seed", 1)[1])
            out = paths.results / f"{label}_test_summary_seed{seed}.csv"
            if out.is_file():
                print(f"  {label} seed {seed}: already scored on Test, not re-scoring")
                continue
            model = build_and_load(paths, ck, device)
            res = evaluate(model, metadata, "test", device, 32, 0)
            print(f"  {label} seed {seed}: Test Rank-1 {res['rank1']:.2f} | "
                  f"Rank-5 {res['rank5']:.2f}")
            pd.DataFrame([dict(stage=2, ablation=label, seed=seed, test_rank1=res["rank1"],
                               test_rank5=res["rank5"], checkpoint=str(ck))]).to_csv(out, index=False)
            res["by_distance"].assign(seed=seed, model=label).to_csv(
                paths.results / f"{label}_test_distance_seed{seed}.csv", index=False)
            res["predictions"].to_csv(
                paths.results / f"{label}_test_predictions_seed{seed}.csv", index=False)
            save_failure_cases(res["predictions"], metadata,
                               paths.figures / f"failures_{label}_test_seed{seed}.png")
            del model
            torch.cuda.empty_cache()
    zs = paths.results / "stage0_overall_tinyface_test.csv"
    if zs.is_file():
        z = pd.read_csv(zs).iloc[0]
        print(f"\nzero-shot (Test): Rank-1 {z.rank1:.2f} | Rank-5 {z.rank5:.2f}")
    else:
        print("\nZero-shot Test missing: python run_stage0.py --split test")
    summarize(paths, "test")


# ---------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--full-ft", action="store_true",
                    help="Stage 2 ablation: unfreeze everything, 5 epochs, LR 5e-6")
    ap.add_argument("--summarize", action="store_true",
                    help="Print mean +/- std over finished seeds and exit")
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--facemoe-src", default=None)
    ap.add_argument("--checkpoint", default="tinyface")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip seeds whose checkpoint already exists")
    ap.add_argument("--test", action="store_true",
                    help="Score finished Stage 2 / full-FT seeds on Test ONCE and aggregate")
    args = ap.parse_args()

    paths = Paths(args.project_root, args.facemoe_src).ensure_dirs()

    if args.summarize:
        summarize(paths)
        summarize(paths, "test")
        return 0
    if args.stage is None and not args.test:
        ap.error("--stage 1 or --stage 2 is required (or --summarize / --test)")

    step(1, "Paths")
    paths.report()

    step(2, "FaceMoE source")
    ensure_facemoe_src(paths)

    step(3, "Dataset")
    if not paths.metadata.is_file():
        raise FileNotFoundError(
            f"metadata.csv not found at {paths.metadata}\n"
            "Run `python run_stage0.py` first - it builds the aligned dataset.")
    processed = paths.find_processed() or paths.processed
    metadata = load_metadata(paths, processed)
    print(f"  {len(metadata)} images indexed")

    step(4, "Device")
    if args.device != "auto":
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  Device:", device)
    if device.type != "cuda":
        print("  WARNING: training on CPU will be extremely slow. A GPU is expected here.")

    from run_stage0 import environment
    (paths.results / "environment.json").write_text(json.dumps(environment(), indent=2))

    if args.test:
        step(5, "Held-out Test split (scored once per seed)")
        test_once(paths, device, metadata)
        return 0

    checkpoint = fetch_checkpoint(paths, args.checkpoint)

    label ="full_ft" if (args.stage == 2 and args.full_ft) else f"stage{args.stage}"
    results = []
    for seed in args.seeds:
        existing = (paths.project_root / "checkpoints" /
                    (f"stage1_seed{seed}" if args.stage == 1 else
                     (f"ablations/full_ft_seed{seed}" if args.full_ft else f"stage2_seed{seed}"))
                    / "checkpoint_gpu_0.pt")
        if args.skip_existing and existing.is_file():
            print(f"\n[5/6] seed {seed}: already done, skipping")
            continue
        step(5, f"{label} | seed {seed}")
        if args.stage == 1:
            results.append(train_stage1(paths, device, checkpoint, seed, metadata))
        else:
            results.append(train_stage2(paths, device, seed, metadata, args.full_ft))

    step(6, "Summary")
    if results:
        print(pd.DataFrame(results).to_string(index=False))
    if args.stage == 2:
        summarize(paths)
    print("\nDone. CSVs written to", paths.results)
    if args.stage == 1:
        print("Next: python run_train.py --stage 2 --seeds " +
              " ".join(str(s) for s in args.seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
