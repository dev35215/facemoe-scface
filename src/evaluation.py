"""Metadata loading and closed-set identification, shared by every stage.

The important piece here is ``resolve_image_path``. A metadata.csv written in
Colab stores absolute paths such as
``/content/drive/MyDrive/Colab Notebooks/.../data/processed/dev/gallery/044_frontal.jpg``.
Those paths do not exist after the project is downloaded to another machine,
which is the usual cause of "metadata does not exist"-style failures even once
the project root is correct. Paths are therefore re-rooted onto the current
``processed`` directory instead of being trusted verbatim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .paths import ProjectPaths, resolve_image_path

DISTANCE_M = {1: 4.2, 2: 2.6, 3: 1.0}

__all__ = [
    "resolve_image_path", "load_metadata", "build_transform", "SCfaceDataset",
    "embed_dataframe", "evaluate_split", "active_parameter_count", "measure_latency",
]


def load_metadata(paths: ProjectPaths, strict: bool = True) -> pd.DataFrame:
    """Read metadata.csv and rewrite image_path to absolute local paths."""
    metadata = pd.read_csv(paths.require_metadata())
    metadata["image_path"] = [str(resolve_image_path(p, paths)) for p in metadata.image_path]

    missing = [p for p in metadata.image_path if not Path(p).is_file()]
    if missing and strict:
        raise FileNotFoundError(
            f"{len(missing)} of {len(metadata)} images listed in metadata.csv were not "
            f"found under {paths.processed}.\nFirst few: {missing[:3]}\n"
            "If the aligned images were not downloaded with the project, rebuild them:\n"
            "  python scripts/preprocess_scface.py --force --scface-root <SCface dir>"
        )
    if missing:
        print(f"WARNING: {len(missing)} images missing; continuing with the rest.")
        metadata = metadata[[Path(p).is_file() for p in metadata.image_path]].reset_index(drop=True)
    return metadata


def build_transform(image_size: int = 120) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])


class SCfaceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_transform()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row.image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row.subject_id)


@torch.inference_mode()
def embed_dataframe(model, df, device, batch_size: int = 32, num_workers: int = 0,
                    transform=None):
    """L2-normalised 512-d embeddings for every row, in order."""
    loader = DataLoader(SCfaceDataset(df, transform), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    was_training = model.training
    model.eval()
    embeddings, ids = [], []
    for images, labels in loader:
        out = model(images.to(device))
        out = out[0] if isinstance(out, (tuple, list)) else out
        embeddings.append(F.normalize(out.float(), dim=1).cpu())
        ids.append(labels)
    if was_training:
        model.train()
    return torch.cat(embeddings), torch.cat(ids)


def evaluate_split(model, metadata: pd.DataFrame, split: str, device,
                   batch_size: int = 32, num_workers: int = 0, transform=None) -> dict:
    """Probes vs one frontal gallery image per identity, closed set."""
    gallery = metadata.query("split == @split and role == 'gallery'").reset_index(drop=True)
    probes = metadata.query("split == @split and role == 'probe'").reset_index(drop=True)
    if gallery.empty or probes.empty:
        raise ValueError(f"split {split!r} has {len(gallery)} gallery / {len(probes)} probe rows")
    if not gallery.subject_id.is_unique:
        raise ValueError("gallery must hold exactly one image per identity")

    g, gid = embed_dataframe(model, gallery, device, batch_size, num_workers, transform)
    p, pid = embed_dataframe(model, probes, device, batch_size, num_workers, transform)

    ranked = gid[(p @ g.T).argsort(dim=1, descending=True)]
    correct = ranked == pid[:, None]

    df = probes.copy()
    df["predicted_id"] = ranked[:, 0].numpy()
    df["rank1_correct"] = correct[:, 0].numpy()
    df["rank5_correct"] = correct[:, :5].any(dim=1).numpy()

    by_distance = (df.groupby("distance_label")
                     .agg(rank1=("rank1_correct", "mean"),
                          rank5=("rank5_correct", "mean"),
                          n_probes=("rank1_correct", "size"))
                     .reset_index())
    by_distance[["rank1", "rank5"]] *= 100
    by_distance["distance_m"] = by_distance.distance_label.map(DISTANCE_M)

    return dict(split=split,
                rank1=100 * float(df.rank1_correct.mean()),
                rank5=100 * float(df.rank5_correct.mean()),
                n_gallery=len(gallery), n_probes=len(probes),
                by_distance=by_distance, predictions=df)


def active_parameter_count(model, num_experts: int = 3, top_k: int = 2) -> dict:
    """Total vs per-token active parameters under top-k routing.

    Active parameters are a theoretical FLOP saving, not a wall-clock one;
    report them next to measured latency, never instead of it.
    """
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    experts = sum(p.numel() for n, p in params.items() if "expert" in n.lower())
    routers = sum(p.numel() for n, p in params.items()
                  if any(k in n.lower() for k in ("gate", "gating", "router", "wg")))
    idle = experts * (num_experts - top_k) / num_experts
    return dict(total_params=total, expert_params=experts, router_params=routers,
                active_params=int(total - idle),
                active_fraction=float((total - idle) / total) if total else float("nan"),
                num_experts=num_experts, top_k=top_k)


@torch.inference_mode()
def measure_latency(model, device, batch_size: int = 1, warmup: int = 20,
                    iters: int = 100, amp: bool = False, image_size: int = 120) -> dict:
    """Per-image latency with correct device synchronisation."""
    model.eval()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    use_cuda = torch.device(device).type == "cuda"

    def forward():
        if use_cuda:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                model(x)
        else:
            model(x)

    for _ in range(warmup):
        forward()

    if use_cuda:
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        times = []
        for _ in range(iters):
            start.record()
            forward()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    else:
        import time
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            forward()
            times.append((time.perf_counter() - t0) * 1000.0)

    t = np.asarray(times) / batch_size
    return dict(batch_size=batch_size, amp=amp, iters=iters,
                ms_per_image_mean=float(t.mean()),
                ms_per_image_std=float(t.std(ddof=1)) if len(t) > 1 else 0.0,
                ms_per_image_median=float(np.median(t)),
                ms_per_image_p95=float(np.percentile(t, 95)),
                images_per_second=float(1000.0 / t.mean()))
