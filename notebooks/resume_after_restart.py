# =====================================================================
# RESUME AFTER RUNTIME RESTART
# Rebuilds every global the Stage 2 / ablation cells need, without
# retraining anything. Safe to re-run; nothing is written except the
# one-line AMP patch to swin_moe.py.
# =====================================================================

# --- 1. Imports ------------------------------------------------------
import importlib, json, math, random, re, subprocess, sys, time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

# --- 2. Drive and paths ----------------------------------------------
from google.colab import drive
drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Colab Notebooks/Deep Learning Project")
OUTPUT = ROOT / "data" / "processed"
META_PATH = ROOT / "data" / "splits" / "metadata.csv"
RESULTS = ROOT / "results"
assert META_PATH.is_file(), f"Preprocessed metadata missing: {META_PATH}"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "Enable GPU from Runtime > Change runtime type"
print("GPU:", torch.cuda.get_device_name(0))

# --- 3. FaceMoE source on sys.path -----------------------------------
REPO = Path("/content/FaceMoE")
if not (REPO / ".git").exists():
    subprocess.run(
        ["git", "clone", "https://github.com/Kartik-3004/FaceMoE.git", str(REPO)],
        check=True,
    )
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from backbones import get_model

checkpoint_path = hf_hub_download(
    repo_id="kartiknarayan/FaceMoE",
    filename="swin4m_exp_3_k_2_tinyface_full/model.pt",
    local_dir=str(ROOT / "weights"),
)

# --- 4. Splits and metadata (preprocessing is NOT re-run) ------------
WORLD = set(range(1, 44))
DEV = set(range(44, 88))
TEST = set(range(88, 131))
assert WORLD.isdisjoint(DEV) and WORLD.isdisjoint(TEST) and DEV.isdisjoint(TEST)

metadata = pd.read_csv(META_PATH)
assert len(metadata) == 2080, len(metadata)

transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


class SCfaceDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row.image_path)
        return transform(image.convert("RGB")), int(row.subject_id)


# --- 5. Model + TinyFace checkpoint ----------------------------------
model = get_model("swin_moe", dropout=0.0, fp16=False,
                  num_features=512, num_experts=3, k=2).to(device)

_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
if isinstance(_state, dict) and "state_dict_backbone" in _state:
    _state = _state["state_dict_backbone"]
_state = {k.removeprefix("module."): v for k, v in _state.items()}
model.load_state_dict(_state, strict=True)
del _state
model.eval().requires_grad_(False)
print("TinyFace loaded | parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

# --- 6. Stage 1 helpers (definitions only - no training) -------------
def seed_stage1(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosface_loss(embeddings, labels, weight, scale=64.0, margin=0.4):
    cosine = F.linear(
        F.normalize(embeddings.float(), dim=1),
        F.normalize(weight, dim=1),
    ).clamp(-1, 1)
    target_mask = F.one_hot(labels, num_classes=cosine.shape[1])
    logits = scale * (cosine - margin * target_mask)
    return F.cross_entropy(logits, labels), cosine


# --- 7. Stage 2 configuration and trainable-group selection ----------
S2_SEEDS = [0]
S2_EPOCHS = 15
S2_WARMUP_EPOCHS = 1
S2_LR = 1e-5
S2_BATCH_SIZE = 8
S2_WEIGHT_DECAY = 0.1
S2_POLY_POWER = 2.0
S2_USE_AMP = True
S2_GRAD_CLIP = 5.0
S2_HFLIP = True
S2_PATIENCE = 5
S2_MOE_SCOPE = "all"
S2_AUX_LOSS_WEIGHT = 0.0

MOE_EXPERT_KEYS = ("expert",)
MOE_ROUTER_KEYS = ("gate", "gating", "router", "wg")
norm_types = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)


def find_stage_container(model):
    cands = [n for n, m in model.named_modules()
             if isinstance(m, (nn.ModuleList, nn.Sequential)) and len(m) == 4
             and all(hasattr(s, "blocks") for s in m)]
    if cands:
        name = min(cands, key=len)
        return name, len(model.get_submodule(name)) - 1
    found = {}
    for n, _ in model.named_parameters():
        m = re.match(r"(.*?)\.?(\d+)\.blocks\.\d+\.", n)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)))
    if found:
        name = max(found, key=lambda p: len(found[p]))
        return name, max(found[name])
    return None, None


STAGE_CONTAINER, FINAL_IDX = find_stage_container(model)
assert STAGE_CONTAINER is not None, "Could not locate the Swin stages"
FINAL_STAGE_PREFIX = f"{STAGE_CONTAINER}.{FINAL_IDX}."
HEAD_PREFIX = "feature_layer."
assert any(n.startswith(HEAD_PREFIX) for n, _ in model.named_parameters())
print("Stage container:", repr(STAGE_CONTAINER), "| final stage:", FINAL_STAGE_PREFIX)


def select_trainable(model):
    norm_param_names = set()
    for mname, m in model.named_modules():
        if isinstance(m, norm_types):
            for pname, _ in m.named_parameters(recurse=False):
                norm_param_names.add(f"{mname}.{pname}" if mname else pname)
    groups = {}
    for name, _ in model.named_parameters():
        low = name.lower()
        in_final = name.startswith(FINAL_STAGE_PREFIX)
        moe_ok = S2_MOE_SCOPE == "all" or in_final
        if name.startswith(HEAD_PREFIX):
            groups[name] = "embedding_head"
        elif in_final:
            groups[name] = "final_stage"
        elif moe_ok and any(k in low for k in MOE_EXPERT_KEYS):
            groups[name] = "moe_experts"
        elif moe_ok and any(k in low for k in MOE_ROUTER_KEYS):
            groups[name] = "moe_router"
        elif name in norm_param_names:
            groups[name] = "normalization"
    return groups


# --- 8. Evaluation helpers -------------------------------------------
s2_metadata = pd.read_csv(META_PATH)
DIST_M = {1: 4.2, 2: 2.6, 3: 1.0}


@torch.inference_mode()
def embed_df(model, df, batch_size=32):
    loader = DataLoader(SCfaceDataset(df), batch_size=batch_size, shuffle=False, num_workers=2)
    embs, ids = [], []
    for x, y in loader:
        out = model(x.to(device))
        out = out[0] if isinstance(out, (tuple, list)) else out
        embs.append(F.normalize(out.float(), dim=1).cpu())
        ids.append(y)
    return torch.cat(embs), torch.cat(ids)


def evaluate_split(model, split):
    """Closed-set identification against one frontal gallery image per identity."""
    was_training = model.training
    model.eval()
    gal = s2_metadata.query("split == @split and role == 'gallery'").reset_index(drop=True)
    prb = s2_metadata.query("split == @split and role == 'probe'").reset_index(drop=True)
    g, gid = embed_df(model, gal)
    p, pid = embed_df(model, prb)
    ranked = gid[(p @ g.T).argsort(dim=1, descending=True)]
    correct = ranked == pid[:, None]
    df = prb.copy()
    df["predicted_id"] = ranked[:, 0].numpy()
    df["rank1_correct"] = correct[:, 0].numpy()
    df["rank5_correct"] = correct[:, :5].any(dim=1).numpy()
    by_dist = (df.groupby("distance_label")
                 .agg(rank1=("rank1_correct", "mean"), rank5=("rank5_correct", "mean"),
                      n_probes=("rank1_correct", "size")).reset_index())
    by_dist[["rank1", "rank5"]] *= 100
    by_dist["distance_m"] = by_dist.distance_label.map(DIST_M)
    if was_training:
        model.train()
    return dict(rank1=100 * df.rank1_correct.mean(), rank5=100 * df.rank5_correct.mean(),
                by_distance=by_dist, predictions=df)


# --- 9. Training dataset and BN-safe train mode ----------------------
s2_train_transform = transforms.Compose(
    ([transforms.RandomHorizontalFlip()] if S2_HFLIP else []) + [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
s2_train_dataset = datasets.ImageFolder(Path(OUTPUT) / "world", transform=s2_train_transform)
assert {int(c) for c in s2_train_dataset.classes} == set(WORLD)


def set_train_mode(model):
    """Train mode everywhere, except BatchNorm keeps its pretrained statistics."""
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


def frozen_fingerprint(model, trainable):
    return {n: p.detach().double().sum().item()
            for n, p in model.named_parameters() if n not in trainable}


# --- 10. AMP patch (idempotent; needed because class rebinding is in memory)
import backbones.swin_moe as swin_moe

_src_file = Path(swin_moe.__file__)
_src = _src_file.read_text()
_old = "gate_lookup[flat_pair_id] = flat_gate_vals\n"
_new = "gate_lookup[flat_pair_id] = flat_gate_vals.to(gate_lookup.dtype)  # AMP fix\n"
if _new not in _src:
    assert _src.count(_old) == 1, "Expected line not found exactly once; check swin_moe.py"
    _src_file.write_text(_src.replace(_old, _new))
    print("Patched", _src_file)
swin_moe = importlib.reload(swin_moe)
_rebound = 0
for m in model.modules():
    cls = type(m)
    if cls.__module__ == swin_moe.__name__ and hasattr(swin_moe, cls.__name__):
        m.__class__ = getattr(swin_moe, cls.__name__)
        _rebound += 1
print("Modules rebound to patched classes:", _rebound)

set_train_mode(model)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    _o = model(torch.randn(2, 3, 120, 120, device=device))
model.eval()
print("AMP forward OK:", (_o[0] if isinstance(_o, (tuple, list)) else _o).shape)
del _o
torch.cuda.empty_cache()

# --- 11. Reload saved Stage 0 / Stage 2 results (no retraining) ------
s2_summary = pd.read_csv(RESULTS / "stage2_dev_summary.csv")
_d = pd.read_csv(RESULTS / "stage2_dev_distance_results.csv")
s2_dist = {int(s): g.drop(columns="seed").reset_index(drop=True) for s, g in _d.groupby("seed")}
print("Loaded Stage 2 summary for seeds:", sorted(s2_dist))

# --- 12. Sanity check: everything the ablations need exists ----------
_needed = ["ROOT", "OUTPUT", "META_PATH", "RESULTS", "checkpoint_path", "device", "model",
           "WORLD", "DEV", "TEST", "SCfaceDataset", "transform", "seed_stage1",
           "cosface_loss", "select_trainable", "evaluate_split", "embed_df",
           "set_train_mode", "frozen_fingerprint", "s2_train_dataset", "s2_metadata",
           "s2_summary", "s2_dist", "S2_SEEDS", "S2_USE_AMP", "S2_AUX_LOSS_WEIGHT",
           "S2_WEIGHT_DECAY", "S2_POLY_POWER", "S2_GRAD_CLIP", "S2_BATCH_SIZE",
           "hf_hub_download", "math", "time", "json", "nn"]
_missing = [n for n in _needed if n not in dir()]
assert not _missing, f"Still missing: {_missing}"
print("\nResume complete - the ablation cells can run now.")
