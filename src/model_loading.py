"""Build the Swin-MoE backbone and load FaceMoE checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from .paths import ProjectPaths

HF_REPO = "kartiknarayan/FaceMoE"
TINYFACE_FILE = "swin4m_exp_3_k_2_tinyface_full/model.pt"
BRIAR_FILE = "swin4m_exp_3_k_2_briar_full/model.pt"


def resolve_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fetch_checkpoint(paths: ProjectPaths, which: str = "tinyface") -> Path:
    """Return a local checkpoint path, downloading from the Hub if needed."""
    filename = {"tinyface": TINYFACE_FILE, "briar": BRIAR_FILE}[which]
    local = paths.weights / filename
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    paths.weights.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(repo_id=HF_REPO, filename=filename,
                                 local_dir=str(paths.weights))
    return Path(downloaded)


def build_model(paths: ProjectPaths, device, num_features: int = 512,
                num_experts: int = 3, k: int = 2, dropout: float = 0.0,
                fp16: bool = False):
    """Instantiate the architecture from the upstream FaceMoE package."""
    paths.ensure_facemoe_src()
    from backbones import get_model  # available once FaceMoE is on sys.path

    return get_model("swin_moe", dropout=dropout, fp16=fp16,
                     num_features=num_features, num_experts=num_experts,
                     k=k).to(device)


def load_backbone(model, source, strict: bool = True):
    """Load a checkpoint (path, or an already-loaded dict) into `model`."""
    state = source
    if isinstance(source, (str, Path)):
        state = torch.load(source, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict_backbone" in state:
        state = state["state_dict_backbone"]
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    info = model.load_state_dict(state, strict=strict)
    model.eval()
    return info


def patch_swin_moe_for_amp(model) -> int:
    """Cast fp16 gate values to gate_lookup's dtype so AMP works.

    Idempotent: edits backbones/swin_moe.py once, then rebinds the live
    model's submodules to the reloaded classes. Must be re-run after any
    interpreter restart, because the rebinding lives in memory.
    """
    import importlib

    import backbones.swin_moe as swin_moe

    src_file = Path(swin_moe.__file__)
    src = src_file.read_text()
    old = "gate_lookup[flat_pair_id] = flat_gate_vals\n"
    new = "gate_lookup[flat_pair_id] = flat_gate_vals.to(gate_lookup.dtype)  # AMP fix\n"
    if new not in src:
        if src.count(old) != 1:
            raise RuntimeError("Expected gate_lookup line not found exactly once in swin_moe.py")
        src_file.write_text(src.replace(old, new))

    swin_moe = importlib.reload(swin_moe)
    rebound = 0
    for module in model.modules():
        cls = type(module)
        if cls.__module__ == swin_moe.__name__ and hasattr(swin_moe, cls.__name__):
            module.__class__ = getattr(swin_moe, cls.__name__)
            rebound += 1
    return rebound
