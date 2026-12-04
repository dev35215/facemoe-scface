#!/usr/bin/env python
"""FaceMoE -> SCface, Stage 0 zero-shot evaluation. One file, one command.

    python run_stage0.py

Does everything in order, skipping whatever is already done:

    1. Resolve all paths relative to this file (no absolute paths anywhere)
    2. Clone the upstream FaceMoE code if missing
    3. Download the TinyFace checkpoint if missing
    4. Ensure metadata.csv exists:
         - rebuild it from already-aligned images, or
         - align the images from SCface (downloading SCface if needed)
    5. Evaluate zero-shot: Rank-1 / Rank-5 overall and per capture distance
    6. Write CSVs into <project>/results/

Useful flags:

    --project-root DIR   folder holding data/, weights/, results/  (default ./project)
    --scface-root DIR    local SCface_database (default: download via kagglehub)
    --split dev|test     dev for all development work; test only once, at the end
    --device cpu|cuda    default auto
    --checkpoint tinyface|briar|stage2|full_ft|PATH
                         stage2 / full_ft download this project's fine-tuned models
    --efficiency         also report active parameters and per-image latency
    --force-preprocess   re-align every image even if metadata.csv exists
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

# --------------------------------------------------------------------- config

FACEMOE_REPO_URL = "https://github.com/Kartik-3004/FaceMoE.git"
HF_REPO = "kartiknarayan/FaceMoE"
CHECKPOINT_FILES = {
    "tinyface": "swin4m_exp_3_k_2_tinyface_full/model.pt",
    "briar": "swin4m_exp_3_k_2_briar_full/model.pt",
}
# this project's fine-tuned models (seed 2), downloaded into trained_model/
RELEASED_REPO = "dev35215/facemoe-scface"
RELEASED_FILES = {
    "stage2": "stage2/checkpoint_gpu_0.pt",
    "full_ft": "full_ft/checkpoint_gpu_0.pt",
}

IMAGE_SIZE = 120
EMBED_DIM = 512
NUM_EXPERTS = 3
TOP_K = 2

WORLD = set(range(1, 44))
DEV = set(range(44, 88))
TEST = set(range(88, 131))
assert WORLD.isdisjoint(DEV) and WORLD.isdisjoint(TEST) and DEV.isdisjoint(TEST)

DISTANCE_M = {1: 4.2, 2: 2.6, 3: 1.0}
GALLERY_RE = re.compile(r"(\d+)_frontal")
PROBE_RE = re.compile(r"(\d+)_cam([1-5])_([1-3])")
IMAGE_SUFFIXES = {".jpg", ".jpeg"}

EXPECTED_COUNTS = {("world", "gallery"): 43, ("world", "probe"): 645,
                   ("dev", "gallery"): 44, ("dev", "probe"): 660,
                   ("test", "gallery"): 43, ("test", "probe"): 645}


def step(number: int, text: str) -> None:
    print(f"\n[{number}/6] {text}")
    print("-" * (len(text) + 8))


# ---------------------------------------------------------------------- paths


class Paths:
    """Everything derived from this file's location, so the repo is portable."""

    def __init__(self, project_root: str | None = None, facemoe_src: str | None = None):
        self.repo_root = Path(__file__).resolve().parent
        self.project_root = Path(project_root).expanduser().resolve() if project_root \
            else (self.repo_root / "project")
        self.facemoe_src = Path(facemoe_src).expanduser().resolve() if facemoe_src \
            else (self.repo_root / "FaceMoE")

    @property
    def processed(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def metadata(self) -> Path:
        return self.project_root / "data" / "splits" / "metadata.csv"

    @property
    def weights(self) -> Path:
        return self.project_root / "weights"

    @property
    def results(self) -> Path:
        return self.project_root / "results"

    @property
    def figures(self) -> Path:
        return self.project_root / "figures"

    def ensure_dirs(self) -> "Paths":
        for d in (self.processed, self.metadata.parent, self.weights,
                  self.results, self.figures, self.project_root / "checkpoints"):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def report(self) -> None:
        rows = [("repo root", self.repo_root), ("project root", self.project_root),
                ("FaceMoE source", self.facemoe_src), ("processed images", self.processed),
                ("metadata.csv", self.metadata), ("weights", self.weights),
                ("results", self.results)]
        width = max(len(name) for name, _ in rows)
        for name, path in rows:
            print(f"  {name:<{width}}  {'OK     ' if path.exists() else 'MISSING'}  {path}")

    def find_processed(self) -> Path | None:
        """Tolerate a flattened layout such as project/processed."""
        if any(self.processed.rglob("*.jpg")):
            return self.processed
        for candidate in sorted(self.project_root.rglob("processed")):
            if candidate.is_dir() and any(candidate.rglob("*.jpg")):
                print(f"  NOTE: using {candidate}")
                return candidate
        return None


# ------------------------------------------------------------- preprocessing


def subject_split(subject_id: int) -> str:
    if subject_id in WORLD:
        return "world"
    if subject_id in DEV:
        return "dev"
    if subject_id in TEST:
        return "test"
    raise ValueError(f"Unknown subject ID: {subject_id}")


def parse_name(stem: str):
    """-> (subject_id, role, camera, distance_index)."""
    m = GALLERY_RE.fullmatch(stem)
    if m:
        return int(m.group(1)), "gallery", None, None
    m = PROBE_RE.fullmatch(stem)
    if m:
        return int(m.group(1)), "probe", int(m.group(2)), int(m.group(3))
    raise ValueError(f"Unexpected filename: {stem}")


def align_face(image, points, output_size: int = IMAGE_SIZE):
    """Eye-based similarity transform: rotation + uniform scale + translation."""
    import cv2

    src = np.asarray(points[:2], dtype=np.float32)
    dst = np.asarray([[0.38 * output_size, 0.38 * output_size],
                      [0.62 * output_size, 0.38 * output_size]], dtype=np.float32)
    u, v = src[1] - src[0], dst[1] - dst[0]
    denom = float(np.linalg.norm(u))
    if denom < 1e-6:
        raise ValueError("Coincident eye coordinates.")
    scale = float(np.linalg.norm(v)) / denom
    angle = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    A = np.array([[c, -s], [s, c]], dtype=np.float32)
    t = dst.mean(axis=0) - A @ src.mean(axis=0)
    M = np.column_stack((A, t))
    return cv2.warpAffine(image, M, (output_size, output_size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def locate_scface(scface_root: str | None) -> Path:
    if scface_root:
        root = Path(scface_root).expanduser().resolve()
        for candidate in (root, root / "SCface_database"):
            if (candidate / "all.txt").is_file():
                return candidate
        hits = list(root.rglob("all.txt"))
        if hits:
            return hits[0].parent
        raise FileNotFoundError(f"Could not find all.txt under {root}")

    import kagglehub

    print("  Downloading SCface via kagglehub ...")
    root = Path(kagglehub.dataset_download("yazkarajih/scface"))
    db = root / "SCface_database"
    if (db / "all.txt").is_file():
        return db
    hits = list(root.rglob("all.txt"))
    if not hits:
        raise FileNotFoundError(f"all.txt not found under {root}")
    return hits[0].parent


def store_relative(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def write_metadata(records: list[dict], paths: Paths) -> pd.DataFrame:
    metadata = pd.DataFrame.from_records(records)
    counts = metadata.groupby(["split", "role"]).size().to_dict()
    print(metadata.groupby(["split", "role"]).size().to_string())
    if counts != EXPECTED_COUNTS:
        print("\n  WARNING: counts differ from the full dataset."
              "\n           Results from a partial dataset are not comparable"
              "\n           to the published SCface protocol.")
    else:
        print("\n  All 2080 images accounted for.")
    paths.metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(paths.metadata, index=False)
    print("  Wrote", paths.metadata)
    return metadata


def rebuild_metadata(paths: Paths, processed: Path) -> pd.DataFrame:
    """Reconstruct metadata.csv from aligned images. No SCface needed."""
    records, skipped = [], []
    for image in sorted(processed.rglob("*.jpg")):
        try:
            sid, role, camera, distance = parse_name(image.stem)
        except ValueError as exc:
            skipped.append(f"{image.name}: {exc}")
            continue
        split = subject_split(sid)
        parts = image.relative_to(processed).parts
        if parts and parts[0] in {"world", "dev", "test"} and parts[0] != split:
            skipped.append(f"{image.name}: in '{parts[0]}/' but subject {sid} is '{split}'")
            continue
        records.append(dict(image_path=store_relative(image, paths.project_root),
                            subject_id=sid, split=split, role=role,
                            camera=camera, distance_label=distance))
    if not records:
        raise RuntimeError(f"No recognisable images under {processed}")
    if skipped:
        print(f"  {len(skipped)} file(s) skipped; first few:")
        for line in skipped[:5]:
            print("   ", line)
    return write_metadata(records, paths)


def preprocess_from_scface(paths: Paths, scface_root: str | None) -> pd.DataFrame:
    """Align all 2080 images from the raw dataset."""
    import cv2
    from PIL import Image

    db_root = locate_scface(scface_root)
    print("  SCface database:", db_root)

    gallery_dir = db_root / "mugshot_frontal_cropped_all"
    probe_dir = db_root / "surveillance_cameras_all"
    for d in (gallery_dir, probe_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing directory: {d}")

    gallery = sorted(p for p in gallery_dir.iterdir()
                     if p.is_file() and GALLERY_RE.fullmatch(p.stem)
                     and p.suffix.lower() in IMAGE_SUFFIXES)
    probes = sorted(p for p in probe_dir.iterdir()
                    if p.is_file() and PROBE_RE.fullmatch(p.stem)
                    and p.suffix.lower() in IMAGE_SUFFIXES)
    print(f"  Gallery images: {len(gallery)} | Probe images: {len(probes)}")
    images = gallery + probes

    annotation_path = db_root / "all.txt"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotation file: {annotation_path}")
    landmarks: dict[str, np.ndarray] = {}
    with annotation_path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            landmarks[parts[0]] = np.asarray(
                [float(x) for x in parts[1:]], dtype=np.float32).reshape(4, 2)
    missing = [p.name for p in images if p.stem not in landmarks]
    if missing:
        raise ValueError(f"Missing landmarks for {len(missing)} images, e.g. {missing[:5]}")

    records, failures = [], []
    for path in tqdm(images, desc="  Aligning"):
        try:
            sid, role, camera, distance = parse_name(path.stem)
            split = subject_split(sid)
            dest = (paths.processed / "world" / f"{sid:03d}") if split == "world" \
                else (paths.processed / split / role)
            dest.mkdir(parents=True, exist_ok=True)
            out = dest / f"{path.stem}.jpg"

            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                raise ValueError("unreadable image")
            aligned = align_face(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                                 landmarks[path.stem])
            Image.fromarray(aligned).save(out, quality=95)
            records.append(dict(image_path=store_relative(out, paths.project_root),
                                subject_id=sid, split=split, role=role,
                                camera=camera, distance_label=distance))
        except Exception as exc:
            failures.append((str(path), str(exc)))

    if failures:
        for path, err in failures[:10]:
            print(f"    FAILED {path}: {err}")
        raise RuntimeError(f"{len(failures)} image(s) failed")
    return write_metadata(records, paths)


# -------------------------------------------------------------- metadata load


def _path_parts(raw: str) -> tuple[str, ...]:
    text = str(raw)
    if "\\" in text and "/" not in text:
        return PureWindowsPath(text).parts
    return PurePosixPath(text.replace("\\", "/")).parts


def resolve_image_path(raw: str, paths: Paths, processed: Path) -> Path:
    """Re-root a recorded path (often an absolute Colab Drive path) onto this machine."""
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
            candidate = processed.joinpath(*tail)
            if candidate.is_file():
                return candidate
    candidate = next(processed.rglob(Path(str(raw)).name), None)
    return candidate if candidate is not None else direct


def load_metadata(paths: Paths, processed: Path) -> pd.DataFrame:
    metadata = pd.read_csv(paths.metadata)
    metadata["image_path"] = [str(resolve_image_path(p, paths, processed))
                              for p in metadata.image_path]
    found = [Path(p).is_file() for p in metadata.image_path]
    if not all(found):
        print(f"  WARNING: {found.count(False)} of {len(found)} images not found; "
              "continuing with the rest.")
        metadata = metadata[found].reset_index(drop=True)
    if metadata.empty:
        raise RuntimeError("No usable images. Delete metadata.csv and re-run to rebuild.")
    return metadata


# ------------------------------------------------------------------ the model


def ensure_facemoe_src(paths: Paths) -> None:
    if not (paths.facemoe_src / "backbones").is_dir():
        print(f"  Cloning FaceMoE into {paths.facemoe_src} ...")
        subprocess.run(["git", "clone", "--depth", "1", FACEMOE_REPO_URL,
                        str(paths.facemoe_src)], check=True)
    if str(paths.facemoe_src) not in sys.path:
        sys.path.insert(0, str(paths.facemoe_src))
    print("  FaceMoE source:", paths.facemoe_src)


def fetch_checkpoint(paths: Paths, which: str) -> Path:
    if which in CHECKPOINT_FILES:
        repo, filename, folder = HF_REPO, CHECKPOINT_FILES[which], paths.weights
    elif which in RELEASED_FILES:
        repo, filename, folder = RELEASED_REPO, RELEASED_FILES[which], paths.repo_root / "trained_model"
    else:
        path = Path(which).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    local = folder / filename
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    print(f"  Downloading the {which} checkpoint ...")
    return Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=str(folder)))


def build_and_load(paths: Paths, checkpoint: Path, device):
    import torch
    from backbones import get_model

    model = get_model("swin_moe", dropout=0.0, fp16=False, num_features=EMBED_DIM,
                      num_experts=NUM_EXPERTS, k=TOP_K).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict_backbone" in state:
        state = state["state_dict_backbone"]
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"  Loaded | parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


# ------------------------------------------------------------------ evaluation


def evaluate(model, metadata: pd.DataFrame, split: str, device, batch_size: int,
             num_workers: int) -> dict:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    # Swin's stochastic depth (drop_path) is random in train mode; scoring must be deterministic.
    # The Stage 2 loop calls set_train_mode() at the start of every epoch, so this is safe there.
    model.eval()
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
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
            with Image.open(row.image_path) as image:
                return transform(image.convert("RGB")), int(row.subject_id)

    @torch.inference_mode()
    def embed(df, desc):
        loader = DataLoader(SCfaceDataset(df), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
        embeddings, ids = [], []
        for images, labels in tqdm(loader, desc=desc):
            out = model(images.to(device))
            out = out[0] if isinstance(out, (tuple, list)) else out
            embeddings.append(F.normalize(out.float(), dim=1).cpu())
            ids.append(labels)
        return torch.cat(embeddings), torch.cat(ids)

    gallery = metadata.query("split == @split and role == 'gallery'").reset_index(drop=True)
    probes = metadata.query("split == @split and role == 'probe'").reset_index(drop=True)
    if gallery.empty or probes.empty:
        raise ValueError(f"split {split!r}: {len(gallery)} gallery / {len(probes)} probes")
    if not gallery.subject_id.is_unique:
        raise ValueError("gallery must hold exactly one image per identity")
    print(f"  {len(gallery)} gallery identities | {len(probes)} probes")

    g, gid = embed(gallery, "  Gallery")
    p, pid = embed(probes, "  Probes ")

    ranked = gid[(p @ g.T).argsort(dim=1, descending=True)]
    correct = ranked == pid[:, None]

    df = probes.copy()
    df["predicted_id"] = ranked[:, 0].numpy()
    df["rank1_correct"] = correct[:, 0].numpy()
    df["rank5_correct"] = correct[:, :5].any(dim=1).numpy()

    by_distance = (df.groupby("distance_label")
                     .agg(rank1=("rank1_correct", "mean"), rank5=("rank5_correct", "mean"),
                          n_probes=("rank1_correct", "size")).reset_index())
    by_distance[["rank1", "rank5"]] *= 100
    by_distance["distance_m"] = by_distance.distance_label.map(DISTANCE_M)

    return dict(rank1=100 * float(df.rank1_correct.mean()),
                rank5=100 * float(df.rank5_correct.mean()),
                n_gallery=len(gallery), n_probes=len(probes),
                by_distance=by_distance, predictions=df)


def save_failure_cases(predictions: pd.DataFrame, metadata: pd.DataFrame, out_png: Path,
                       per_distance: int = 4) -> int:
    """Grid of Rank-1 failures: probe | wrongly matched gallery | true gallery."""
    from PIL import Image, ImageDraw

    wrong = predictions[~predictions.rank1_correct.astype(bool)]
    if wrong.empty:
        return 0
    wrong = wrong.groupby("distance_label", group_keys=False).head(per_distance)
    gallery = metadata[metadata.role == "gallery"].set_index("subject_id").image_path
    s = IMAGE_SIZE
    canvas = Image.new("RGB", (3 * s, len(wrong) * (s + 14)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(wrong.itertuples()):
        y = i * (s + 14)
        cells = [(row.image_path, f"probe {row.subject_id} @{DISTANCE_M[row.distance_label]}m"),
                 (gallery[row.predicted_id], f"pred {row.predicted_id}"),
                 (gallery[row.subject_id], f"true {row.subject_id}")]
        for j, (path, text) in enumerate(cells):
            with Image.open(path) as im:
                canvas.paste(im.convert("RGB").resize((s, s)), (j * s, y + 14))
            draw.text((j * s + 2, y), text, fill="black")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return len(wrong)


def environment() -> dict:
    """Hardware/software snapshot for the reproducibility report."""
    import platform

    import torch

    cuda = torch.cuda.is_available()
    return dict(python=platform.python_version(), os=platform.platform(),
                cpu=platform.processor() or platform.machine(),
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if cuda else None,
                gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
                if cuda else None)


def efficiency_report(model, device) -> dict:
    import torch

    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    experts = sum(p.numel() for n, p in params.items() if "expert" in n.lower())
    routers = sum(p.numel() for n, p in params.items()
                  if any(k in n.lower() for k in ("gate", "gating", "router", "wg")))
    active = total - experts * (NUM_EXPERTS - TOP_K) / NUM_EXPERTS

    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    use_cuda = torch.device(device).type == "cuda"
    with torch.inference_mode():
        for _ in range(20):
            model(x)
        if use_cuda:
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            times = []
            for _ in range(100):
                start.record()
                model(x)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
        else:
            import time
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                model(x)
                times.append((time.perf_counter() - t0) * 1000.0)

    t = np.asarray(times)
    return dict(total_params=total, expert_params=experts, router_params=routers,
                active_params=int(active), active_fraction=round(active / total, 4),
                num_experts=NUM_EXPERTS, top_k=TOP_K,
                ms_per_image_mean=round(float(t.mean()), 3),
                ms_per_image_median=round(float(np.median(t)), 3),
                ms_per_image_p95=round(float(np.percentile(t, 95)), 3),
                images_per_second=round(1000.0 / float(t.mean()), 2))


# ----------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--facemoe-src", default=None)
    ap.add_argument("--scface-root", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "world"])
    ap.add_argument("--checkpoint", default="tinyface")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--efficiency", action="store_true")
    ap.add_argument("--force-preprocess", action="store_true")
    args = ap.parse_args()

    paths = Paths(args.project_root, args.facemoe_src).ensure_dirs()

    step(1, "Paths")
    paths.report()

    step(2, "FaceMoE source")
    ensure_facemoe_src(paths)

    step(3, "Checkpoint")
    checkpoint = fetch_checkpoint(paths, args.checkpoint)
    print("  Using:", checkpoint)

    step(4, "Dataset and metadata")
    if args.force_preprocess or not paths.metadata.is_file():
        processed = None if args.force_preprocess else paths.find_processed()
        if processed is not None:
            print("  metadata.csv missing; rebuilding it from the aligned images.")
            rebuild_metadata(paths, processed)
        else:
            print("  Aligning images from the raw dataset.")
            preprocess_from_scface(paths, args.scface_root)
    else:
        print("  metadata.csv found.")
    processed = paths.find_processed() or paths.processed
    metadata = load_metadata(paths, processed)
    print(f"  {len(metadata)} images indexed")

    step(5, f"Zero-shot evaluation on the {args.split} split")
    import torch

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("  Device:", device,
          f"({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    if device.type == "cpu":
        print("  NOTE: CPU inference of 704 images takes several minutes.")
    if args.split == "test":
        print("  REMINDER: the Test split should be scored once, at the very end.")

    model = build_and_load(paths, checkpoint, device)
    result = evaluate(model, metadata, args.split, device, args.batch_size, args.num_workers)

    step(6, "Results")
    print(f"  Rank-1: {result['rank1']:.2f}%")
    print(f"  Rank-5: {result['rank5']:.2f}%\n")
    print(result["by_distance"].to_string(index=False))

    # custom checkpoints are tagged by their folder (e.g. stage2_seed0) so runs don't overwrite
    name = args.checkpoint if args.checkpoint in CHECKPOINT_FILES else checkpoint.parent.name
    tag = f"{name}_{args.split}"
    (paths.results / "environment.json").write_text(json.dumps(environment(), indent=2))
    n_fail = save_failure_cases(result["predictions"], metadata,
                                paths.figures / f"failures_{tag}.png")
    print(f"  {n_fail} failure cases -> {paths.figures / f'failures_{tag}.png'}")
    pd.DataFrame([dict(stage="zero_shot" if args.checkpoint in CHECKPOINT_FILES else name,
                       checkpoint=str(checkpoint), split=args.split,
                       rank1=result["rank1"], rank5=result["rank5"],
                       n_gallery=result["n_gallery"], n_probes=result["n_probes"],
                       device=str(device))]).to_csv(
        paths.results / f"stage0_overall_{tag}.csv", index=False)
    result["by_distance"].to_csv(paths.results / f"stage0_distance_{tag}.csv", index=False)
    result["predictions"].to_csv(paths.results / f"stage0_predictions_{tag}.csv", index=False)

    if args.efficiency:
        report = efficiency_report(model, device)
        print("\n" + json.dumps(report, indent=2))
        pd.DataFrame([report]).assign(device=str(device)).to_csv(
            paths.results / f"efficiency_{tag}.csv", index=False)

    print("\nDone. CSVs written to", paths.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
