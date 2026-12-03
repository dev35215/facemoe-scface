#!/usr/bin/env python
"""Bake the web demo: run Stage 0 and Stage 2 on one split, write webapp/data/demo.js.

    python webapp/export_demo.py                       # Test split, every checkpoint found
    python webapp/export_demo.py --stage2 path/to/checkpoint_gpu_0.pt

The web app is static and only reads what this script writes, so it plays back
the same way on any machine (no GPU needed while filming).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.evaluation import DISTANCE_M, embed_dataframe, load_metadata  # noqa: E402
from src.model_loading import build_model, fetch_checkpoint, load_backbone, resolve_device  # noqa: E402
from src.paths import add_path_arguments, paths_from_args  # noqa: E402

TOP_K = 5


def run_stage(model, gallery, probes, device) -> dict:
    g, gid = embed_dataframe(model, gallery, device)
    p, pid = embed_dataframe(model, probes, device)
    scores, order = (p @ g.T).sort(dim=1, descending=True)
    ranked = gid[order]
    correct = ranked == pid[:, None]
    r1, r5 = correct[:, 0], correct[:, :TOP_K].any(dim=1)

    by_distance = {}
    for label, metres in DISTANCE_M.items():
        mask = (probes.distance_label == label).to_numpy()
        by_distance[str(metres)] = dict(rank1=100 * float(r1[mask].float().mean()),
                                        rank5=100 * float(r5[mask].float().mean()),
                                        n=int(mask.sum()))
    return dict(
        rank1=100 * float(r1.float().mean()),
        rank5=100 * float(r5.float().mean()),
        by_distance=by_distance,
        # per probe: top-5 [subject_id, cosine]
        matches=[[[int(ranked[i, k]), round(float(scores[i, k]), 4)] for k in range(TOP_K)]
                 for i in range(len(probes))],
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(ap)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--stage2", default=None,
                    help="Stage 2 checkpoint (default: project/checkpoints/stage2_seed0/checkpoint_gpu_0.pt)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    paths = paths_from_args(args)
    meta = load_metadata(paths)
    gallery = meta.query("split == @args.split and role == 'gallery'").reset_index(drop=True)
    probes = meta.query("split == @args.split and role == 'probe'").reset_index(drop=True)

    stage2 = Path(args.stage2) if args.stage2 else paths.checkpoints / "stage2_seed0" / "checkpoint_gpu_0.pt"
    checkpoints = {"stage0": fetch_checkpoint(paths, "tinyface")}
    if stage2.is_file():
        checkpoints["stage2"] = stage2
    else:
        print(f"WARNING: no Stage 2 checkpoint at {stage2}; exporting Stage 0 only.")

    device = resolve_device(args.device)
    model = build_model(paths, device)
    stages = {}
    for name, ckpt in checkpoints.items():
        print(f"{name}: {ckpt}")
        load_backbone(model, ckpt, strict=True)
        stages[name] = run_stage(model, gallery, probes, device)
        print(f"  Rank-1 {stages[name]['rank1']:.2f} | Rank-5 {stages[name]['rank5']:.2f}")

    # Copy the aligned 120x120 crops next to the page.
    media = HERE / "media"
    shutil.rmtree(media, ignore_errors=True)
    for sub, df in (("gallery", gallery), ("probe", probes)):
        (media / sub).mkdir(parents=True)
        for src in df.image_path:
            shutil.copy2(src, media / sub / Path(src).name)

    demo = dict(
        split=args.split,
        gallery=[dict(id=int(r.subject_id), img=f"media/gallery/{Path(r.image_path).name}")
                 for r in gallery.itertuples()],
        probes=[dict(id=int(r.subject_id), cam=int(r.camera),
                     distance=DISTANCE_M[int(r.distance_label)],
                     img=f"media/probe/{Path(r.image_path).name}")
                for r in probes.itertuples()],
        stages=stages,
    )
    for s in stages.values():  # self-check: exported top-1 agrees with the reported Rank-1
        hits = sum(m[0][0] == p["id"] for m, p in zip(s["matches"], demo["probes"]))
        assert abs(100 * hits / len(demo["probes"]) - s["rank1"]) < 1e-3  # float32 mean

    out = HERE / "data" / "demo.js"
    out.parent.mkdir(exist_ok=True)
    # A .js file (not .json) so the page also works opened straight from disk.
    out.write_text("window.DEMO = " + json.dumps(demo, separators=(",", ":")) + ";\n")
    print(f"Wrote {out} ({len(probes)} probes, {len(gallery)} identities, stages: {list(stages)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
