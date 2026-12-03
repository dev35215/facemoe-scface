#!/usr/bin/env python
"""Stage 0: zero-shot evaluation of a FaceMoE checkpoint on SCface.

No parameters are updated. Gallery and probe embeddings are L2-normalised and
compared by cosine similarity.

    python scripts/stage0_zero_shot.py
    python scripts/stage0_zero_shot.py --project-root ./project --split dev
    python scripts/stage0_zero_shot.py --checkpoint briar --device cpu

Model selection must use the Development split only; pass --split test exactly
once, at the end of the project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import (  # noqa: E402
    active_parameter_count,
    evaluate_split,
    load_metadata,
    measure_latency,
)
from src.model_loading import (  # noqa: E402
    build_model,
    fetch_checkpoint,
    load_backbone,
    resolve_device,
)
from src.paths import add_path_arguments, paths_from_args  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(ap)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "world"])
    ap.add_argument("--checkpoint", default="tinyface",
                    help="'tinyface', 'briar', or a path to a .pt file")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="Keep 0 on Windows unless this script is guarded by __main__")
    ap.add_argument("--num-experts", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--efficiency", action="store_true",
                    help="Also report active parameters and per-image latency")
    ap.add_argument("--tag", default=None, help="Suffix for the output file names")
    args = ap.parse_args()

    paths = paths_from_args(args).ensure_dirs()
    print(paths.describe(), "\n")

    metadata = load_metadata(paths)
    print(f"metadata.csv: {len(metadata)} rows")
    print(metadata.groupby(["split", "role"]).size().to_string(), "\n")

    device = resolve_device(args.device)
    print("Device:", device)
    if device.type == "cpu":
        print("NOTE: running on CPU. Stage 0 will work but takes several minutes.")

    checkpoint = args.checkpoint
    if checkpoint in {"tinyface", "briar"}:
        checkpoint = fetch_checkpoint(paths, checkpoint)
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    print("Checkpoint:", checkpoint)

    model = build_model(paths, device, num_experts=args.num_experts, k=args.top_k)
    load_backbone(model, checkpoint, strict=True)
    for p in model.parameters():
        p.requires_grad = False
    print(f"Loaded | parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    result = evaluate_split(model, metadata, args.split, device,
                            batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"Rank-1 ({args.split}): {result['rank1']:.2f}%")
    print(f"Rank-5 ({args.split}): {result['rank5']:.2f}%\n")
    print(result["by_distance"].to_string(index=False))

    tag = args.tag or f"{args.checkpoint if isinstance(args.checkpoint, str) else 'ckpt'}_{args.split}"
    overall = pd.DataFrame([dict(stage="zero_shot", checkpoint=str(checkpoint),
                                 split=args.split, rank1=result["rank1"],
                                 rank5=result["rank5"], n_gallery=result["n_gallery"],
                                 n_probes=result["n_probes"], device=str(device))])
    overall.to_csv(paths.results / f"stage0_overall_{tag}.csv", index=False)
    result["by_distance"].to_csv(paths.results / f"stage0_distance_{tag}.csv", index=False)
    result["predictions"].to_csv(paths.results / f"stage0_predictions_{tag}.csv", index=False)

    if args.efficiency:
        counts = active_parameter_count(model, args.num_experts, args.top_k)
        print("\n" + json.dumps(counts, indent=2))
        bench = [measure_latency(model, device, batch_size=1, amp=False)]
        if device.type == "cuda":
            bench.append(measure_latency(model, device, batch_size=1, amp=True))
            bench.append(measure_latency(model, device, batch_size=32, amp=False))
        efficiency = pd.DataFrame(bench).assign(**counts, device=str(device))
        print("\n", efficiency.round(3).to_string(index=False))
        efficiency.to_csv(paths.results / f"efficiency_{tag}.csv", index=False)

    print("\nResults written to", paths.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
