#!/usr/bin/env python
"""Score the held-out Test split for Stage 0 (zero-shot) and Stage 2 (partial FT), side by side.

    python score_test.py

1. Stage 0: the original TinyFace checkpoint, no training (runs `run_stage0.py --split test`).
2. Stage 2: every finished project/checkpoints/stage2_seed*/ model (runs `run_train.py --test`,
   which also scores any finished ablations/full_ft_seed*/ model).
3. Prints one comparison table, Stage 0 vs Stage 2 only: overall and per distance,
   Rank-1 / Rank-5, mean +/- std.

Test is scored once: a model that already has Test results in project/results/ is not
re-scored, its saved numbers are reused. Run this only after model selection on Dev is final.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

from run_stage0 import Paths, ensure_facemoe_src, load_metadata
from run_train import test_once

DIST = {4.2: "4.2 m", 2.6: "2.6 m", 1.0: "1.0 m"}


def stage0(paths: Paths) -> None:
    if (paths.results / "stage0_overall_tinyface_test.csv").is_file():
        print("Stage 0: already scored on Test, reusing saved results")
        return
    print("Stage 0: scoring the TinyFace checkpoint on Test")
    subprocess.run([sys.executable, str(Path(__file__).with_name("run_stage0.py")),
                    "--split", "test"], check=True)


def stage2(paths: Paths) -> None:
    if not paths.metadata.is_file():
        raise FileNotFoundError(f"metadata.csv not found at {paths.metadata}; run `python run_stage0.py` first")
    ensure_facemoe_src(paths)
    metadata = load_metadata(paths, paths.find_processed() or paths.processed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2: scoring fine-tuned models on Test ({device})")
    test_once(paths, device, metadata)


def table(res: Path) -> pd.DataFrame:
    """Rows: overall + each distance. Columns: Stage 0 and Stage 2 (mean +/- std) Rank-1/Rank-5."""
    z_all = pd.read_csv(res / "stage0_overall_tinyface_test.csv").iloc[0]
    z_d = pd.read_csv(res / "stage0_distance_tinyface_test.csv").set_index("distance_m")
    s_all = pd.concat(pd.read_csv(f) for f in sorted(res.glob("stage2_test_summary_seed*.csv")))
    s_d = pd.concat(pd.read_csv(f) for f in sorted(res.glob("stage2_test_distance_seed*.csv")))
    assert s_d.seed.nunique() == len(s_all), "summary and per-distance files cover different seeds"

    def fmt(x):  # mean +/- std over seeds
        return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"

    rows = [dict(subset="Overall",
                 s0_rank1=f"{z_all.rank1:.2f}", s2_rank1=fmt(s_all.test_rank1),
                 s0_rank5=f"{z_all.rank5:.2f}", s2_rank5=fmt(s_all.test_rank5),
                 rank1_increase=f"{100 * (s_all.test_rank1.mean() / z_all.rank1 - 1):+.2f}%")]
    for d, name in DIST.items():
        g = s_d[s_d.distance_m == d]
        rows.append(dict(subset=name,
                         s0_rank1=f"{z_d.rank1[d]:.2f}", s2_rank1=fmt(g.rank1),
                         s0_rank5=f"{z_d.rank5[d]:.2f}", s2_rank5=fmt(g.rank5),
                         rank1_increase=f"{100 * (g.rank1.mean() / z_d.rank1[d] - 1):+.2f}%"))
    return pd.DataFrame(rows).rename(columns={
        "s0_rank1": "Stage 0 Rank-1", "s2_rank1": "Stage 2 Rank-1",
        "s0_rank5": "Stage 0 Rank-5", "s2_rank5": "Stage 2 Rank-5",
        "rank1_increase": "Rank-1 increase"})


def main() -> int:
    paths = Paths(None, None).ensure_dirs()
    stage0(paths)
    stage2(paths)
    n = len(list(paths.results.glob("stage2_test_summary_seed*.csv")))
    out = table(paths.results)
    print(f"\nTest split: Stage 0 (zero-shot) vs Stage 2 (partial FT, {n} runs, mean ± std)\n")
    print(out.to_string(index=False))
    out.to_csv(paths.results / "test_stage0_vs_stage2.csv", index=False)
    print("\nSaved:", paths.results / "test_stage0_vs_stage2.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
