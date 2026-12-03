# FaceMoE → SCface: Cross-Dataset Adaptation for Low-Resolution Face Recognition

ECCE 735 course project (Project 2). Reproduction and cross-dataset adaptation of
FaceMoE (Narayan & Patel, ECCV 2026) on the SCface surveillance dataset, starting
from the public TinyFace checkpoint.

- Code: [github.com/Kartik-3004/FaceMoE](https://github.com/Kartik-3004/FaceMoE) (cloned automatically into `FaceMoE/`)
- Weights: [huggingface.co/kartiknarayan/FaceMoE](https://huggingface.co/kartiknarayan/FaceMoE) (downloaded automatically)
- Data: [kaggle.com/datasets/yazkarajih/scface](https://www.kaggle.com/datasets/yazkarajih/scface) (downloaded automatically)

## Install

```
conda create -n scface python=3.10
conda activate scface
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Hardware, software versions and the full reproduction procedure are in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## What is in this repository

| Folder | Contents |
| --- | --- |
| `results/` | Final results from the reported run: every CSV (overall, per distance, per probe), efficiency, environment, per-epoch training logs (`training_logs/`) and a description of each figure (`figures/*.txt`) |
| `trained_model/` | Where the released model goes (Stage 2, seed 2). The 1.8 GB weights are not in git; see [trained_model/README.md](trained_model/README.md) |
| `project/` | Created when you run the code: dataset, downloaded weights, your own checkpoints and results. Not committed |

The released results and model are never overwritten. Training your own model writes
only to `project/`.

## Protocol

| Partition | Subject IDs | Use |
| --- | --- | --- |
| World | 1–43 | Training (ImageFolder layout) |
| Development | 44–87 | Model selection |
| Test | 88–130 | Final evaluation, scored once |

- Gallery: `<id>_frontal.jpg`. Probes: visible-light cameras 1–5 at three
  distances (4.2 m, 2.6 m, 1.0 m). 2,080 images in total.
- Every face is aligned with the SCface eye landmarks and resized to 120×120.
- Matching: L2-normalised embeddings compared by cosine similarity.
- Metrics: Rank-1 (primary) and Rank-5, overall and per distance, as mean ± std
  over seeds 0, 1 and 2.

## Model

FaceMoE `swin_moe` backbone (Swin-B configuration), 512-d embedding,
3 feed-forward experts, token-level top-2 routing, initialised from the TinyFace
`model.pt` checkpoint.

## Pipeline

| Stage | What trains | Settings |
| --- | --- | --- |
| 0 – zero-shot | nothing | TinyFace checkpoint as-is |
| 1 – classifier warm-up | CosFace classifier only (backbone frozen) | 10 epochs, 2 warm-up, LR 1e-3, batch 16 |
| 2 – partial fine-tuning | final Swin stage, MoE experts and router, norm layers, embedding head | 15 epochs (no early stopping), 1 warm-up, LR 1e-5, batch 8, AdamW, polynomial decay, AMP; best epoch picked on Dev |
| Ablation – full FT | all parameters | 5 epochs, LR 5e-6 |
| Ablation – BRIAR | nothing | BRIAR checkpoint zero-shot |

Stage 1 converts the checkpoint to `checkpoint_gpu_0.pt` (`state_dict_backbone`
key), reloads it, and stops unless it reproduces the Stage 0 numbers exactly.
Stage 2 checks after training that no frozen parameter changed.

## Commands

```
python run_stage0.py                              # preprocess, align, zero-shot on Dev
python run_stage0.py --efficiency                 # active parameters + latency per image
python run_train.py --stage 1 --seeds 0 1 2       # classifier warm-up
python run_train.py --stage 2 --seeds 0 1 2       # partial fine-tuning
python run_train.py --summarize                   # Dev mean ± std

# after model selection is final, score Test once:
python run_stage0.py --split test                 # zero-shot baseline
python run_train.py --test                        # fine-tuned seeds, mean ± std

# optional ablations
python run_train.py --stage 2 --full-ft --seeds 0 1 2
python run_stage0.py --checkpoint briar
```

`--test` refuses to re-score a seed that already has Test results.

**Single inference command** (any checkpoint, any split):

```
python run_stage0.py --checkpoint trained_model/checkpoint_gpu_0.pt --split dev
```

**Figures** (PNG charts are not committed; regenerate them from the CSVs):

```
python scripts/make_figures.py --release   # shipped results  -> results/figures/
python scripts/make_figures.py             # your own run     -> project/figures/
```

The failure-case grids show SCface faces, so they are not shipped either. They are
written to `project/figures/` whenever a checkpoint is scored with `run_stage0.py` or
`run_train.py --test`. This needs your own copy of the dataset.

## Outputs of your own runs

```
project/
    data/processed/      aligned 120x120 images (world/<id>/, dev|test/{gallery,probe}/)
    data/splits/         metadata.csv
    weights/             downloaded checkpoints
    checkpoints/         stage1_seed*/  stage2_seed*/  ablations/
    results/             CSVs: overall, per distance, per-probe predictions, efficiency, environment.json
    figures/             fig_*.png report figures, failures_*.png (probe | wrong match | true identity)
```

## Results

Local run (RTX 5060 Laptop), seeds 0, 1, 2, mean ± std. Stage 2 trains all 15
epochs and keeps the best Dev epoch (ties keep the earlier one): epochs 9, 3
and 2. Dev Rank-1 plateaus by epoch 5 in every seed; epochs 10–15 never improved it.

An earlier set of Stage 2 runs evaluated Dev with the model still in train mode,
so stochastic depth (drop_path) made every Dev score random and the selected
epochs unreliable. After fixing `evaluate()` to call `model.eval()`, all three
seeds were retrained and Test was re-scored. The retrain was forced by the
bug, not by the Test numbers. The new Test result (99.43) is lower than the old
one (99.53 ± 0.16). The old checkpoints and results are in
`project/archive/stage2_trainmode_eval_bug/`.

| Model | Split | Rank-1 | Rank-5 |
| --- | --- | --- | --- |
| Zero-shot TinyFace | Dev | 96.52 | 99.39 |
| Partial fine-tuning (3 seeds) | Dev | 99.44 ± 0.09 | 100.00 ± 0.00 |
| Zero-shot TinyFace | **Test** | **97.67** | **99.69** |
| Partial fine-tuning (3 seeds) | **Test** | **99.43 ± 0.09** | **100.00 ± 0.00** |

| Rank-1 by distance | 4.2 m | 2.6 m | 1.0 m |
| --- | --- | --- | --- |
| Zero-shot, Dev | 93.64 | 95.91 | 100.00 |
| Partial fine-tuning, Dev | 98.79 ± 0.26 | 99.55 ± 0.00 | 100.00 ± 0.00 |
| Zero-shot, Test | 94.88 | 98.60 | 99.53 |
| Partial fine-tuning, Test | 98.29 ± 0.27 | 100.00 ± 0.00 | 100.00 ± 0.00 |

An earlier Colab run (T4, seed 0 only, a different checkpoint) scored Test at
97.52 / 99.69 zero-shot and 99.38 / 100.00 after partial fine-tuning. Its
zero-shot Test Rank-1 differs from the local 97.67 by one probe (629 vs 630 of
645) for the same checkpoint, most likely a near-tied similarity resolved
differently on a different GPU.

Raw numbers behind every table are in `results/`. Run `python scripts/make_figures.py --release`
to draw the charts from them.

"Partial" fine-tuning unfreezes the MoE experts in every stage, so it trains
414.2M of 464.0M parameters (89.3%).

Efficiency (RTX 5060 Laptop, batch 1, fp32): 464.0M total parameters, 338.9M
active per token with top-2 of 3 experts (73.0%), 43.7 ms per image
(22.9 images/s).

## Repository contents

| Path | Purpose |
| --- | --- |
| `run_stage0.py` | Preprocessing, alignment, zero-shot / any-checkpoint evaluation, efficiency, failure cases |
| `run_train.py` | Stage 1, Stage 2, full-FT ablation, multi-seed summary, one-time Test scoring |
| `scripts/make_figures.py` | Report charts from saved results (`--release` for the shipped ones) |
| `scripts/preprocess_scface.py` | Standalone alignment and `metadata.csv` writer |
| `scripts/rebuild_metadata.py` | Rebuild `metadata.csv` from already aligned images |
| `scripts/stage0_zero_shot.py` | Modular Stage 0 using `src/` |
| `src/` | Shared helpers (paths, model loading, evaluation, alignment, metrics) |
| `notebooks/resume_after_restart.py` | Colab helper used during development |

## References

This project builds on the following work. Please cite them if you use this repository.

**FaceMoE** (model, code and TinyFace checkpoint). Kartik Narayan and Vishal M. Patel,
*FaceMoE: Mixture of Experts for Low-Resolution Face Recognition*, ECCV 2026.
[Paper](https://arxiv.org/pdf/2606.32040) ·
[Project page](https://kartik-3004.github.io/FaceMoE/) ·
[Code](https://github.com/Kartik-3004/FaceMoE) (MIT licence) ·
[Weights](https://huggingface.co/kartiknarayan/FaceMoE)

**SCface** (dataset). Mislav Grgic, Kresimir Delac and Sonja Grgic,
*SCface – surveillance cameras face database*, Multimedia Tools and Applications,
51(3):863–879, 2011. [doi:10.1007/s11042-009-0417-2](https://doi.org/10.1007/s11042-009-0417-2) ·
[Official site](https://www.scface.org/)

```bibtex
@inproceedings{narayan2026facemoe,
  title     = {FaceMoE: Mixture of Experts for Low-Resolution Face Recognition},
  author    = {Narayan, Kartik and Patel, Vishal M.},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}

@article{grgic2011scface,
  title   = {{SCface} -- surveillance cameras face database},
  author  = {Grgic, Mislav and Delac, Kresimir and Grgic, Sonja},
  journal = {Multimedia Tools and Applications},
  volume  = {51},
  number  = {3},
  pages   = {863--879},
  year    = {2011},
  doi     = {10.1007/s11042-009-0417-2}
}
```

The FaceMoE code is not copied into this repository. It is cloned from the official
repository into `FaceMoE/` at run time, and its MIT licence applies to it.

## Data and licensing

SCface is licence-restricted: request it from the authors through the
[official site](https://www.scface.org/) and follow its release agreement. No SCface
images are stored in this repository. `.gitignore` excludes `project/`, `FaceMoE/` and
all checkpoint files, and the code regenerates the aligned images from your own copy
of the dataset. The download step uses a
[Kaggle mirror](https://www.kaggle.com/datasets/yazkarajih/scface) for convenience.
You are responsible for having the right to use it.
