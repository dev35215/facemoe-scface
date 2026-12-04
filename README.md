# FaceMoE → SCface: Cross-Dataset Adaptation for Low-Resolution Face Recognition

COSC 635 course project (Project 2). Reproduction and cross-dataset adaptation of
FaceMoE (Narayan & Patel, ECCV 2026) on the SCface surveillance dataset, starting
from the public TinyFace checkpoint.

- Code: [github.com/Kartik-3004/FaceMoE](https://github.com/Kartik-3004/FaceMoE) (cloned automatically into `FaceMoE/`)
- Weights: [huggingface.co/kartiknarayan/FaceMoE](https://huggingface.co/kartiknarayan/FaceMoE) (downloaded automatically)
- Data: [kaggle.com/datasets/yazkarajih/scface](https://www.kaggle.com/datasets/yazkarajih/scface) (downloaded automatically)

## Installation

### Prerequisites

- Anaconda or Miniconda
- NVIDIA GPU with CUDA support
- Compatible NVIDIA GPU driver

### 1. Create a Conda environment

```bash
conda create -n scface python=3.10
conda activate scface
```

### 2. Install PyTorch with CUDA support

Install PyTorch and torchvision with CUDA support according
to your system configuration.

Refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/)
to select the appropriate CUDA version.

For example, for CUDA 12.8:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify CUDA availability

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The expected output is:

```text
True
```

> **Note:** This project requires a CUDA-enabled NVIDIA GPU.
> CPU-only execution is not supported.

Hardware, software versions and the full reproduction procedure are in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Trained models (skip training)

Both fine-tuned models are on Hugging Face:
[huggingface.co/dev35215/facemoe-scface](https://huggingface.co/dev35215/facemoe-scface).

| Model | File | Dev Rank-1 | Test Rank-1 |
| --- | --- | --- | --- |
| Partial fine-tuning (Stage 2, seed 2) | `stage2/checkpoint_gpu_0.pt` | 99.55 | 99.38 |
| Full fine-tuning (ablation, seed 2) | `full_ft/checkpoint_gpu_0.pt` | 99.55 | 99.38 |

The code downloads them for you (1.8 GB each, saved to `trained_model/` the first time):

```
python run_stage0.py --checkpoint stage2 --split dev     # partial fine-tuning
python run_stage0.py --checkpoint full_ft --split dev    # full fine-tuning
```

This also prepares the SCface data if it isn't there yet. To download a model by hand
instead: `hf download dev35215/facemoe-scface stage2/checkpoint_gpu_0.pt --local-dir trained_model`.
The models are for non-commercial research only (see [Data and licensing](#data-and-licensing)).

## What is in this repository

| Folder | Contents |
| --- | --- |
| `results/` | Final results from the reported run: every CSV (overall, per distance, per probe) for zero-shot, Stage 2 and both ablations, efficiency, environment, per-epoch training logs (`training_logs/`, ablations in `training_logs/ablations/`) and a description of each figure (`figures/*.txt`) |
| `trained_model/` | Where the downloaded models go (Stage 2 and full fine-tuning, seed 2). The 1.8 GB weights are not in git; download them from [Hugging Face](https://huggingface.co/dev35215/facemoe-scface) (see [trained_model/README.md](trained_model/README.md)) |
| `project/` | Created when you run the code: dataset, downloaded weights, your own checkpoints and results. Not committed |

The released results and model are never overwritten. Training your own model writes
only to `project/`.

## Protocol

| Partition | Subject IDs | Use |
| --- | --- | --- |
| World | 1–43 | Training (ImageFolder layout) |
| Development | 44–87 | Model selection |
| Test | 88–130 | Final evaluation, scored after model selection on Dev |

- Gallery: `<id>_frontal.jpg`. Probes: visible-light cameras 1–5 at three
  distances (4.2 m, 2.6 m, 1.0 m). 2,080 images in total.
- Every face is aligned with the SCface eye landmarks and resized to 120×120.
- Matching: L2-normalised embeddings compared by cosine similarity.
- Metrics: Rank-1 (primary) and Rank-5, overall and per distance, as mean ± std
  over seeds 0, 1 and 2.

## Model

FaceMoE `swin_moe` backbone (Swin Transformer adapted to 120×120 faces: 6×6 patches, window 5, embedding dim 384, three stages with depths [2, 18, 2]), 512-d embedding,
3 feed-forward experts, token-level top-2 routing, initialised from the TinyFace
`model.pt` checkpoint.

## Pipeline

| Stage | What trains | Settings |
| --- | --- | --- |
| 0 – zero-shot | nothing | TinyFace checkpoint as-is |
| 1 – classifier warm-up | CosFace classifier only (backbone frozen) | 10 epochs, 2 warm-up, LR 1e-3, batch 16 |
| 2 – partial fine-tuning | final Swin stage, MoE experts and router, norm layers, embedding head | 15 epochs (no early stopping), 1 warm-up, LR 1e-5, batch 8, AdamW, polynomial decay, AMP; best epoch picked on Dev |
| Ablation – full FT | all parameters | 5 epochs, 1 warm-up, LR 5e-6, batch 8; otherwise as Stage 2 |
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
python run_stage0.py --split test                 # Test score of the original TinyFace model (no training)
python run_train.py --test                        # Test score of each fine-tuned model (Stage 2 and full-FT ablation), then mean ± std
python score_test.py                              # both of the above in one go + Stage 0 vs Stage 2 comparison table

# ablations
python run_train.py --stage 2 --full-ft --seeds 0 1 2
python run_stage0.py --checkpoint briar --split dev
python run_stage0.py --checkpoint briar --split test
```

Each model is scored on Test only once. If its Test results already exist, they are reused.

**Single inference command** (any checkpoint, any split; `stage2` and `full_ft` download
the released models, or pass a path to your own `checkpoint_gpu_0.pt`):

```
python run_stage0.py --checkpoint stage2 --split dev
```

**Figures** (PNG charts are not committed; regenerate them from the CSVs):

```
python scripts/make_figures.py --release   # shipped results  -> results/figures/
python scripts/make_figures.py             # your own run     -> project/figures/
```

This draws 11 charts: primary comparison and accuracy by distance (Dev and Test), zero-shot
camera × distance, Stage 1 and Stage 2 training curves, parameter counts, and the three
ablation charts (accuracy, training curves, cost). Each has a matching `.txt` description in
`results/figures/`.

The failure-case grids show SCface faces, so they are not shipped either. They are
written to `project/figures/` whenever a checkpoint is scored with `run_stage0.py` or
`run_train.py --test` (or `score_test.py`). This needs your own copy of the dataset.

## Outputs of your own runs

```
project/
    data/processed/      aligned 120x120 images (world/<id>/, dev|test/{gallery,probe}/)
    data/splits/         metadata.csv
    weights/             downloaded checkpoints
    checkpoints/         stage1_seed*/  stage2_seed*/  ablations/
    results/             CSVs: overall, per distance, per-probe predictions, efficiency, environment.json,
                         test_stage0_vs_stage2.csv (from score_test.py)
    figures/             fig_*.png report figures, failures_*.png (probe | wrong match | true identity)
```

## Results

Local run (RTX 5060 Laptop), seeds 0, 1, 2, mean ± std. Stage 2 trains all 15
epochs and keeps the best Dev epoch (ties keep the earlier one): epochs 9, 3
and 2. Dev Rank-1 plateaus by epoch 5 in every seed; epochs 10–15 never improved it.

| Model | Split | Rank-1 | Rank-5 | Rank-1 change vs zero-shot TinyFace |
| --- | --- | --- | --- | --- |
| Zero-shot TinyFace | Dev | 96.52 | 99.39 | – |
| Partial fine-tuning (3 seeds) | Dev | 99.44 ± 0.09 | 100.00 ± 0.00 | +3.03% |
| Full fine-tuning, ablation (3 seeds) | Dev | 99.39 ± 0.15 | 100.00 ± 0.00 | +2.97% |
| Zero-shot BRIAR, ablation | Dev | 86.67 | 96.36 | −10.21% |
| Zero-shot TinyFace | **Test** | **97.67** | **99.69** | – |
| Partial fine-tuning (3 seeds) | **Test** | **99.43 ± 0.09** | **100.00 ± 0.00** | **+1.80%** |
| Full fine-tuning, ablation (3 seeds) | Test | 99.38 ± 0.00 | 100.00 ± 0.00 | +1.75% |
| Zero-shot BRIAR, ablation | Test | 93.33 | 98.29 | −4.44% |

| Rank-1 by distance | 4.2 m | 2.6 m | 1.0 m |
| --- | --- | --- | --- |
| Zero-shot TinyFace, Dev | 93.64 | 95.91 | 100.00 |
| Partial fine-tuning, Dev | 98.79 ± 0.26 | 99.55 ± 0.00 | 100.00 ± 0.00 |
| Full fine-tuning, Dev | 98.64 ± 0.45 | 99.55 ± 0.00 | 100.00 ± 0.00 |
| Zero-shot BRIAR, Dev | 83.18 | 86.36 | 90.45 |
| Zero-shot TinyFace, Test | 94.88 | 98.60 | 99.53 |
| Partial fine-tuning, Test | 98.29 ± 0.27 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Full fine-tuning, Test | 98.14 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Zero-shot BRIAR, Test | 90.70 | 91.63 | 97.67 |

**Test: Stage 0 vs Stage 2** (output of `python score_test.py`, saved as
`results/test_stage0_vs_stage2.csv`):

| Subset | Stage 0 Rank-1 | Stage 2 Rank-1 | Stage 0 Rank-5 | Stage 2 Rank-5 | Rank-1 increase |
| --- | --- | --- | --- | --- | --- |
| Overall | 97.67 | 99.43 ± 0.09 | 99.69 | 100.00 ± 0.00 | +1.80% |
| 4.2 m | 94.88 | 98.29 ± 0.27 | 99.53 | 100.00 ± 0.00 | +3.59% |
| 2.6 m | 98.60 | 100.00 ± 0.00 | 99.53 | 100.00 ± 0.00 | +1.42% |
| 1.0 m | 99.53 | 100.00 ± 0.00 | 100.00 | 100.00 ± 0.00 | +0.47% |

The gain is largest on the smallest faces (4.2 m) and smallest at 1.0 m, where zero-shot
was already near 100%.


Raw numbers behind every table are in `results/`. Run `python scripts/make_figures.py --release`
to draw the charts from them.

"Partial" fine-tuning unfreezes the MoE experts in every stage, so it trains
414.2M of 464.0M parameters (89.3%).

**Ablation: full fine-tuning** (all 464.0M parameters, 5 epochs, LR 5e-6, 3 seeds, best
Dev epochs 2, 4, 2). Test Rank-1 increases by 1.75% over zero-shot (97.67 → 99.38),
against 1.80% for partial fine-tuning; the two differ by one probe in one of three runs.
Unfreezing the remaining 49.8M parameters adds no accuracy, and each epoch takes about 1.4×
longer (about 112 s against about 78 s). Both strategies reach their Dev plateau within 1–2
epochs (98.94 mean Dev Rank-1 after epoch 1 for both). Every full fine-tuning run misses the
same four 4.2 m Test probes as two of the partial runs. Charts: `fig_ablation_*.png`;
numbers: `results/full_ft_*.csv`.

Full fine-tuning *matches* partial fine-tuning rather than performing worse. Every full
fine-tuning run gets 641 of 645 Test probes right, the same as two of the three partial
runs; the third partial run gets 642. Likely reasons it adds nothing (not tested
separately):

- Partial fine-tuning already trains 89.3% of the network, because the MoE experts in every
  stage are unfrozen. Full fine-tuning adds only the patch embedding and the early-stage
  attention layers, which encode generic low-level features that the TinyFace checkpoint
  already handles well.
- Only four hard Test probes remain wrong (long-range, mostly camera 5), the same for both
  strategies. They look limited by image quality rather than by which layers are trained.
- World has only 43 identities, too little data for the extra parameters to learn anything
  new.
- Full fine-tuning had a smaller budget (5 epochs, LR 5e-6, against 15 epochs, LR 1e-5) and
  ends at a higher training loss (about 0.18 against 0.05), yet reaches the same Dev
  accuracy. The comparison is therefore not compute-matched. A full fine-tuning run with the
  Stage 2 settings would test whether the budget matters; it was not run.

Partial fine-tuning is the better choice: the same accuracy at about 1.4× less time per epoch.

**Ablation: BRIAR initialisation** (zero-shot, same architecture). Rank-1 is 10.21% lower
than TinyFace zero-shot on Dev (96.52 → 86.67) and 4.44% lower on Test (97.67 → 93.33), and
lower even at 1.0 m. Its errors are spread over all cameras and distances and cluster on a
few identities (Dev subject 78 is wrong on all 15 of its probes), so TinyFace is the right
starting checkpoint for SCface. BRIAR was scored zero-shot only, not fine-tuned. Numbers:
`results/stage0_*_briar_*.csv`.

Efficiency (RTX 5060 Laptop, batch 1, fp32): 464.0M total parameters, 338.9M
active per token with top-2 of 3 experts (73.0%), 43.7 ms per image
(22.9 images/s).

## Repository contents

| Path | Purpose |
| --- | --- |
| `run_stage0.py` | Preprocessing, alignment, zero-shot / any-checkpoint evaluation, efficiency, failure cases |
| `score_test.py` | Test split for Stage 0 and Stage 2 in one go, with a side-by-side table (never re-scores a model) |
| `run_train.py` | Stage 1, Stage 2, full-FT ablation, multi-seed summary, one-time Test scoring |
| `scripts/make_figures.py` | Report charts from saved results (`--release` for the shipped ones) |
| `scripts/preprocess_scface.py` | Standalone alignment and `metadata.csv` writer |
| `scripts/rebuild_metadata.py` | Rebuild `metadata.csv` from already aligned images |
| `scripts/stage0_zero_shot.py` | Modular Stage 0 using `src/` |
| `src/` | Shared helpers (paths, model loading, evaluation, alignment, metrics) |
| `notebooks/resume_after_restart.py` | Colab helper used during development |
| `webapp/` | Optional browser demo of the model on the SCface Test split (see [webapp/README.md](webapp/README.md)) |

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
@misc{narayan2026facemoemixtureexpertslowresolution,
      title={FaceMoE: Mixture of Experts for Low-Resolution Face Recognition}, 
      author={Kartik Narayan and Vishal M. Patel},
      year={2026},
      eprint={2606.32040},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.32040}, 
}

@article{scface,
author = {Grgic, Mislav and Delac, Kresimir and Grgic, Sonja},
title = {SCface --- surveillance cameras face database},
year = {2011},
issue_date = {February  2011},
publisher = {Kluwer Academic Publishers},
address = {USA},
volume = {51},
number = {3},
issn = {1380-7501},
url = {https://doi.org/10.1007/s11042-009-0417-2},
doi = {10.1007/s11042-009-0417-2},
abstract = {In this paper we describe a database of static images of human faces. Images were taken in uncontrolled indoor environment using five video surveillance cameras of various qualities. Database contains 4,160 static images (in visible and infrared spectrum) of 130 subjects. Images from different quality cameras should mimic real-world conditions and enable robust face recognition algorithms testing, emphasizing different law enforcement and surveillance use case scenarios. In addition to database description, this paper also elaborates on possible uses of the database and proposes a testing protocol. A baseline Principal Component Analysis (PCA) face recognition algorithm was tested following the proposed protocol. Other researchers can use these test results as a control algorithm performance score when testing their own algorithms on this dataset. Database is available to research community through the procedure described at www.scface.org .},
journal = {Multimedia Tools Appl.},
month = feb,
pages = {863–879},
numpages = {17},
keywords = {Video surveillance cameras, Face recognition, Face database}
}
```

**SCface acknowledgement** (required by the SCface release agreement): Portions of the
research in this paper use the SCface database of facial images. Credit is hereby given
to the University of Zagreb, Faculty of Electrical Engineering and Computing for providing
the database of facial images.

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

Under the agreement, SCface may be used for academic or scientific research only, never
commercially, and only subjects 001, 002, 045 and 102 may appear in published documents.
This is why the failure-case grids (which show other subjects) are not shipped. Do not
put them in reports or slides. The same non-commercial restriction applies to models
trained with this code, including the released model.
