# Reproducibility

Everything needed to reproduce the SCface results from scratch, in order.

## Hardware and software

Recorded automatically by every run into `project/results/environment.json`.
All reported results (Stages 0–2, Test, efficiency) were produced locally on the
machine below. Stage 2 fits in 8 GB at batch 8 with AMP, AdamW `foreach=False`,
and gradients freed right after each optimiser step (~40 s per epoch).

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB |
| CPU | Intel64 Family 6 Model 198 (x86-64) |
| OS | Windows 11 |
| Python | 3.10 (conda env `scface`) |
| PyTorch / CUDA / cuDNN | 2.11.0+cu128 / 12.8 / 9.1.9 |

Hardware dependencies: an NVIDIA GPU with CUDA is required for Stage 1/2
(AMP is CUDA-only; ~8 GB VRAM is enough at batch size 8). Stage 0 runs on CPU.
Disk: ~1 GB for the two checkpoints plus ~0.5 GB per saved Stage 2 checkpoint.

## Environment

```
conda create -n scface python=3.10
conda activate scface
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Experimental configuration

The configuration lives in `S1`, `S2` and `FULL_FT` at the top of
`run_train.py` (identical to the project spec). Each run writes its exact
settings to `checkpoints/<run>/*_settings.json` and into the checkpoint itself.

| | Stage 1 | Stage 2 | Full-FT ablation |
| --- | --- | --- | --- |
| Trainable | CosFace classifier | last Swin stage, MoE experts + router, norms, embedding head, classifier | everything |
| Epochs (warm-up) | 10 (2) | 15 (1), best epoch on Dev | 5 (1) |
| LR / batch | 1e-3 / 16 | 1e-5 / 8 | 5e-6 / 8 |
| Optimiser | AdamW | AdamW, poly decay, AMP | same as Stage 2 |

Model: FaceMoE `swin_moe` (upstream Swin-B config), 512-d embedding,
N=3 experts, top-k=2. CosFace s=64, m=0.4. Seeds 0, 1, 2.

## Checkpoint conversion

The HuggingFace `model.pt` is a plain backbone state dict. Stage 1 re-saves
the (frozen) backbone as `checkpoints/stage1_seed<s>/checkpoint_gpu_0.pt`
under the `state_dict_backbone` key expected by upstream `train_fc.py`, with
the CosFace weights under `state_dict_softmax_fc`. It then reloads that file
and asserts Dev Rank-1/Rank-5 equal the Stage 0 zero-shot numbers exactly,
so the conversion is verified before any adaptation.

## End-to-end process

```
python run_stage0.py                              # preprocess + align + zero-shot Dev
python run_stage0.py --efficiency                 # active params + latency
python run_train.py --stage 1 --seeds 0 1 2       # classifier warm-up (+ conversion check)
python run_train.py --stage 2 --seeds 0 1 2       # partial fine-tuning, Dev selection
python run_train.py --summarize                   # Dev mean +/- std
# --- selection is now fixed; score Test exactly once ---
python run_stage0.py --split test                 # zero-shot on Test
python run_train.py --test                        # each fine-tuned seed on Test + mean +/- std
```

Optional ablations: `python run_train.py --stage 2 --full-ft --seeds 0 1 2`
(scored by the same `--test`) and `python run_stage0.py --checkpoint briar`.

`--test` refuses to re-score a seed whose Test CSV exists.

## Preprocessing

`run_stage0.py` (or `scripts/preprocess_scface.py`) downloads SCface, keeps
`<id>_frontal.jpg` as gallery and visible-light `<id>_cam{1-5}_{1-3}.jpg` as
probes (2,080 of the 4,160 images; IR cams 6-7 and rotated mugshots are not
part of the protocol), aligns with the `all.txt` eye landmarks to 120x120,
and writes World identities 1-43 in ImageFolder layout. Dev = 44-87,
Test = 88-130.

## Performance reproduction report

Filled from the shipped `results/` folder (copied from `project/results/` after the runs above).

| Model | Split | Rank-1 | Rank-5 | 4.2 m | 2.6 m | 1.0 m |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot TinyFace | Dev | 96.52 | 99.39 | 93.64 | 95.91 | 100.00 |
| Partial FT (3 seeds) | Dev | 99.44 ± 0.09 | 100.00 ± 0.00 | 98.79 ± 0.26 | 99.55 ± 0.00 | 100.00 ± 0.00 |
| Zero-shot TinyFace | Test | 97.67 | 99.69 | 94.88 | 98.60 | 99.53 |
| Partial FT (3 seeds) | Test | 99.43 ± 0.09 | 100.00 ± 0.00 | 98.29 ± 0.27 | 100.00 ± 0.00 | 100.00 ± 0.00 |

Distance columns are Rank-1. Local run (RTX 5060 Laptop), seeds 0, 1, 2, 15
epochs each, best Dev epoch selected (9, 3, 2). Evaluation runs in
`model.eval()` mode. A first set of runs scored Dev in train mode, where drop_path
is random, so all seeds were retrained and Test was re-scored. The retrain was
forced by the bug, not by the Test numbers. Old Test: 99.53 ± 0.16, archived in
`project/archive/stage2_trainmode_eval_bug/`. An earlier Colab run
had scored Test for its own seed 0 checkpoint (97.52 / 99.69 zero-shot,
99.38 / 100.00 fine-tuned); nothing was tuned on those numbers.

Efficiency: 464.0M total / 338.9M active parameters (73.0%), 43.7 ms per image.

Charts: `python scripts/make_figures.py --release`. Failure cases (`failures_*.png`,
probe | wrong match | true identity) are regenerated in `project/figures/` when a
checkpoint is scored, because they show SCface faces and are not shipped.

## Single inference command

```
python run_stage0.py --checkpoint trained_model/checkpoint_gpu_0.pt --split dev
```
