# Trained model

The released model is **Stage 2 partial fine-tuning, seed 2**: the seed with the best
Dev Rank-1 (99.55%, selected at epoch 2). Its scores are in `../results/`
(`stage2_*_seed2.csv`): Test Rank-1 99.38%, Rank-5 100%.

The checkpoint `checkpoint_gpu_0.pt` (1.8 GB) is **not stored in git**, because it is
over GitHub's file size limit. Put the file in this folder, then run:

```
python run_stage0.py --checkpoint trained_model/checkpoint_gpu_0.pt --split dev
```

The file uses the upstream FaceMoE layout: backbone under `state_dict_backbone`,
CosFace classifier under `state_dict_softmax_fc`, plus the training settings.

To train your own model instead, follow the README. New runs are written to
`project/checkpoints/` and never touch this folder.
