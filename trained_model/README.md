---
license: other
license_name: research-non-commercial
library_name: pytorch
tags:
- face-recognition
- low-resolution
- mixture-of-experts
---

# Trained model

The released model is **Stage 2 partial fine-tuning, seed 2**: the seed with the best
Dev Rank-1 (99.55%, selected at epoch 2). Its scores are in `../results/`
(`stage2_*_seed2.csv`): Test Rank-1 99.38%, Rank-5 100%.

The checkpoint `checkpoint_gpu_0.pt` (1.8 GB) is **not stored in git**, because it is
over GitHub's file size limit. It is hosted on Hugging Face:
[huggingface.co/dev35215/facemoe-scface](https://huggingface.co/dev35215/facemoe-scface).
The repository also holds the full fine-tuning ablation model (seed 2, Dev Rank-1 99.55%,
Test Rank-1 99.38%) under `full_ft/`. The code downloads either model into this folder
the first time you use it:

```
python run_stage0.py --checkpoint stage2 --split dev
python run_stage0.py --checkpoint full_ft --split dev
```

The file uses the upstream FaceMoE layout: backbone under `state_dict_backbone`,
CosFace classifier under `state_dict_softmax_fc`, plus the training settings.

## Terms of use

**Research and non-commercial use only.** This model was fine-tuned on the SCface
database, whose release agreement forbids any commercial use of the database "in whole
or in part". Do not use this model for commercial purposes. The FaceMoE code and base
weights it builds on are MIT-licensed.

Portions of the research in this paper use the SCface database of facial images. Credit
is hereby given to the University of Zagreb, Faculty of Electrical Engineering and
Computing for providing the database of facial images. If you use this model, also cite
the SCface and FaceMoE papers listed in the main README.

To train your own model instead, follow the README. New runs are written to
`project/checkpoints/` and never touch this folder.
