# Sentinel MoE: web demo

A static surveillance console that plays back real model output on the SCface Test split.

```
python webapp/export_demo.py              # run Stage 0 (+ Stage 2 if found), bake data/demo.js and media/
python -m http.server 8765 -d webapp      # then open http://localhost:8765
```

Stage 2 is read from `project/checkpoints/stage2_seed0/checkpoint_gpu_0.pt`, or pass
`--stage2 <path>`. Without it, the Stage 2 option shows "not exported".

## Live recognition (`#live`)

Upload photos or videos and recognise faces against your own watchlist. This needs the
model running locally:

```
python webapp/server.py                   # loads FaceMoE on the GPU, serves http://127.0.0.1:8765
```

- **Watchlist:** enter a name, add one or more photos, then "Add to watchlist". Or add the
  43 SCface Test subjects with one click. The watchlist is kept in memory only; restarting
  the server clears it.
- **Input:** drop a photo or video. Faces are found with OpenCV YuNet
  (`project/weights/face_detection_yunet_2023mar.onnx`), aligned on the eyes exactly like
  the SCface crops, and matched to the watchlist identity with the highest cosine similarity.
  A face scoring under the threshold slider (default 0.38) is labelled Unknown (threshold calibrated on the Dev split:
  rejects 98.3% of strangers, accepts 92.7% of enrolled faces at 1.0 m).
- **Video:** the browser samples about 2 frames per second, sends each one, then plays the
  video back with the boxes drawn on. Click a detection to jump to it.
- `samples/` has a test group photo and a test video built from SCface Test images.
- The server listens on 127.0.0.1 only, so uploads never leave this machine.

Filming keys: `←` `→` step probes · `A` auto-scan · `S` switch Stage 0 / Stage 2.
Views: `#identify` (live match) and `#report` (accuracy, model facts, every miss).

`media/` and `data/` hold SCface crops and are git-ignored (licence-restricted).
