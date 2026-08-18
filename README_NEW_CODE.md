# New code added to complete the resume bullets

Drop these files into your repo's root (or a `src/` folder, adjusting imports
if needed). They were smoke-tested end-to-end on synthetic data (see below).

| File | Resume bullet it completes |
|---|---|
| `utils.py` | Bullet 1 — `spline_interpolate`, `smooth_trajectory`, `simulate_missing_frames`, `mpjpe` (used everywhere else too) |
| `dataset.py` | Bullet 2 — windowing, masking pipeline, Human3.6M `.npz` loader |
| `models_bilstm.py` | Bullet 2 — stacked BiLSTM + additive self-attention model |
| `train.py` | Bullet 2 — training loop, masked L1 reconstruction loss, checkpointing |
| `evaluate.py` | Bullet 2 — MPJPE quantitative comparison (classical vs. BiLSTM), qualitative plot |
| `video_to_pseudo_mocap.py` | Bullet 3 — MediaPipe extraction → classical cleanup → BiLSTM refinement → pseudo-MoCap output |

## Run order

```bash
pip install -r requirements.txt

# 1. Train on Human3.6M 2D keypoints (from Assignment Week 4.ipynb's data source)
python train.py --data data_2d_h36m_cpn_ft_h36m_dbb.npz --epochs 50

# 2. Quantitatively evaluate: classical baseline vs. BiLSTM+attention
python evaluate.py --data data_2d_h36m_cpn_ft_h36m_dbb.npz --checkpoint checkpoints/best.pt

# 3. Hybrid pipeline on a real video -> pseudo-MoCap
python video_to_pseudo_mocap.py --video my_clip.mp4 --checkpoint checkpoints/best.pt --out pseudo_mocap.npy
```

## Known gap you'll still want to close

`video_to_pseudo_mocap.py` extracts MediaPipe's 33-landmark skeleton, but a
checkpoint trained on Human3.6M's 17-joint layout won't line up dimensionally
(the script raises a clear error if you try to mix them). You need a small
landmark-remapping function (MediaPipe 33 → H36M 17) before the BiLSTM
refinement step will work on real video — this is a ~20-line joint-index
lookup table, not a modeling problem, but it's on you to define since it
depends on which 17 joints you standardized on for training.
