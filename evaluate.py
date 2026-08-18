"""
evaluate.py
-----------
Loads a trained checkpoint and reports quantitative reconstruction
quality (MPJPE on held-out, originally-missing frames) comparing:

    1. Classical baseline  (spline interpolation + Gaussian smoothing only)
    2. BiLSTM+attention model (trained on top of the classical baseline)

against the ground-truth sequence. Also saves a per-joint trajectory
comparison plot for qualitative inspection.

Usage
-----
    python evaluate.py --data /path/to/data_2d_h36m_cpn_ft_h36m_dbb.npz \
                        --checkpoint checkpoints/best.pt \
                        --num-samples 20
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_h36m_npz
from models_bilstm import build_model
from utils import (
    classical_reconstruct,
    flatten_pose,
    mpjpe,
    simulate_missing_frames,
    unflatten_pose,
)


def evaluate_window(model, seq, window_len, missing_ratio, device, rng):
    """Run both classical-only and BiLSTM-refined reconstruction on one window; return MPJPEs."""
    T = seq.shape[0]
    if T < window_len:
        return None

    start = int(rng.integers(0, T - window_len + 1))
    window = seq[start : start + window_len]  # (T, J, D)

    mask = simulate_missing_frames(window, missing_ratio=missing_ratio, rng=rng)
    coarse = classical_reconstruct(window, mask)  # classical baseline

    mask_channel = mask.astype(np.float32).reshape(-1, 1)
    x = np.concatenate([flatten_pose(coarse), mask_channel], axis=-1)
    x_t = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)  # (1, T, D_in)

    with torch.no_grad():
        pred_flat = model(x_t).squeeze(0).cpu().numpy()  # (T, J*D)

    J, D = window.shape[1], window.shape[2]
    pred = unflatten_pose(pred_flat, J, D)

    err_classical = mpjpe(coarse, window, mask=mask)
    err_model = mpjpe(pred, window, mask=mask)

    return {
        "err_classical": err_classical,
        "err_model": err_model,
        "window": window,
        "coarse": coarse,
        "pred": pred,
        "mask": mask,
    }


def plot_comparison(result, joint_idx=0, coord_idx=0, out_path="comparison.png"):
    window, coarse, pred, mask = (
        result["window"],
        result["coarse"],
        result["pred"],
        result["mask"],
    )
    t = np.arange(window.shape[0])

    plt.figure(figsize=(10, 4))
    plt.plot(t, window[:, joint_idx, coord_idx], label="ground truth", linewidth=2)
    plt.plot(t, coarse[:, joint_idx, coord_idx], "--", label="classical (spline+Gaussian)")
    plt.plot(t, pred[:, joint_idx, coord_idx], ":", label="BiLSTM+attention", linewidth=2)
    plt.scatter(t[~mask], window[~mask, joint_idx, coord_idx], color="red", s=15, label="missing frames", zorder=5)
    plt.xlabel("frame")
    plt.ylabel(f"joint {joint_idx}, coord {coord_idx}")
    plt.title("Reconstruction comparison on missing frames")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--key", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--window-len", type=int, default=64)
    parser.add_argument("--missing-ratio", type=float, default=0.25)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out-dir", type=str, default="eval_out")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"Loading sequences from {args.data} ...")
    sequences = load_h36m_npz(args.data, key=args.key)

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model = build_model(
        num_joints=ckpt["num_joints"],
        dim=ckpt["dim"],
        hidden_dim=ckpt["args"]["hidden_dim"],
        num_layers=ckpt["args"]["num_layers"],
    ).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    classical_errs, model_errs = [], []
    saved_plot = False

    valid_sequences = [s for s in sequences if s.shape[0] >= args.window_len]
    if not valid_sequences:
        raise ValueError("No sequence is long enough for the requested window_len.")

    for i in range(args.num_samples):
        seq = valid_sequences[rng.integers(0, len(valid_sequences))]
        result = evaluate_window(model, seq, args.window_len, args.missing_ratio, args.device, rng)
        if result is None:
            continue
        classical_errs.append(result["err_classical"])
        model_errs.append(result["err_model"])

        if not saved_plot:
            plot_comparison(result, out_path=os.path.join(args.out_dir, "comparison.png"))
            saved_plot = True

    classical_errs = np.array(classical_errs)
    model_errs = np.array(model_errs)

    print("\n=== Evaluation results (MPJPE, missing frames only) ===")
    print(f"Classical (spline+Gaussian) : mean={classical_errs.mean():.4f}  std={classical_errs.std():.4f}")
    print(f"BiLSTM + attention          : mean={model_errs.mean():.4f}  std={model_errs.std():.4f}")
    improvement = 100 * (1 - model_errs.mean() / classical_errs.mean())
    print(f"Relative improvement        : {improvement:.1f}%")
    print(f"\nComparison plot saved to {os.path.join(args.out_dir, 'comparison.png')}")


if __name__ == "__main__":
    main()
