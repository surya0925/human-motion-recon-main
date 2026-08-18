"""
train.py
--------
Trains the BiLSTMAttentionInpainter on windowed, masked Human3.6M
sequences. Loss is computed ONLY on the frames that were originally
missing (mask == False), which is what makes this a temporal-inpainting
objective rather than plain sequence autoencoding.

Usage
-----
    python train.py --data /path/to/data_2d_h36m_cpn_ft_h36m_dbb.npz \
                     --epochs 50 --batch-size 32 --window-len 64

Outputs
-------
    checkpoints/best.pt       -- best validation-loss checkpoint
    checkpoints/last.pt       -- final-epoch checkpoint
    checkpoints/history.json  -- per-epoch train/val loss log
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import PoseInpaintingDataset, load_h36m_npz
from models_bilstm import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    pred, target : (B, T, J*D)
    mask : (B, T) bool, True = observed (i.e. NOT missing).
    Loss is averaged only over frames where mask == False (the frames
    that had to be inpainted).
    """
    missing = ~mask  # (B, T)
    if missing.sum() == 0:
        # no missing frames in this batch (shouldn't normally happen)
        return torch.tensor(0.0, device=pred.device, requires_grad=True)

    diff = (pred - target).abs().mean(dim=-1)  # (B, T)
    loss = diff[missing].mean()
    return loss


def run_epoch(model, loader, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, n_batches = 0.0, 0

    torch.set_grad_enabled(train)
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)

        pred = model(x)
        loss = masked_l1_loss(pred, y, mask)

        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to Human3.6M-style .npz")
    parser.add_argument("--key", type=str, default=None, help="Optional top-level npz key override")
    parser.add_argument("--window-len", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--missing-ratio", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading sequences from {args.data} ...")
    sequences = load_h36m_npz(args.data, key=args.key)
    print(f"Loaded {len(sequences)} sequences.")

    full_dataset = PoseInpaintingDataset(
        sequences,
        window_len=args.window_len,
        stride=args.stride,
        missing_ratio=args.missing_ratio,
        seed=args.seed,
    )

    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Train windows: {train_size} | Val windows: {val_size}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(
        num_joints=full_dataset.num_joints,
        dim=full_dataset.dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history = []
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, args.device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, args.device, train=False)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "args": vars(args),
            "num_joints": full_dataset.num_joints,
            "dim": full_dataset.dim,
        }
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))

        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
            print(f"  -> new best (val_loss={val_loss:.5f}), checkpoint saved.")

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print("Training complete. Best val loss:", best_val)


if __name__ == "__main__":
    main()
