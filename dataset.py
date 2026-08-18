"""
dataset.py
----------
Builds training examples for the BiLSTM temporal-inpainting model.

Each example is a fixed-length window of a pose sequence with a subset of
frames masked out (simulating missing observations / occlusion / sensor
dropout). The model input is:

    x = concat([classical_reconstruction(masked_seq), mask_channel], axis=-1)

i.e. we feed the network the spline+Gaussian "coarse guess" for every
frame (so it always has *something* to look at) plus an explicit binary
mask channel telling it which frames were actually observed. The
supervised target is the true (unmasked) sequence, and the loss is
computed only on originally-missing frames (see train.py).
"""

from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import (
    flatten_pose,
    simulate_missing_frames,
    classical_reconstruct,
)


class PoseInpaintingDataset(Dataset):
    """
    Parameters
    ----------
    sequences : List[np.ndarray]
        List of full (unmasked) ground-truth pose sequences, each of
        shape (T_i, J, D). T_i may vary across sequences; windows of
        fixed length `window_len` are sampled from each.
    window_len : int
        Number of frames per training example.
    stride : int
        Step size between consecutive windows when pre-computing the
        index of (sequence_id, start_frame) pairs.
    missing_ratio : float
        Fraction of frames to drop per window (passed to
        simulate_missing_frames).
    smoothing_sigma : float
        Gaussian smoothing sigma used for the coarse classical
        reconstruction that seeds the network input.
    seed : int
        RNG seed for reproducible masking.
    """

    def __init__(
        self,
        sequences: List[np.ndarray],
        window_len: int = 64,
        stride: int = 32,
        missing_ratio: float = 0.25,
        smoothing_sigma: float = 2.0,
        seed: int = 0,
    ):
        self.sequences = sequences
        self.window_len = window_len
        self.missing_ratio = missing_ratio
        self.smoothing_sigma = smoothing_sigma
        self.rng = np.random.default_rng(seed)

        assert len(sequences) > 0, "sequences list is empty"
        self.num_joints = sequences[0].shape[1]
        self.dim = sequences[0].shape[2]

        self.index = []  # (seq_idx, start_frame)
        for si, seq in enumerate(sequences):
            T = seq.shape[0]
            if T < window_len:
                continue
            for start in range(0, T - window_len + 1, stride):
                self.index.append((si, start))

        if not self.index:
            raise ValueError(
                f"No sequence is >= window_len={window_len} frames long. "
                "Reduce window_len or provide longer sequences."
            )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        seq_idx, start = self.index[idx]
        full = self.sequences[seq_idx][start : start + self.window_len]  # (T, J, D)

        mask = simulate_missing_frames(
            full, missing_ratio=self.missing_ratio, rng=self.rng
        )  # (T,) bool, True = observed

        coarse = classical_reconstruct(full, mask, sigma=self.smoothing_sigma)  # (T, J, D)

        x_flat = flatten_pose(coarse)          # (T, J*D)
        y_flat = flatten_pose(full)            # (T, J*D)
        mask_channel = mask.astype(np.float32).reshape(-1, 1)  # (T, 1)

        x = np.concatenate([x_flat, mask_channel], axis=-1)  # (T, J*D + 1)

        return {
            "x": torch.from_numpy(x.astype(np.float32)),
            "y": torch.from_numpy(y_flat.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.bool_)),
        }


def load_h36m_npz(path: str, key: Optional[str] = None) -> List[np.ndarray]:
    """
    Loads pose sequences from a Human3.6M-style .npz file (e.g. the
    VideoPose3D-format `data_2d_h36m_cpn_ft_h36m_dbb.npz` referenced in
    Assignment Week 4.ipynb) and returns a flat list of (T, J, D) arrays,
    one per subject/action clip.

    The VideoPose3D npz stores a nested dict-of-dicts
    (subject -> action -> list of camera views, each (T, J, D)).
    This loader flattens that structure. If your file has a different
    layout, pass `key` to index directly into a top-level array instead.
    """
    data = np.load(path, allow_pickle=True)

    if key is not None:
        arr = data[key]
        return [arr] if arr.ndim == 3 else list(arr)

    if "positions_2d" in data:
        positions = data["positions_2d"].item()
        sequences = []
        for subject, actions in positions.items():
            for action, cams in actions.items():
                for cam_seq in cams:
                    sequences.append(np.asarray(cam_seq, dtype=np.float32))
        return sequences

    # Fallback: assume a single top-level array of shape (T, J, D)
    # or (N, T, J, D).
    for k in data.files:
        arr = data[k]
        if arr.ndim == 3:
            return [arr]
        if arr.ndim == 4:
            return list(arr)

    raise ValueError(
        f"Could not find pose sequences in {path}. "
        "Inspect the .npz with np.load(...).files and pass `key` explicitly."
    )
