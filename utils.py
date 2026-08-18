"""
utils.py
--------
Shared signal-processing utilities used by both the classical
(interpolation + smoothing) pipeline and the BiLSTM training/inference
pipeline.

Pose sequence convention used everywhere in this repo:
    pose sequence array shape = (T, J, D)
        T = number of frames (time)
        J = number of joints
        D = coordinate dimension (2 for 2D keypoints, 3 for 3D)

A "flat" sequence of shape (T, J*D) is used as the direct input/output
of the BiLSTM model; conversion helpers are provided below.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


# --------------------------------------------------------------------------- #
# Shape helpers
# --------------------------------------------------------------------------- #
def flatten_pose(seq: np.ndarray) -> np.ndarray:
    """(T, J, D) -> (T, J*D)"""
    T = seq.shape[0]
    return seq.reshape(T, -1)


def unflatten_pose(seq: np.ndarray, num_joints: int, dim: int) -> np.ndarray:
    """(T, J*D) -> (T, J, D)"""
    T = seq.shape[0]
    return seq.reshape(T, num_joints, dim)


# --------------------------------------------------------------------------- #
# Missing-frame simulation
# --------------------------------------------------------------------------- #
def simulate_missing_frames(
    seq: np.ndarray,
    missing_ratio: float = 0.2,
    min_gap: int = 1,
    max_gap: int = 8,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Build a binary observation mask for a (T, J, D) sequence by carving out
    contiguous gaps of missing frames (temporal gaps, not iid dropout --
    mirrors sensor dropout / occlusion behaviour seen in real MoCap/video).

    Returns
    -------
    mask : np.ndarray of shape (T,), dtype=bool
        True  = observed frame
        False = missing frame (needs to be inpainted)
    """
    rng = rng or np.random.default_rng()
    T = seq.shape[0]
    mask = np.ones(T, dtype=bool)

    target_missing = int(T * missing_ratio)
    missing_so_far = 0
    guard = 0
    while missing_so_far < target_missing and guard < 10_000:
        guard += 1
        gap_len = int(rng.integers(min_gap, max_gap + 1))
        start = int(rng.integers(0, max(1, T - gap_len)))
        end = min(T, start + gap_len)
        newly_missing = mask[start:end].sum()
        mask[start:end] = False
        missing_so_far += newly_missing

    return mask


# --------------------------------------------------------------------------- #
# Classical reconstruction: spline interpolation + Gaussian smoothing
# --------------------------------------------------------------------------- #
def spline_interpolate(seq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Fill missing frames in a (T, J, D) sequence using per-joint,
    per-coordinate cubic spline interpolation over the observed frames.
    Falls back to linear interpolation if there are too few observed
    points for a cubic spline.
    """
    T, J, D = seq.shape
    t_full = np.arange(T)
    t_obs = t_full[mask]
    out = seq.copy()

    if len(t_obs) < 2:
        # Nothing usable to interpolate from; return as-is.
        return out

    for j in range(J):
        for d in range(D):
            values_obs = seq[mask, j, d]
            if len(t_obs) >= 4:
                cs = CubicSpline(t_obs, values_obs, extrapolate=True)
                out[:, j, d] = cs(t_full)
            else:
                out[:, j, d] = np.interp(t_full, t_obs, values_obs)

    return out


def smooth_trajectory(seq: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Apply a 1D Gaussian filter along the time axis, independently per
    joint/coordinate, to remove high-frequency jitter after interpolation.
    """
    T, J, D = seq.shape
    out = np.empty_like(seq)
    for j in range(J):
        for d in range(D):
            out[:, j, d] = gaussian_filter1d(seq[:, j, d], sigma=sigma, mode="nearest")
    return out


def classical_reconstruct(seq: np.ndarray, mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Convenience wrapper: spline fill -> Gaussian smooth."""
    filled = spline_interpolate(seq, mask)
    return smooth_trajectory(filled, sigma=sigma)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def mpjpe(pred: np.ndarray, target: np.ndarray, mask: np.ndarray = None) -> float:
    """
    Mean Per-Joint Position Error.
    pred, target : (T, J, D)
    mask (optional) : (T,) bool -- if provided, only frames where mask
                       is False (i.e. the frames that were missing/inpainted)
                       are scored. This matches the training convention of
                       only supervising loss on masked-out frames.
    """
    if mask is not None:
        pred = pred[~mask]
        target = target[~mask]
    if len(pred) == 0:
        return float("nan")
    per_joint_err = np.linalg.norm(pred - target, axis=-1)  # (T, J)
    return float(per_joint_err.mean())
