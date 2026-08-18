"""
video_to_pseudo_mocap.py
-------------------------
End-to-end hybrid pipeline that turns a raw RGB video into a cleaned-up
pseudo-MoCap 2D pose sequence:

    video --(MediaPipe Pose)--> raw 2D keypoints + per-frame confidence
          --(low-confidence / undetected frames -> missing mask)-->
          --(spline interpolation + Gaussian smoothing)--> coarse sequence
          --(trained BiLSTM+attention model)--> refined pseudo-MoCap

This is the "vision modality" counterpart to the Human3.6M ("sensor
modality" / MoCap-derived) pipeline in dataset.py / train.py -- both
funnel into the same (T, J, D) representation and the same trained
BiLSTM model, which is what lets a single model be evaluated across
both modalities.

Usage
-----
    python video_to_pseudo_mocap.py --video input.mp4 \
                                     --checkpoint checkpoints/best.pt \
                                     --out pseudo_mocap.npy
"""

import argparse

import cv2
import mediapipe as mp
import numpy as np
import torch

from models_bilstm import build_model
from utils import classical_reconstruct, flatten_pose, unflatten_pose

mp_pose = mp.solutions.pose

# MediaPipe Pose landmark indices we keep (subset of the 33 landmarks,
# mapped down to a Human3.6M-like 17-joint skeleton is left as a
# straightforward remapping step for downstream 3D-lifting use; here we
# keep all 33 raw landmarks for maximum information going into refinement).
NUM_MEDIAPIPE_LANDMARKS = 33
CONFIDENCE_THRESHOLD = 0.5


def extract_2d_keypoints(video_path: str, min_detection_confidence: float = 0.5):
    """
    Runs MediaPipe Pose over every frame of the video.

    Returns
    -------
    keypoints : np.ndarray, shape (T, 33, 2)   (x, y) in pixel coords
    observed_mask : np.ndarray, shape (T,) bool -- True if pose was
                    detected with acceptable confidence on that frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    frames_kpts = []
    observed = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_detection_confidence,
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if result.pose_landmarks is not None:
                lm = result.pose_landmarks.landmark
                kpts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
                visibilities = np.array([p.visibility for p in lm], dtype=np.float32)
                is_confident = visibilities.mean() >= CONFIDENCE_THRESHOLD
            else:
                kpts = np.zeros((NUM_MEDIAPIPE_LANDMARKS, 2), dtype=np.float32)
                is_confident = False

            frames_kpts.append(kpts)
            observed.append(is_confident)

    cap.release()

    keypoints = np.stack(frames_kpts, axis=0)      # (T, 33, 2)
    observed_mask = np.array(observed, dtype=bool)  # (T,)
    return keypoints, observed_mask


def refine_with_model(coarse_seq: np.ndarray, observed_mask: np.ndarray, checkpoint_path: str, device: str = "cpu"):
    """
    coarse_seq : (T, J, D) after classical spline+Gaussian cleanup
    observed_mask : (T,) bool, True = originally-observed frame
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(
        num_joints=ckpt["num_joints"],
        dim=ckpt["dim"],
        hidden_dim=ckpt["args"]["hidden_dim"],
        num_layers=ckpt["args"]["num_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if ckpt["num_joints"] != coarse_seq.shape[1]:
        raise ValueError(
            f"Checkpoint was trained with {ckpt['num_joints']} joints but "
            f"input has {coarse_seq.shape[1]}. Remap MediaPipe landmarks to "
            "match the training joint layout before calling this function."
        )

    mask_channel = observed_mask.astype(np.float32).reshape(-1, 1)
    x = np.concatenate([flatten_pose(coarse_seq), mask_channel], axis=-1)
    x_t = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_flat = model(x_t).squeeze(0).cpu().numpy()

    J, D = coarse_seq.shape[1], coarse_seq.shape[2]
    return unflatten_pose(pred_flat, J, D)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="Optional trained BiLSTM checkpoint. If omitted, "
                              "only the classical (spline+Gaussian) pseudo-MoCap is produced.")
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--out", type=str, default="pseudo_mocap.npy")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Extracting 2D keypoints from {args.video} with MediaPipe ...")
    keypoints, observed_mask = extract_2d_keypoints(args.video)
    print(f"Extracted {keypoints.shape[0]} frames | "
          f"{observed_mask.sum()} confidently observed, "
          f"{(~observed_mask).sum()} missing/low-confidence.")

    print(f"Running spline interpolation + Gaussian smoothing (sigma={args.sigma}) ...")
    coarse = classical_reconstruct(keypoints, observed_mask, sigma=args.sigma)

    if args.checkpoint:
        print(f"Refining with trained BiLSTM+attention model ({args.checkpoint}) ...")
        final = refine_with_model(coarse, observed_mask, args.checkpoint, device=args.device)
    else:
        print("No checkpoint provided; skipping BiLSTM refinement step.")
        final = coarse

    np.save(args.out, final)
    print(f"Saved pseudo-MoCap sequence of shape {final.shape} to {args.out}")


if __name__ == "__main__":
    main()
