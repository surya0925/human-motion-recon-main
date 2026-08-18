# Human Motion Reconstruction — Report

This repository collects Jupyter notebooks and supporting code used in the Seasons of Code — AnimAI project to study reconstruction and denoising of human motion (Human3.6M) and pipelines for generating pseudo-MoCap from video.

## Abstract
We reconstruct and denoise human pose sequences from the Human3.6M dataset and from video by combining classical signal-processing (spline interpolation + Gaussian smoothing) with machine learning (Bidirectional LSTM with masking and attention) and a hybrid computer-vision pipeline (MediaPipe 2D keypoint extraction followed by model refinement). The notebooks provided implement the data-preparation and signal-processing components; the ML training scaffold is described and ready to be completed.

## Core contributions (report-style summary)

- Reconstructed 3D/2D human pose sequences from Human3.6M using spline interpolation, Gaussian smoothing, and denoising techniques
  - Where: `Assignment Week 4.ipynb` (Week 4 notebook) contains the data-loading, mask simulation, spline interpolation guidance, and the Gaussian temporal smoothing implementation.
  - What it does: downloads VideoPose3D 2D keypoints, visualizes skeletons, simulates missing frames (binary masks), demonstrates cubic/linear spline interpolation to fill missing frames, and applies temporal Gaussian filtering (scipy.ndimage.gaussian_filter1d) per-joint/per-coordinate to remove jitter.

- Trained Bidirectional LSTM models with masking pipelines for temporal inpainting, incorporating attention mechanisms to enhance frame prediction from partial pose sequences across temporal gaps
  - Where: Part 2 (ML model) is described in `Assignment Week 4.ipynb` as the machine-learning component; the notebooks generate masked training sequences and provide the data pipeline for training.
  - Design summary: prepare inputs of shape (T, J*D) with an additional mask channel or use masked tokens; feed into stacked Bidirectional LSTM layers and an attention module; use reconstruction losses (L1/L2) computed only on the missing frames to train the model to inpaint and denoise.
  - Implementation note: the repository currently includes the data-prep and masking logic; a dedicated training notebook (e.g., `models_bilstm.ipynb`) can be added to define and train the BiLSTM+attention model in TensorFlow/Keras or PyTorch.

- Built hybrid pipelines combining MediaPipe-based 2D pose extraction with deep learning refinements, generating pseudo-MoCap data from video and achieving recovery across sensor and vision modalities
  - Where: `Week3.ipynb` contains MediaPipe installation notes and example code (hand/pose landmark extraction, draw helper functions). The Week 4 notebook (Part 4) describes how to extend the pipeline to raw videos.
  - What it enables: extract 2D keypoints from raw video using MediaPipe/OpenPose, optionally apply spline interpolation + Gaussian smoothing for immediate clean-up, then refine with the trained BiLSTM model to produce pseudo-MoCap sequences suitable for lifting to 3D or downstream animation.

## Files & locations to review
- Assignment Week 4.ipynb — Human3.6M data loading, spline interpolation, Gaussian smoothing (smooth_trajectory), mask generation, skeleton rendering, and runbook for Parts 1–4 of the project.
- Week3.ipynb — Signal processing notes, MediaPipe example code, and helper functions for extracting/drawing landmarks from images and video.
- Assignment-01.ipynb, Assignment-02.ipynb — supporting coursework notebooks (EDA, CNN examples) included for reference.

## How it fits together (pipeline)
1. Extraction: (Video) → MediaPipe/OpenPose → 2D keypoints (Week3.ipynb) or use VideoPose3D-supplied 2D keypoints (Assignment Week 4.ipynb).
2. Preprocessing: simulate missing frames and/or detect actual missing frames → use cubic/linear spline interpolation to produce coarse estimates → apply per-joint temporal Gaussian smoothing to reduce jitter (smooth_trajectory in Week 4 notebook).
3. ML refinement: construct masked sequences and train a Bidirectional LSTM (with optional attention) to inpaint missing frames and refine interpolated values. Loss is applied only on masked frames during training.
4. Output: refined 2D pseudo‑MoCap sequences that can be lifted to 3D (VideoPose3D) or used for animation.

## How to run (short path)
Prerequisites (suggested):
- Python 3.8+ (the notebooks reference 3.7 / 3.12 in different environments)
- pip install numpy scipy matplotlib opencv-python mediapipe tqdm
- Optional (ML): pip install tensorflow (or torch + torchmetrics + torchvision) and scikit-learn

Quick start (minimum steps):
```bash
# clone
git clone https://github.com/surya0925/human-motion-recon-main.git
cd human-motion-recon-main
# open the primary notebook in Jupyter or Colab
jupyter lab
# or upload `Assignment Week 4.ipynb` to Colab and run cells interactively
```
In the notebook, run the setup cell that clones VideoPose3D and downloads `data_2d_h36m_cpn_ft_h36m_dbb.npz`. Then run the visualization and smoothing cells (search for `smooth_trajectory`). Use the mask generation cells to create training examples for BiLSTM.

## Results and visual checks
- The notebooks save example videos used for qualitative verification: `skeleton_video.mp4`, `smoothed_skeleton_video.mp4`, and `smooth_compare.mp4` (these are generated by the Week 4 notebook when you run the corresponding cells).
- Visual inspection is the primary quick check for temporal smoothing and interpolation quality; quantitative reconstruction metrics (MSE/L1 on held-out frames) should be added in the ML training notebook.

## Limitations & suggested next steps
- ML training (BiLSTM + attention): scaffolding is described but a full training notebook is not yet included. I can add a runnable `models_bilstm.ipynb` that implements:
  - sequence creation + masking, Keras/TensorFlow BiLSTM + attention model, training loop, checkpointing, and evaluation metrics.
- 3D lifting: integration with VideoPose3D for 2D→3D lifting and quantitative 3D pose error reporting (MPJPE) is a natural extension.
- Real-video robustness: include a domain-adaptation step or refine MediaPipe outputs with a small labeled subset of MoCap↔video pairs.

## Reproducibility notes
- The notebooks are designed to work interactively. When running locally, ensure the VideoPose3D data path is writable and that required binaries for video encoding are available. MediaPipe may require specific platform bindings; use the versions referenced in the notebooks if you encounter installation issues.

---

If you want, I can now:
1. Add `models_bilstm.ipynb` implementing a full Bidirectional LSTM + attention training pipeline and a small demo using a subset of Human3.6M, or
2. Extend `Assignment Week 4.ipynb` to include a complete Part 2 training implementation (in-notebook), or
3. Create a small inference script (`inference.py`) that applies the smoothing + an exported model to a MediaPipe-extracted keypoint sequence from an input video.

Tell me which option you prefer and I will add the files and update the README with run commands and expected outputs.
