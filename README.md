# SymCVM - Automated CVM Assessment with a Symbolic Engine

This repository contains the official implementation of our two-stage deep learning pipeline for automated Cervical Vertebral Maturation (CVM) landmark localization and skeletal staging (CS1–CS6) on lateral cephalometric radiographs.

## Overview

Accurate CVM assessment relies on subtle morphological changes along the inferior borders and vertebral bodies of C2, C3, and C4. To preserve fine anatomical detail without losing global context, the pipeline splits localization into two stages followed by rule-based geometric staging:

1. **Stage 1 — Cervical Spine ROI Detection (`src/models/yolo_stage1.py`)**: A YOLO object detector localizes the C2–C4 region on the full lateral cephalogram (`640 x 640`) and extracts an isotropic, padded square region of interest (ROI).
2. **Stage 2 — Fine Landmark Refinement (`src/models/model.py`, `CephalometricSwinUNet`)**: A Swin-UNet heatmap regression network (`448 x 448` ROI resolution) predicts 13 anatomical landmarks across C2, C3, and C4 using Adaptive Wing Loss, Wing Loss, and anatomical graph constraints.
3. **Geometric CVM Staging (`src/utils/cvm_calculator.py`)**: Scale-invariant inferior border concavities and vertebral body height-to-width ratios are computed directly from the predicted landmarks to classify maturation stages CS1 through CS6.

### Anatomical Landmarks (13 Points)

- **C2:** `C2_PI` (posterior-inferior), `C2_IC` (inferior concavity), `C2_AI` (anterior-inferior)
- **C3:** `C3_PS`, `C3_AS`, `C3_PI`, `C3_IC`, `C3_AI`
- **C4:** `C4_PS`, `C4_AS`, `C4_PI`, `C4_IC`, `C4_AI`

## Repository Structure

```text
.
├── src/
│   ├── data/          # Dataset loaders, ROI cropping/jitter, preprocessing, and constants
│   ├── models/        # YOLO Stage 1 wrapper, CephalometricSwinUNet, two-stage cascade, and losses
│   ├── utils/         # Geometric CVM staging engine, ROI transforms, and clinical evaluation metrics
│   ├── train_yolo.py  # Stage 1 ROI detector training
│   ├── train_stage2.py# Stage 2 fine landmark refiner training
│   ├── eval_two_stage.py # Cascaded two-stage evaluation and statistical reporting
│   └── inference.py   # Single-image and folder inference CLI
├── scripts/           # End-to-end pipeline, batch inference, and checkpoint utilities
├── tests/             # Unit and integration tests
├── pyproject.toml     # Project metadata and dependencies
└── requirements.txt   # Pinned Python dependencies
```

## Installation

Python 3.10 or higher is required.

```bash
# Using uv (recommended)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Alternatively, with standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Inference on Cephalometric Radiographs

Run landmark prediction and CVM staging on a single image or a directory of radiographs:

```bash
python src/inference.py \
  --image path/to/cephalogram.png \
  --weights artifacts/best.pth \
  --output-dir inference_results
```

For directory-level batch inference, pass `--images-dir path/to/images/`.

### Two-Stage Evaluation

Evaluate the cascaded Stage 1 and Stage 2 models on a prepared test split (computing normalized landmark errors relative to the C3 inferior endplate length, SDR thresholds, Bland-Altman agreement, ICC(2,1), and quadratic weighted kappa):

```bash
python src/eval_two_stage.py \
  --stage1-weights artifacts/yolo_stage1.pt \
  --stage2-weights artifacts/stage2_best.pth \
  --img-dir dataset/test/images \
  --npz-dir dataset/test/labels \
  --output-dir evaluation/two_stage \
  --skip-mlflow
```

### Training

1. **Train Stage 1 (YOLO ROI Detector):**
   ```bash
   python src/train_yolo.py \
     --data-yaml dataset/yolo/cvm_roi.yaml \
     --epochs 100 \
     --batch-size 16 \
     --output-weights artifacts/yolo_stage1.pt
   ```

2. **Train Stage 2 (Swin-UNet Landmark Refiner):**
   ```bash
   python src/train_stage2.py \
     --epochs 100 \
     --batch-size 8 \
     --target-size 448 \
     --no-warmstart \
     --save-path artifacts/stage2_best.pth
   ```

### Verification

Run the test suite to verify dataset transforms, coordinate re-projection, loss functions, and metric calculations:

```bash
python -m unittest discover tests
```

## Data and Weights Availability

Patient lateral cephalometric radiographs are not included in this repository due to institutional privacy and ethical guidelines. Trained model weights and anonymized evaluation protocols are available from the corresponding author upon reasonable request, as described in the manuscript.

## Citation

<!-- If you find this work helpful in your research, please cite our manuscript:

```bibtex
@article{cvm_two_stage_swinunet,
  title   = {Automated Cervical Vertebral Maturation Assessment on Lateral Cephalograms},
  author  = {Authors},
  journal = {Journal Name},
  year    = {2026}
}
``` -->
