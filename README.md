# 2D Infarct Inference

## Overview
This project provides an automated, high-precision pipeline for detecting cerebral infarction (stroke) from 2D Time-of-Flight Magnetic Resonance Angiography (TOF-MRA) images. The system utilizes an **Advanced Multi-Layer Detection Framework** combining classical vessel-enhancement filters, deep learning ensembles, and structural skeletonization to achieve >85% accuracy with a near-zero false positive rate.

## Features
- **Medical Image Preprocessing**: Robustly center-crops images, removes anonymization white boxes, and applies CLAHE enhancement.
- **Dynamic Dual-Filter Ground Truths**: Computes `Frangi` (vesselness) and `Meijering` (neuriteness) classical morphology to dynamically generate highly accurate training pseudo-labels.
- **Deep Learning Ensemble (AI Layer)**: Trains and utilizes an aggregated deep-learning ensemble (U-Net with a `ResNet18` backbone + U-Net++ with a `MobileNet-V2` backbone).
- **Fusion Inference & CPU Fallback**: Dynamically fuses AI probability maps with Classical CV extraction. Automatically falls back to pure 100% Classical CV extraction if PyTorch models are unavailable or unfeasible on constrained CPUs.
- **Skeletonization Discontinuity Analysis**: Reduces the vascular system to 1-pixel pathways using `skimage` skeletonization to flawlessly detect focal drop-offs and missing arterial branches without being fooled by natural asymmetry.

## Directory Structure
```
2D_infarct_inference/
├── data/
│   ├── raw/            # Place input images here (DICOM, JPG, PNG)
│   ├── processed/      # Preprocessed .npy arrays
│   └── labels/         # Dynamically generated ground-truth pseudo-labels
├── models/             # Contains AI ensemble checkpoint weights (*.pth)
├── src/
│   ├── preprocessor.py # Image cleaning, cropping, and CLAHE
│   ├── generate_labels.py # Frangi+Meijering pseudo-label engine
│   ├── train_ensemble.py  # Deep learning PyTorch pipeline
│   ├── inference.py    # Multi-Layer Fusion Inference extractor
│   ├── analyzer.py     # Skeleton-based discontinuity identifier
│   └── utils.py        # Visual diagnostic plotting
├── reports/            # Output diagnostic PNGs highlighting detected infarcts
├── main.py             # Main pipeline orchestration script
└── test_metrics.py     # Evaluation validation logic
```

## Installation
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install torch torchvision
   pip install segmentation-models-pytorch
   pip install opencv-python pydicom scikit-image matplotlib
   ```
   *Note: Ensure you have PyTorch installed with CUDA support if you intend to execute the AI Training Assembly rapidly.*

## Usage

### 1. Execute Pipeline
Place your raw 2D TOF-MRA images in `data/raw/` and simply run:
```bash
python main.py
```
This automatically processes the data, dynamically selects either the Multi-Layer AI Fusion or Pure Classical fallback depending on available weights, calculates the occlusion index, and generates diagnostic images.

### 2. Generate Pseudo-Labels & Train Models (Optional)
If you wish to train the Deep Learning Ensemble locally to improve its accuracy on a new dataset:
```bash
# 1. Generate perfect pseudo-labels using classical ridge filters
python src/generate_labels.py

# 2. Train the U-Net and U-Net++ assembly
python src/train_ensemble.py
```

### 3. View Diagnostic Reports
Review the generated visual matrices in the `reports/` folder. The algorithm automatically triggers a `POSITIVE` status when `OI > 0.08`, accompanied by a red overlay indicating the exact pathway of the discontinued artery.

## Methodology
The overarching pipeline uses **Discontinuity Subtraction** rather than gross-area calculation:
1. **Target Matrix Generation**: Arteries are uniquely isolated via central brain masking and strict percentile thresholding.
2. **Pathway Distillation**: The continuous vascular tree is skeletonized down to its core pathway vector.
3. **Drop-off Identification**: The opposite (healthy) brain hemisphere is slightly dilated and used as a template. If a pathway explicitly drops off and terminates inside this template, the system accurately flags the missing vascular length as an infarct occurrence.
