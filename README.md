# DeepLense: Multi-Class Gravitational Lensing Classification

**ML4SCI GSoC 2025 — Common Test I**

## Task

Classify gravitational lensing images into three categories:
- **No substructure** (class 0)
- **Subhalo / spherical substructure** (class 1)
- **Vortex substructure** (class 2)

## Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **93.65%** |
| **Macro AUC** | **0.9872** |
| No Substructure AUC | 0.9910 |
| Subhalo AUC | 0.9809 |
| Vortex AUC | 0.9898 |

### ROC Curves
![ROC Curves](roc_curves.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### Training Curves
![Training Curves](training_curves.png)

## Approach

### Preprocessing
- **Log-transform:** `log1p(x * 1000) / 6.9078` — expands the dynamic range of extremely sparse astronomical images. This was the single most impactful improvement.
- **3-channel repeat** of single-channel input for pretrained backbone compatibility.
- **ImageNet normalization** after log-transform.

### Model
- **ResNet-18** pretrained on ImageNet with custom classification head (Dropout(0.3) + Linear(512, 3)).

### Training Strategy
- **Progressive unfreezing** in 3 phases:
  1. FC head only (5 epochs, LR=1e-3)
  2. Layer3 + Layer4 (10 epochs, LR=1e-4)
  3. Full fine-tuning (35 epochs, LR=1e-5 to 3e-5)
- **Data augmentation:** Random horizontal/vertical flips, random rotation (180°) — physically motivated since lensing images are rotation-invariant.
- **AdamW** optimizer with cosine annealing LR schedule, gradient clipping, and label smoothing.

## Files

| File | Description |
|------|-------------|
| `DeepLense_Classification.ipynb` | Complete solution notebook |
| `best_model.pth` | Trained model weights (ResNet-18) |
| `training_history.json` | Full training history (50 epochs) |
| `roc_curves.png` | ROC curves with AUC scores |
| `confusion_matrix.png` | Confusion matrix visualization |
| `training_curves.png` | Loss and accuracy curves |

## Requirements

```
torch>=2.0
torchvision>=0.15
numpy
matplotlib
seaborn
scikit-learn
```

## Usage

1. Download the dataset from the provided Google Drive link and extract to `dataset/`
2. Open `DeepLense_Classification.ipynb` and run all cells
3. The trained model weights are in `best_model.pth`

## Hardware

Trained on Apple M4 (MPS backend), ~3 hours total training time.
