# DeepLense — Multi-Class Classification
**ML4SCI GSoC 2025 Common Test I**

Classifying strong gravitational lensing images into 3 classes: no substructure, subhalo substructure, and vortex substructure.

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 93.65% |
| Macro AUC | 0.9872 |
| No-sub AUC | 0.9910 |
| Subhalo AUC | 0.9809 |
| Vortex AUC | 0.9898 |

<p align="center">
  <img src="roc_curves.png" width="45%">
  <img src="confusion_matrix.png" width="45%">
</p>

<p align="center">
  <img src="training_curves.png" width="80%">
</p>

## Approach

**Preprocessing:** The images are very sparse (most pixels near zero), so standard normalization doesn't work. I apply a log transform (`log1p(x * 1000) / 6.9078`) to expand the dynamic range — this was the key to getting the model to learn.

**Model:** ResNet-18 pretrained on ImageNet, with a custom classification head (Dropout + Linear).

**Training:** Progressive unfreezing in 3 phases over 50 epochs:
1. FC head only (5 ep, lr=1e-3)
2. + layer3 & layer4 (10 ep, lr=1e-4)
3. All layers (35 ep, lr ~1e-5)

Uses AdamW, cosine annealing LR, label smoothing, gradient clipping, and 180° rotation augmentation.

## Files

- `DeepLense_Classification.ipynb` — full solution notebook
- `best_model.pth` — trained weights
- `training_history.json` — training logs (50 epochs)

## How to run

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn
```

Download the dataset from the provided Google Drive link, extract to `dataset/`, then open the notebook.

Trained on Apple M4 (MPS).
