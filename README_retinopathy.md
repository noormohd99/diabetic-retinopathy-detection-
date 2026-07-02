# Diabetic Retinopathy Detection — DenseNet121

> Multi-class severity classification of diabetic retinopathy from retinal fundus images using transfer learning.  
> **Graduation thesis project · Yarmouk University · 2024–2025**

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Custom CNN (baseline) | 91.1% | 91.0% | 91.1% | 91.0% | — |
| InceptionV3 | 97.6% | 97.6% | 97.6% | 97.5% | — |
| **DenseNet121 ★** | **97.0%** | **98.2%** | **96.4%** | **97.0%** | **99.4%** |

> **Why DenseNet121 over InceptionV3?** InceptionV3 had higher raw accuracy (97.6% vs 97.0%), but DenseNet121 achieved higher **precision** (98.2%) and **ROC-AUC** (99.4%). In a clinical screening context, false positives carry real cost — unnecessary referrals, patient anxiety, wasted specialist time. Precision is therefore the more appropriate evaluation criterion.

---

## Problem

Diabetic retinopathy is the leading cause of preventable blindness worldwide. Manual diagnosis requires a specialist to review retinal fundus images and assign a severity grade from 0 (No DR) to 4 (Proliferative DR). This is time-intensive and scale-limited.

Two structural challenges make automated classification difficult:
1. **Severe class imbalance** — mild cases vastly outnumber severe cases in any realistic dataset
2. **Low-contrast early-stage features** — microaneurysms span only a few pixels and are easily destroyed by aggressive preprocessing

---

## Dataset

- **Source:** [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Kaggle)
- **Classes:** 5 DR severity levels (grades 0–4)
- **Balanced to:** 5,000 samples per class via controlled augmentation
- **Split:** 70% train / 20% validation / 10% test (stratified)

---

## Key Design Decisions

### 1. Green-channel CLAHE preprocessing
Standard full-RGB histogram equalisation amplifies noise in the oversaturated red channel and washes out the low-signal blue channel. We applied CLAHE (clip_limit=9.0, tile_grid_size=8×8) **exclusively to the green channel** — the channel with the highest vascular contrast in fundus photography — then applied Gaussian sharpening (σ=30) to recover fine detail. Images were intensity-cropped to the retinal disk (tolerance=7) and resized to 512×512 via bicubic interpolation.

### 2. Conservative augmentation strategy
Early experiments with aggressive augmentation (rotation >20°, shear) reduced validation accuracy by ~3%, likely by distorting clinically meaningful lesion geometry. The final augmentation budget was constrained to transformations a real handheld fundus camera could plausibly produce:
- Rotation: ≤ 20°
- Zoom: ≤ 10%
- Brightness: ∈ [0.7, 1.3]
- Horizontal flip only

### 3. DenseNet121 fine-tuning strategy
- Last 50 layers unfrozen; earlier layers retain ImageNet representations
- All BatchNormalization layers frozen throughout (prevents running-statistics corruption)
- L2 regularisation (λ=1e-4) on dense layers
- AdamW optimiser with weight decay (1e-5) for better generalisation than Adam

---

## Repository Structure

```
├── diabetic_retinopathy_densenet121.ipynb   # Main notebook (clean, documented)
├── README.md
```

> **Note:** Model weights and dataset files are not included due to size constraints. The dataset is available on Kaggle (link above). The notebook was developed and trained on Kaggle's GPU environment (P100).

---

## How to Run

1. Download the APTOS 2019 dataset from Kaggle
2. Apply the preprocessing pipeline described above (or use a pre-processed version)
3. Open `diabetic_retinopathy_densenet121.ipynb` on Kaggle or locally with GPU
4. Update `DATA_DIR` in the Config cell to your dataset path
5. Run all cells

**Requirements:** TensorFlow ≥ 2.10, scikit-learn, seaborn, matplotlib, numpy

---

## Author

**Noor Almousa**  
B.Sc. Data Science and Artificial Intelligence · Yarmouk University · 2025  
Research Intern (NLP) · University of Lethbridge · 2026  
[LinkedIn](https://linkedin.com/in/noor-almousa199) · [GitHub](https://github.com/noormohd99)
