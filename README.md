# 🌿 PlantZoo Image Classification — Efficient Feature Selection via PSO / GWO

> A progressive deep learning pipeline achieving **98%+ accuracy** with **half the parameters** and faster inference, using metaheuristic optimization (PSO & GWO) for feature dimension selection.

---

## 📌 Overview

This project explores efficient plant disease classification on the **PlantVillage dataset**. The pipeline progressively reduces model complexity and feature dimensionality without sacrificing accuracy.

| Stage | Model | Params | Accuracy | Inference (GPU) |
|-------|-------|--------|----------|-----------------|
| 1 — Baseline | ResNet18 | ~11.2M | 92.67% | 3.0 ms |
| 2 — Lightweight CNN | TinyCNN | ~6.4M | 88.51% | 0.77 ms |
| 3 — PSO/GWO + MLP | Frozen backbone + 31-dim head | Minimal | **98.93%** | 0.38 ms |

---

## 🗂️ Dataset

**PlantVillage Dataset** (via Kaggle)
- 38 plant disease / healthy classes
- ~87,000 segmented leaf images
- Auto-downloaded via `kagglehub`

---

## 📁 Project Structure

```
plantzoo/
│
├── data/
│   ├── loader.py              # Dataset download, transforms, train/val splits
│   └── feature_dataset.py     # FeatureDataset for PSO/GWO stage
│
├── models/
│   ├── tiny_cnn.py            # TinyCNN, TinyCNNWithMask, TinyCNNFeatureExtractor
│   ├── resnet.py              # ResNet18 factory
│   └── mlp.py                 # MLP head used in feature selection stage
│
├── pso/
│   └── optimizer.py           # Particle Swarm Optimization feature selection
│
├── gwo/
│   └── optimizer.py           # Grey Wolf Optimizer feature selection
│
├── utils/
│   ├── train.py               # Generic training loop
│   ├── evaluate.py            # Evaluation with metrics, classification report, confusion matrix
│   └── metrics.py             # count_parameters, measure_runtime
│
├── train_resnet.py            # Stage 1: fine-tune ResNet18
├── train_cnn.py               # Stage 2: train TinyCNN from scratch
├── extract_features.py        # Stage 3a: extract 64-dim features from trained TinyCNN
├── run_pso.py                 # Stage 3b: PSO feature selection + final MLP training
└── run_gwo.py                 # Stage 3b (alt): GWO feature selection + final MLP training
```

---

## 🚀 Usage

### 1. Install dependencies

```bash
pip install torch torchvision kagglehub scikit-learn matplotlib tqdm
```

### 2. Stage 1 — ResNet18 baseline

```bash
python train_resnet.py
# Output: resnet18.pt
```

### 3. Stage 2 — Lightweight TinyCNN

```bash
python train_cnn.py
# Output: tinycnn.pt
```

### 4. Stage 3a — Extract features

```bash
python extract_features.py
# Output: tinycnn_features.pt
```

### 5. Stage 3b — Feature selection

Run PSO:
```bash
python run_pso.py
# Output: pso_selected_model.pt, pso_results.png
```

Or run GWO:
```bash
python run_gwo.py
# Output: gwo_selected_model.pt, gwo_results.png
```

---

## 🔬 Pipeline Details

### Stage 1 — ResNet18 Fine-Tuning

Pretrained ResNet18 with the final FC layer replaced to match 38 classes. Trained end-to-end for 5 epochs.

### Stage 2 — TinyCNN

Custom lightweight CNN with 2 conv blocks followed by a 64-dim FC embedding and a classification head. Trained from scratch in 5 epochs — roughly half the parameters of ResNet18.

### Stage 3 — Feature Extraction + Metaheuristic Selection

The TinyCNN backbone is frozen and used as a feature extractor (64-dim embeddings per image). Either PSO or GWO is then applied to select the most discriminative subset of dimensions.

**PSO setup:**
- Each particle = velocity vector → sigmoid → binary mask over 64 dims
- Fitness = val_loss + λ × (n_selected / 64)
- Hyperparams: 20 particles, 30 iterations, W=0.7, C1=C2=1.5

**GWO setup:**
- Each wolf = continuous position vector → sigmoid → binary mask
- Fitness = same as PSO
- Hierarchy: Alpha (best), Beta, Delta guide Omega wolves
- Hyperparams: 20 wolves, 30 iterations, a decreases 2→0

A final MLP is trained on the selected dimensions using the full train+val set with cosine LR annealing.

---

## 📊 Results

```
Stage 1 (ResNet18)          →  92.67% | ~11.2M params | 3.004 ms GPU inference
Stage 2 (TinyCNN)           →  88.51% | ~6.4M params  | 0.769 ms GPU inference
Stage 3 (GWO/PSO + 31-dim)  →  98.93% | minimal params | 0.380 ms GPU inference
```

**Key takeaways:**
- ✅ 6%+ accuracy gain over the ResNet18 baseline
- ✅ ~8× faster GPU inference vs ResNet18
- ✅ Only 31 of 64 feature dimensions needed
- ✅ Final head trained in minutes, not hours

---

## 🧠 Why metaheuristic feature selection works here

Standard dimensionality reduction (PCA, t-SNE) is unsupervised and ignores class boundaries. PSO and GWO directly optimize for classification accuracy, efficiently searching the 2⁶⁴ possible feature subsets without brute force, and finding a task-aware compact representation from the learned CNN embeddings.

---

Made with ❤️ by NiceGuy
