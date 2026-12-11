# Assam Tea AI Project â€” Complete Documentation

**Project:** Tea Leaf Disease Detection & Hyperspectral Biochemical Analysis  
**Hardware:** ASUS ROG â€” Ryzen 7 7435HS Â· RTX 3050 Laptop 4GB Â· 16GB RAM  
**Software:** Python 3.14.0 Â· PyTorch 2.14.1+cu126 Â· CUDA 12.6  
**Total training time:** ~3.5 hours (RGB) + ~25 minutes (HSI)

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset Collection](#2-dataset-collection)
3. [Why These Datasets](#3-why-these-datasets)
4. [Model Selection & Why](#4-model-selection--why)
5. [System Architecture](#5-system-architecture)
6. [File-by-File Explanation](#6-file-by-file-explanation)
7. [Step-by-Step Pipeline](#7-step-by-step-pipeline)
8. [Training Results](#8-training-results)
9. [Bugs Fixed](#9-bugs-fixed)
10. [Final Output](#10-final-output)

---

## 1. Problem Statement

Assam produces 50%+ of India's tea. Tea diseases destroy crops and reduce quality.  
**Goal:** Build an AI system that can:
- **Look at a photo** of a tea leaf â†’ tell which disease it has (13 classes)
- **Analyse hyperspectral data** â†’ predict biochemical quality (chlorophyll, water, efficiency)
- **Explain itself** using Grad-CAM heatmaps (highlight the infected area)
- **Run as a web app** anyone can use with a simple browser

---

## 2. Dataset Collection

### 2A. RGB Tea Leaf Images (Disease Classification)

Three public datasets were merged to get enough data and class diversity:

| Dataset | Source | Images | Classes | Location |
|---------|--------|--------|---------|----------|
| **Assam CSD** | Kaggle â€” Assam tea leaf disease dataset | 80,329 images | 5 diseases + healthy | `data/raw/tea_leaf_rgb/assam_csd/` |
| **Kaggle TPDD** | Kaggle â€” Tea Plant Disease Dataset | 5,277 images | 7 classes | `data/raw/tea_leaf_rgb/kaggle_tpdd/` |
| **Kaggle TeaLeafNet** | Kaggle â€” Tea sickness dataset | 886 images | 8 classes | `data/raw/tea_leaf_rgb/kaggle_tealeafnet/` |
| **Total** | | **86,492 images** | **13 unique classes** | |

**13 Final Disease Classes (after merging & deduplicating):**
1. `healthy`
2. `blister_blight`
3. `brown_blight`
4. `leaf_red_rust`
5. `red_spider_mite`
6. `tea_mosquito_bug`
7. `gray_blight`
8. `algal_leaf_spot`
9. `anthracnose`
10. `bird_eye_spot`
11. `white_spot`
12. `green_mirid_bug`
13. `helopeltis`

After 70/15/15 train/val/test split:
- `data/annotations/rgb_train.csv` â€” **51,562 images**
- `data/annotations/rgb_val.csv` â€” **11,049 images**
- `data/annotations/rgb_test.csv` â€” **11,050 images**

### 2B. Hyperspectral Images (Biochemical Analysis)

| Dataset | Source | Images | Bands | Location |
|---------|--------|--------|-------|----------|
| **HyperLeaf2024** | Kaggle â€” Plant hyperspectral competition | 2,410 TIFFs | 204 spectral bands (500â€“900 nm) | `data/raw/hsi_plant/hyperleaf2024/` |

**Academic justification for using wheat HSI on tea:**  
HyperLeaf2024 is a wheat hyperspectral dataset. We use it for **domain adaptation** â€” the biochemical absorption patterns (chlorophyll at 680nm, water at 970nm, NIR reflectance at 800nm) are the same across all plant species. The model learns the physics of light-plant interaction, which transfers to tea.

**Biochemical targets predicted:**
- `GrainWeight` (Biomass/Dry weight, mg)
- `Gsw` (Stomatal Conductance, mol/mÂ²/s)
- `PhiPS2` (Photosystem II Efficiency, unitless)

After preprocessing:
- `data/annotations/hsi_train.csv` â€” 1,113 samples
- `data/annotations/hsi_val.csv` â€” 238 samples
- `data/annotations/hsi_test.csv` â€” 239 samples

---

## 3. Why These Datasets

| Reason | Detail |
|--------|--------|
| **Coverage** | Single-source datasets had only 5â€“8 classes; merging 3 sources gave all 13 major Assam tea diseases |
| **Volume** | 86K+ RGB images is enough for fine-tuning a pretrained ImageNet model reliably |
| **HSI availability** | No public tea hyperspectral dataset exists; HyperLeaf2024 is the closest plant HSI dataset |
| **Free & accessible** | All datasets are on Kaggle â€” reproducible by anyone |
| **Ground truth labels** | HyperLeaf2024 includes lab-measured GrainWeight, Gsw, PhiPS2 per image â€” real biochemical values |

---

## 4. Model Selection & Why

### RGB Model â€” EfficientNetV2-RW-S

**What it is:** A convolutional neural network pretrained on ImageNet (1.28M images, 1000 classes).

**Why EfficientNetV2-RW-S specifically:**
| Reason | Detail |
|--------|--------|
| **Size** | 23M parameters â€” fits in 4GB VRAM with batch size 32 |
| **Speed** | Faster than ResNet-50 at same accuracy |
| **Pretrained** | `ra2_in1k` weights â€” trained with RandAugment, strong baseline |
| **Accuracy** | State-of-the-art on image classification benchmarks |
| **EfficientNet philosophy** | Scales width, depth, resolution together â€” optimal for our GPU |

**Full timm model name:** `efficientnetv2_rw_s.ra2_in1k`  
**Head:** Backbone â†’ Global Average Pool â†’ `[feat_dim â†’ 512 â†’ 13]` with SiLU + Dropout

### HSI Model â€” 3D-CNN + Swin Transformer

**What it is:** A hybrid architecture â€” 3D-CNN processes spatial-spectral cubes, then Swin Transformer (pretrained) handles global context, combined for regression.

**Why this architecture:**
| Reason | Detail |
|--------|--------|
| **3D-CNN** | Processes (H Ã— W Ã— Bands) cubes natively; captures local spatial-spectral correlations |
| **Swin Transformer** | Long-range attention; pretrained on ImageNet for spatial features |
| **Hybrid** | 3D-CNN extracts local spectral info â†’ Swin captures global structure â†’ fusion layer for regression |
| **27.8M params** | Fits in 4GB VRAM |

**Full timm model name:** `swin_tiny_patch4_window7_224.ms_in1k`  
**HSI preprocessing:** 204 raw bands â†’ PCA â†’ 30 components â†’ 64Ã—64Ã—30 cubes

---

## 5. System Architecture

### 5A. Big Picture â€” End-to-End Flow

```
  [RGB Photos]  [HSI TIFFs]
       |               |
       v               v
  preprocess.py   preprocess.py
  (normalize,     (PCA 204->30,
   split CSVs)    .npy cubes)
       |               |
       v               v
  rgb_train.csv   hsi_train.csv
  rgb_val.csv     hsi_val.csv
       |               |
       v               v
  train.py        train.py
  --mode rgb      --mode hsi
       |               |
       v               v
  rgb_best.pth    hsi_best.pth
       |               |
       +-------+-------+
               |
               v
           app.py (Gradio UI)
           http://127.0.0.1:7860
               |
       +-------+-------+
       |               |
       v               v
  Tab 1: Disease   Tab 2: HSI
  Classifier       Biochemical
  + Grad-CAM       Analyser
                   + Spectral Plot
```

---

### 5B. RGB Model Architecture â€” EfficientNetV2-RW-S

```
Input: Tea Leaf Photo  [224 x 224 x 3]
         |
         v
  +----------------------------------+
  |   EfficientNetV2-RW-S Backbone   |
  |   (pretrained on ImageNet)        |
  |                                  |
  |  Stem Conv  (3 -> 24 ch)         |
  |      |                           |
  |  Fused-MBConv blocks             |  <- Faster than standard MBConv
  |  (depthwise separable conv)      |
  |      |                           |
  |  MBConv + SE Attention blocks    |  <- Squeeze-and-Excitation
  |      |                           |
  |  Conv Head (-> 1280 ch)          |
  |      |                           |
  |  Global Average Pool             |
  |      -> 1280-dim feature vector  |
  +----------------------------------+
         |
         v
  +----------------------------------+
  |   Custom Classification Head     |
  |                                  |
  |  Dropout(0.3)                    |
  |  Linear: 1280 -> 512             |
  |  SiLU activation                 |
  |  Dropout(0.15)                   |
  |  Linear: 512 -> 13               |
  +----------------------------------+
         |
         v
  Output: 13 disease probabilities
  + Grad-CAM heatmap (via conv_head layer)
  
  Total parameters: 23.07M
```

---

### 5C. HSI Model Architecture â€” 3D-CNN + Swin Transformer

```
Input: HSI Cube  [64 x 64 x 30]  (PCA-compressed bands)
         |
         v
  +----------------------------------+
  |   3D-CNN Spectral-Spatial        |
  |   Extractor                      |
  |                                  |
  |  Reshape -> [1 x 30 x 64 x 64]  |
  |  3D Conv: 1->16 ch, 7x3x3       |
  |  BatchNorm + GELU                |
  |  3D Conv: 16->32 ch, 5x3x3      |
  |  BatchNorm + GELU                |
  |  3D Conv: 32->64 ch, 3x3x3      |
  |  BatchNorm + GELU                |
  |  Spectral AvgPool                |
  |  -> [64 x 64 x 64] spatial map  |
  +----------------------------------+
         |
         v
  +----------------------------------+
  |   Channel Adapter                |
  |                                  |
  |  Conv2d: 64 -> 3 channels        |
  |  Upsample: 64x64 -> 224x224      |
  +----------------------------------+
         |
         v
  +----------------------------------+
  |   Swin Transformer Tiny          |
  |   (pretrained on ImageNet)        |
  |                                  |
  |  Patch Partition (4x4 patches)   |
  |  -> 56x56 tokens                 |
  |  Stage 1: Window MSA             |
  |  Stage 2: Shifted Window MSA     |
  |  Stage 3: Patch Merging          |
  |  Stage 4: Deep attention         |
  |  Global Average Pool             |
  |  -> 768-dim feature vector       |
  +----------------------------------+
         |
         v
  +----------------------------------+
  |   Regression Head                |
  |                                  |
  |  Dropout(0.3)                    |
  |  Linear: 768 -> 256              |
  |  GELU activation                 |
  |  Linear: 256 -> 3                |
  +----------------------------------+
         |
         v
  Output: [GrainWeight, Gsw, PhiPS2]
  (denormalized to original lab scale)
  
  Total parameters: 27.80M
```

---

### 5D. Training Strategy â€” Warmup + Fine-tuning

```
  PHASE 1: Warmup (Epochs 1-3)
  ==============================
  Backbone/Swin: FROZEN  (pretrained weights locked)
  Head only:     TRAINABLE
  LR: starts at 1e-5, linearly ramps up to 5e-5
  
  Purpose: Let the random head stabilize before
           disturbing the pretrained backbone weights

  PHASE 2: Fine-tuning (Epochs 4-30/50)
  ==============================
  Backbone/Swin: UNFROZEN  (all weights trainable)
  Head:          TRAINABLE
  LR: cosine decay from 5e-5 -> ~0

  Techniques used:
  - AMP (fp16 mixed precision) -> saves VRAM
  - AdamW optimizer (weight decay 0.01)
  - Gradient clipping (max norm 1.0)
  - Class weights (sqrt + 5x cap) -> handles imbalance
```

---

### 5E. Technology Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Language | Python | 3.14.0 |
| Deep Learning | PyTorch + CUDA | 2.14.1 + cu126 |
| Model Zoo | timm | 1.0.9 |
| Augmentation | albumentations | 2.0.8 |
| HSI Processing | tifffile + sklearn PCA | - |
| Explainability | pytorch-grad-cam | - |
| UI | Gradio | 6.15.1 |
| GPU | NVIDIA RTX 3050 Laptop | 4GB VRAM |
| CPU | AMD Ryzen 7 7435HS | 16GB RAM |

---

## 6. File-by-File Explanation

```
AssamProject/
â”œâ”€â”€ config.py                   <- All settings in one place
â”œâ”€â”€ app.py                      <- Gradio web UI (3 tabs)
â”œâ”€â”€ verify.py                   <- Pre-training sanity checker (34 tests)
â”œâ”€â”€ requirements.txt            <- Python dependencies
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ preprocess.py           <- Cleans & prepares datasets
â”‚   â”œâ”€â”€ dataset.py              <- PyTorch Dataset classes
â”‚   â”œâ”€â”€ model.py                <- Neural network architectures
â”‚   â”œâ”€â”€ train.py                <- Training loops
â”‚   â”œâ”€â”€ evaluate.py             <- Metrics, confusion matrix, Grad-CAM
â”‚   â””â”€â”€ infer.py                <- Single-image inference
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”‚   â”œâ”€â”€ tea_leaf_rgb/       <- 86K+ original tea leaf JPGs
â”‚   â”‚   â””â”€â”€ hsi_plant/          <- 2,410 raw TIFF hyperspectral images
â”‚   â”œâ”€â”€ annotations/            <- CSV split files + label_map.json
â”‚   â””â”€â”€ processed/hsi/          <- 1,590 preprocessed .npy cubes (64x64x30)
â”‚
â”œâ”€â”€ models/checkpoints/
â”‚   â”œâ”€â”€ rgb_best.pth            <- Best RGB model (99.43% val acc)
â”‚   â”œâ”€â”€ rgb_epoch005-030.pth    <- RGB snapshots every 5 epochs
â”‚   â”œâ”€â”€ hsi_best.pth            <- Best HSI model (R2 = 0.702)
â”‚   â””â”€â”€ hsi_epoch010-050.pth    <- HSI snapshots every 10 epochs
â”‚
â””â”€â”€ logs/
    â”œâ”€â”€ rgb_confusion_matrix.png
    â””â”€â”€ rgb_gradcam.png
```

### `config.py` â€” Central Configuration
- Defines all file paths (auto-resolves relative to project root)
- All hyperparameters: LR, batch size, epochs, workers
- Class names, HSI wavelength range, PCA components, target names
- **Why:** One file to change instead of hunting through 6 scripts

### `src/preprocess.py` â€” Data Preparation
- **RGB pipeline:** Scans all 3 dataset folders â†’ normalizes class names (e.g. `Blister_Blight` â†’ `blister_blight`) â†’ 70/15/15 stratified split â†’ writes `rgb_train.csv`, `rgb_val.csv`, `rgb_test.csv`
- **HSI pipeline:** Reads 2,410 TIFF files (204 bands) â†’ fits StandardScaler per band â†’ fits PCA (204 â†’ 30 components) â†’ saves 64Ã—64Ã—30 `.npy` cubes â†’ writes `hsi_train.csv` with biochemical target values
- Saves `band_scaler.pkl` and `pca_model.pkl` for inference-time use

### `src/dataset.py` â€” PyTorch Datasets
- `TeaRGBDataset` â€” reads CSV, loads JPG, applies albumentations augmentations (flip, rotate, color jitter, blur, cutout) â†’ returns `(image_tensor, label_id)`
- `TeaHSIDataset` â€” reads CSV, loads `.npy` cube, applies HSI augmentations (random flip + Gaussian noise) â†’ returns `(cube_tensor, targets_tensor)`
- `get_rgb_transforms()` â€” train: 10 augmentations; val/test: just resize + normalize
- `get_hsi_transforms()` â€” **callable classes** (not local functions â€” required for Python 3.14 multiprocessing spawn pickling)
- `build_rgb_loaders()` / `build_hsi_loaders()` â€” creates DataLoader with `num_workers=2`, `pin_memory=True`

### `src/model.py` â€” Neural Networks
- `TeaRGBModel` â€” wraps `efficientnetv2_rw_s.ra2_in1k` backbone + custom 2-layer classifier head; `get_cam_layer()` returns `conv_head` for Grad-CAM
- `TeaHSIModel` â€” 3D-CNN encoder (4 conv blocks with BatchNorm + ReLU) â†’ feature projection â†’ Swin Transformer backbone â†’ dual head: regression (3 outputs) + classification (optional); `freeze_swin()` / `unfreeze_swin()` for warmup
- Both models: `freeze_backbone()` / `unfreeze_backbone()` for warmup training

### `src/train.py` â€” Training Loops
- `train_rgb()` â€” 30 epochs; 3-epoch warmup (backbone frozen, only head trains); cosine LR decay; AMP mixed precision; class-weighted CrossEntropyLoss (sqrt weighting, 5x cap); saves best checkpoint + epoch snapshots; prints live table
- `train_hsi()` â€” 50 epochs; 3-epoch warmup (Swin frozen); MSE loss on normalized targets; saves best checkpoint + epoch snapshots
- Both use `torch.amp.GradScaler("cuda")` and `torch.amp.autocast("cuda")` (PyTorch 2.14 API)

### `src/evaluate.py` â€” Evaluation & Visualization
- **RGB:** Loads checkpoint â†’ runs full val set â†’ computes accuracy, macro-F1, weighted-F1, per-class F1 â†’ plots confusion matrix â†’ generates Grad-CAM heatmap grid (one per class)
- **HSI:** Loads checkpoint â†’ runs full val set â†’ computes MSE, MAE, R2 per target â†’ plots predicted vs actual scatter

### `src/infer.py` â€” Single Image Inference
- Takes a single JPG (RGB) or `.npy` (HSI) â†’ loads checkpoint â†’ runs forward pass â†’ prints prediction + confidence
- Optionally generates Grad-CAM or spectral signature plot
- Used internally by `app.py`

### `app.py` â€” Gradio Web UI
- **Tab 1 â€” Disease Classifier:** Upload JPG â†’ runs `TeaRGBModel` â†’ shows predicted class, confidence, severity badge, Top-3, Grad-CAM heatmap side-by-side with input, probability bar chart
- **Tab 2 â€” HSI Biochemical Analyser:** Upload `.npy` cube â†’ runs `TeaHSIModel` â†’ shows GrainWeight, Stomatal Conductance, PhiPS2 â†’ plots PCA spectral signature (or raw TIFF spectrum if TIFF also uploaded)
- **Tab 3 â€” About:** Project description, model architecture info, class list, usage instructions
- Models loaded once and cached (`_rgb_model`, `_hsi_model` globals)

### `verify.py` â€” Pre-training Checker
- 34 automated tests: checks all file paths exist, CSVs have correct columns, label map is valid, models instantiate, forward pass runs, transforms work, DataLoaders iterate
- Run before training to catch config errors early

---

## 6. Step-by-Step Pipeline

```
Step 1 â€” COLLECT DATA
  |
  Download 3 RGB tea datasets from Kaggle -> data/raw/tea_leaf_rgb/
  Download HyperLeaf2024 HSI dataset from Kaggle -> data/raw/hsi_plant/

Step 2 â€” PREPROCESS
  |
  python src/preprocess.py
  |
  RGB: Scan folders -> normalize labels -> stratified split
       -> rgb_train.csv (51,562) + rgb_val.csv + rgb_test.csv
  HSI: Read TIFFs -> StandardScaler -> PCA(204->30 bands)
       -> 1,590 .npy cubes in data/processed/hsi/
       -> hsi_train.csv (1,113) + hsi_val.csv + hsi_test.csv
       -> band_scaler.pkl + pca_model.pkl saved

Step 3 â€” VERIFY
  |
  python verify.py      (34/34 tests pass)

Step 4 â€” TRAIN RGB MODEL
  |
  python src/train.py --mode rgb
  |
  EfficientNetV2-RW-S loaded with ImageNet pretrained weights
  Epochs 1-3:  backbone frozen, only head trained (warmup)
  Epoch 3:     backbone unfrozen, full model fine-tuned
  Epochs 4-30: cosine LR decay, AMP, class-weighted loss
  Best checkpoint: models/checkpoints/rgb_best.pth  (epoch 24, val_acc=99.43%)

Step 5 â€” EVALUATE RGB
  |
  python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth --gradcam
  |
  Overall Accuracy: 99.39%
  Macro F1: 94.63%  |  Weighted F1: 99.40%
  Confusion matrix: logs/rgb_confusion_matrix.png
  Grad-CAM heatmaps: logs/rgb_gradcam.png

Step 6 â€” TRAIN HSI MODEL
  |
  python src/train.py --mode hsi
  |
  3D-CNN + Swin Transformer loaded
  Epochs 1-3:  Swin frozen, only 3D-CNN + head trained (warmup)
  Epoch 3:     Swin unfrozen, full model fine-tuned
  Epochs 4-50: cosine LR decay, AMP, MSE loss on normalized targets
  Best checkpoint: models/checkpoints/hsi_best.pth  (epoch 47, R2=0.702)

Step 7 â€” LAUNCH WEB APP
  |
  python app.py
  |
  Open http://127.0.0.1:7860
  Tab 1: Upload tea leaf JPG -> disease + Grad-CAM
  Tab 2: Upload .npy cube   -> biochemical values + spectral plot
```

---

## 7. Training Results

### RGB Disease Classifier

| Metric | Value |
|--------|-------|
| Best Val Accuracy | **99.43%** (epoch 24) |
| Final Val Accuracy | 99.41% (epoch 30) |
| Overall Test Accuracy | 99.39% |
| Macro F1 | 94.63% |
| Weighted F1 | 99.40% |
| Training time | ~3.5 hours |
| Checkpoint size | 278 MB |

**Per-class F1 highlights:**
- `blister_blight` â€” 1.000 (perfect)
- `leaf_red_rust` â€” 1.000 (perfect)
- `tea_mosquito_bug` â€” 1.000 (perfect)
- Hardest: `helopeltis` / `green_mirid_bug` (similar visual appearance)

### HSI Biochemical Regressor

| Metric | Value |
|--------|-------|
| Best Val R2 | **0.702** (epoch 47) |
| Best Val Loss (MSE) | 0.1393 |
| Training time | ~25 minutes |
| Checkpoint size | 334 MB |

**What R2 = 0.702 means:** The model explains 70.2% of the variance in biochemical values purely from spectral imaging â€” without any lab tests.

---

## 8. Bugs Fixed During Development

| Bug | Cause | Fix |
|-----|-------|-----|
| `No pretrained weights for efficientnetv2_s` | Wrong model name format in timm 1.0.9 | Changed to `efficientnetv2_rw_s.ra2_in1k` in config.py |
| `repo_type_and_id_from_hf_id not found` | huggingface_hub 2.x removed old API | Patched timm's `_hub.py` with compatibility shim |
| `ValueError: size Field required` (albumentations) | albumentations 2.0 changed `RandomResizedCrop` API | `height=,width=` -> `size=(h,w)` in dataset.py |
| `torch.cuda.amp.GradScaler deprecated` | PyTorch 2.14 changed AMP API location | `torch.cuda.amp.*` -> `torch.amp.*("cuda")` in train.py |
| Accuracy collapsed to 6% at epoch 4 | Class weight ratio was 140x â€” too extreme | sqrt weighting + 5x cap -> max ratio 5.0x |
| RAM hitting 15.3/15.8 GB (near crash) | 4 DataLoader workers loading 86K images | Reduced `NUM_WORKERS = 4` -> `2` in config.py |
| `PicklingError: Can't pickle local function` | Python 3.14 uses spawn (not fork) on Windows | Converted local HSI transform functions -> picklable callable classes |
| `BaseCAM missing argument 'targets'` | pytorch-grad-cam API update | Added `targets=None` to all `cam()` calls |
| `OSError: [WinError 6714]` on Gradio launch | pyarrow + OneDrive path in `sys.path` conflicts | Moved `import gradio` before `sys.path.insert()` in app.py |
| Grad-CAM blank in UI | Silent exception swallowed by bare `except` | Added `targets=None` + visible error display in app.py |
| Spectral signature blank in HSI tab | Only plotted if TIFF uploaded (optional) | Added fallback: plots PCA component profile from .npy directly |

---

## 9. Final Output

### Web Application
- **URL:** http://127.0.0.1:7860
- **Launch:** `python app.py` from project root

### Models Saved
| File | Size | Purpose |
|------|------|---------|
| `models/checkpoints/rgb_best.pth` | 278 MB | RGB disease classifier (use for inference) |
| `models/checkpoints/hsi_best.pth` | 334 MB | HSI biochemical regressor (use for inference) |

### Key Output Files
| File | Description |
|------|-------------|
| `data/annotations/label_map.json` | Maps class name <-> integer ID |
| `data/processed/hsi/pca_model.pkl` | PCA transform for new HSI images |
| `data/processed/hsi/band_scaler.pkl` | StandardScaler for new HSI images |
| `logs/rgb_confusion_matrix.png` | Per-class confusion matrix |
| `logs/rgb_gradcam.png` | Grad-CAM heatmap grid (one per class) |

### How to Reproduce From Scratch
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess data (after downloading datasets to data/raw/)
python src/preprocess.py

# 3. Verify setup
python verify.py

# 4. Train RGB model (~3.5 hours on RTX 3050)
python src/train.py --mode rgb

# 5. Train HSI model (~25 minutes on RTX 3050)
python src/train.py --mode hsi

# 6. Evaluate
python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth --gradcam
python src/evaluate.py --mode hsi --ckpt models/checkpoints/hsi_best.pth

# 7. Launch UI
python app.py
```

---

*Generated: November 2026 | Assam Tea AI Project | EfficientNetV2-S + 3D-CNN Swin Transformer*

