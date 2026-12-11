# Tea Leaf Diagnostics & Hyperspectral Workbench

Deep learning system and interactive web workbench for **tea leaf disease classification (13 classes)** with **Grad-CAM explainability**, paired with **hyperspectral biochemical regression** (**GrainWeight / Biomass**, **Stomatal Conductance `Gsw`**, and **Photosystem II Efficiency `PhiPS2`**).

---

## Highlights & Results

| Component | Architecture | Dataset | Key Result |
|---|---|---|---|
| **RGB Disease Classifier** | `EfficientNetV2-RW-S` (`efficientnetv2_rw_s.ra2_in1k`) | Assam CS-D + Kaggle TPDD + TeaLeafNet (73,661 RGB images across 13 classes) | **99.43% Val Acc** · **99.39% Test Acc** · **94.63% Macro F1** |
| **HSI Biochemical Regressor** | `3D-CNN` Spectral-Spatial Extractor + `Swin Transformer Tiny` | HyperLeaf2024 (2,410 TIFFs, 204 bands -> 30 PCA components) | **Val Loss (MSE) 0.1393** · **R² = 0.7024** |
| **Workbench Web UI** | **FastAPI** + Vanilla JS/CSS (`web/`) | Built-in Quick Test Samples (RGB + 5 HSI `.npy` cubes) | Interactive Grad-CAM comparison slider, opacity control, probability chart, interactive SVG spectral curve |

---

## What Is Included in This Repository

Everything needed to **run the Web Workbench UI, run CLI inference, and extend the codebase** is included right after cloning:

- **Source code:** `app.py`, `config.py`, `verify.py`, `launch.bat`, `src/*`, `web/*`
- **Trained inference weights (via Git LFS):**
  - `models/checkpoints/rgb_best_infer.pth` (~89 MB)
  - `models/checkpoints/hsi_best_infer.pth` (~106 MB)
- **Ready-to-test samples & calibration metadata:**
  - `data/test_images/` (`Diseased1.jpeg`, `Diseased2.jpeg`, `Healthy.jpeg`) for Tab 1
  - `data/processed/hsi/` (5 sample `64x64x30` `.npy` cubes + `band_scaler.pkl` + `pca_model.pkl`) for Tab 2
  - `data/annotations/` (`label_map.json`, `hsi_train.csv`, `hsi_val.csv`, `hsi_test.csv`)
- **Evaluation plots & documentation:** `logs/rgb_confusion_matrix.png`, `logs/rgb_gradcam.png`, `logs/hsi_scatter.png`, `PROJECT_DOCUMENTATION.md`, `PROJECT_DOCUMENTATION.docx`

> **Not included in Git** (ignored via `.gitignore` due to size): the ~86K raw Kaggle/Mendeley images (`data/raw/`), the remaining 1,585 `.npy` HSI cubes, intermediate epoch checkpoints (`*_epoch*.pth`), and path-specific `rgb_*.csv` split files. You do **not** need them unless you want to re-train models from scratch.

---

## Teammate Setup Guide (Step-by-Step)

Follow these steps to get the exact workbench running on another computer.

### 1. Prerequisites

Make sure these are installed on your system:

1. **Python 3.11 – 3.14** (check **"Add Python to PATH"** during Windows installation)
2. **Git** ([git-scm.com](https://git-scm.com/))
3. **Git LFS** ([git-lfs.com](https://git-lfs.com/)) — **required** to download the `.pth` model weights (`rgb_best_infer.pth` and `hsi_best_infer.pth`). On Windows, Git for Windows usually bundles Git LFS; verify with:
   ```powershell
   git lfs version
   ```
4. *(Optional)* **NVIDIA GPU + Drivers** for fast CUDA inference/training. CPU-only systems also work out of the box for running the Workbench UI.

> **Windows Tip:** Avoid cloning into a **OneDrive-synced folder** if possible (e.g., clone to `C:\Projects\` instead of `OneDrive\Desktop\`). OneDrive sync locks can interfere with Python file imports and dataset reads.

---

### 2. Clone the Repository (with Model Weights)

Initialize Git LFS once, then clone:

```powershell
git lfs install
git clone https://github.com/PratikDas-VTU/Tea-Leaf-Diagnostics-Hyperspectral-Workbench.git
cd Tea-Leaf-Diagnostics-Hyperspectral-Workbench
```

Verify that the model checkpoints were downloaded properly (not tiny 130-byte LFS pointer files):

```powershell
# PowerShell
Get-Item models\checkpoints\*_infer.pth | Select-Object Name, Length
```
Expected sizes:
- `rgb_best_infer.pth` ≈ **93 MB** (~93,234,000 bytes)
- `hsi_best_infer.pth` ≈ **111 MB** (~111,285,000 bytes)

If they are ~130 bytes, run:
```powershell
git lfs pull
```

---

### 3. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry, or use `venv\Scripts\activate.bat` in Command Prompt.)*

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 4. Install Dependencies

#### Step 4A — Install PyTorch first

Choose **one** based on your hardware:

- **NVIDIA GPU (CUDA 12.6):**
  ```powershell
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
  ```
- **CPU-only (no NVIDIA GPU / laptop without CUDA):**
  ```powershell
  pip install torch torchvision torchaudio
  ```

#### Step 4B — Install project packages

```powershell
pip install -r requirements.txt
```

> **Note:** `requirements.txt` pins `timm==1.0.9`, `huggingface-hub>=0.24.0,<1.0.0`, and `albumentations>=2.0.0` so all imports and augmentations match the codebase with zero manual patches.

---

### 5. Verify Your Environment

Run the automated check script from the repository root:

```powershell
python verify.py
```

On a teammate's machine (without the 86K raw training dataset), `verify.py` will still check PyTorch, GPU/CPU, all packages, sample `.jpeg`/`.npy` files, forward passes, and FastAPI syntax — and cleanly skip raw-dataset-only checks.

---

### 6. Launch the Web Workbench UI

**Option A — Double-click (Windows):**
Double-click `launch.bat` in the project folder.

**Option B — Terminal (Windows / macOS / Linux):**
```powershell
python app.py --browser
```

This starts the FastAPI server and automatically opens:
- **URL:** `http://127.0.0.1:7860`

Optional flags:
```powershell
python app.py --port 8080 --server 0.0.0.0 --browser
```

#### Testing the UI Immediately (No Extra Downloads Needed)

1. **Tab 1 — Disease Classifier:**
   - Click one of the **Quick Test Samples** (`Diseased1.jpeg`, `Diseased2.jpeg`, `Healthy.jpeg`), or drag-and-drop / paste (`Ctrl+V`) any tea leaf photo.
   - Click **Classify Leaf** to view predicted disease, confidence, severity & management guidance, interactive Grad-CAM comparison slider / side-by-side / overlay, and 13-class probability distribution.
2. **Tab 2 — HSI Biochemical Analyser:**
   - Select one of the 5 preloaded cubes (`00626`, `01471`, `02252`, `01038`, `00723`) from the **Quick Test Sample** dropdown, or upload a `.npy` cube (`64x64x30`) / raw 204-band `.tiff`.
   - Click **Analyse Cube** to view predicted **GrainWeight**, **Gsw**, and **PhiPS2** alongside ground-truth values and the interactive SVG spectral profile.
3. **Tab 3 — System Diagnostics:**
   - Check loaded model checkpoints, GPU/CUDA availability, PyTorch/FastAPI versions.

---

## Command-Line Inference & Evaluation

### Single-Image Inference (`src/infer.py`)

```powershell
# RGB disease prediction + save Grad-CAM & probability bar chart to logs/infer/
python src/infer.py --mode rgb --image data/test_images/Diseased1.jpeg --gradcam

# HSI biochemical prediction from a preprocessed .npy cube
python src/infer.py --mode hsi --image data/processed/hsi/00626.npy
```

---

## (Optional) Full Dataset Setup & Retraining from Scratch

Only follow this section if you want to **re-run preprocessing (`src/preprocess.py`) or retrain the models (`src/train.py`)**.

### 1. Download Datasets

Place extracted folders under `data/raw/` (see the `README.txt` inside each folder):

1. **Assam CS-D Tea Leaf Dataset** (Mendeley Data — search `CS-D Tea Leaf Assam` on `https://data.mendeley.com`)  
   -> `data/raw/tea_leaf_rgb/assam_csd/Tea Leaf Dataset/`
2. **TPDD Tea Plant Disease Dataset** (`https://www.kaggle.com/datasets/shashwatwork/tpdd-tea-plant-disease-dataset`)  
   -> `data/raw/tea_leaf_rgb/kaggle_tpdd/teaLeafBD/teaLeafBD/`
3. **TeaLeafNet Dataset** (`https://www.kaggle.com/datasets/gyancee/tea-leaves-dataset`)  
   -> `data/raw/tea_leaf_rgb/kaggle_tealeafnet/tea sickness dataset/`
4. **HyperLeaf2024 Hyperspectral Dataset** (`https://www.kaggle.com/competitions/hyperleaf2024/data`)  
   -> `data/raw/hsi_plant/hyperleaf2024/` (`images/` + `train.csv`)

### 2. Preprocess, Train & Evaluate

```powershell
# 1. Build CSV splits and PCA-compressed HSI .npy cubes
python src/preprocess.py

# 2. Verify full training setup
python verify.py

# 3. Train RGB classifier (30 epochs; ~3.5 hrs on RTX 3050 4GB)
python src/train.py --mode rgb

# 4. Train HSI regressor (50 epochs; ~25 mins on RTX 3050 4GB)
python src/train.py --mode hsi

# 5. Evaluate and regenerate logs/ plots
python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth --gradcam
python src/evaluate.py --mode hsi --ckpt models/checkpoints/hsi_best.pth
```

Monitor training curves with TensorBoard:
```powershell
tensorboard --logdir logs
```

---

## Repository Structure

```
Tea-Leaf-Diagnostics-Hyperspectral-Workbench/
├── app.py                        # FastAPI server & API routes (/api/classify, /api/hsi, /api/diagnostics)
├── config.py                     # Auto-resolved paths, hyperparameters, label mappings, checkpoint resolver
├── launch.bat                    # One-click Windows launcher (opens browser automatically)
├── verify.py                     # Environment, data, model, and GPU sanity checks
├── requirements.txt              # Python dependencies
├── generate_docs.py              # Script that generates PROJECT_DOCUMENTATION.docx
├── PROJECT_DOCUMENTATION.md      # Full project & architecture documentation (Markdown)
├── PROJECT_DOCUMENTATION.docx    # Formatted academic project report (Word)
│
├── web/                          # Workbench frontend (HTML / CSS / Vanilla JS)
│   ├── index.html
│   ├── app.js
│   └── styles.css
│
├── src/
│   ├── preprocess.py             # RGB folder crawler + HSI PCA (204 -> 30 bands) pipeline
│   ├── dataset.py                # TeaRGBDataset, TeaHSIDataset, albumentations & HSI transforms
│   ├── model.py                  # TeaRGBModel (EfficientNetV2-RW-S) & TeaHSIModel (3D-CNN + Swin)
│   ├── train.py                  # Training loops (2-phase warmup, AMP fp16, cosine LR, TensorBoard)
│   ├── evaluate.py               # Confusion matrix, macro/weighted F1, Grad-CAM grid, HSI R² scatter
│   └── infer.py                  # CLI inference for single RGB images and HSI .npy cubes
│
├── data/
│   ├── annotations/              # label_map.json, hsi_train.csv, hsi_val.csv, hsi_test.csv
│   ├── processed/hsi/            # band_scaler.pkl, pca_model.pkl, and 5 sample .npy cubes
│   ├── test_images/              # Quick test tea leaf JPEGs for Tab 1
│   └── raw/                      # Folder placeholders with dataset download README.txt instructions
│
├── models/checkpoints/           # rgb_best_infer.pth & hsi_best_infer.pth (tracked via Git LFS)
└── logs/                         # Saved evaluation plots (confusion matrix, Grad-CAM, HSI scatter)
```

---

## Team Collaboration Workflow (2 Members)

To avoid merge conflicts and keep Git fast:

1. **Always pull before starting work:**
   ```powershell
   git pull origin main
   git lfs pull
   ```
2. **Work on a branch for new features/experiments:**
   ```powershell
   git checkout -b feature/your-task
   # make changes, test with python verify.py and python app.py
   git add .
   git commit -m "Describe your change"
   git push -u origin feature/your-task
   ```
3. **Never commit raw datasets or intermediate epoch checkpoints** — `.gitignore` already blocks `data/raw/*`, full `rgb_*.csv`, and `*_epoch*.pth`.
4. **If you retrain and want to share updated weights**, export inference-only weights (`rgb_best_infer.pth` / `hsi_best_infer.pth`) containing only `epoch`, `model`, and metrics (no optimizer buffers) so Git LFS stays lightweight.

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Checkpoint not found` in UI | Run `git lfs pull` inside the repo folder; verify `models/checkpoints/*_infer.pth` are ~90–111 MB, not 1 KB pointers. |
| `CUDA out of memory` during training | Lower `BATCH_SIZE` in `config.py` (e.g., `32` -> `16`) and keep `NUM_WORKERS = 2`. |
| `AttributeError` / HuggingFace Hub error with `timm` | Ensure `huggingface-hub<1.0.0` is installed (`pip install "huggingface-hub>=0.24.0,<1.0.0"`). |
| `OSError: [WinError 6714]` on Windows | Caused by running inside a OneDrive-synced path; move the repo to `C:\Projects\...` or pause OneDrive sync. |
| `verify.py` fails on `TeaHSIDataset` or `app.py` | Confirm you activated `venv` and ran commands from the repository root folder. |
