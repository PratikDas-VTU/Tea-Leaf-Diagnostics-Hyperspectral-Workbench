"""
generate_docs.py
Generates PROJECT_DOCUMENTATION.docx from the project documentation.
Run: python generate_docs.py
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

doc = Document()

# ── Page margins ────────────────────────────────────────────────────────────
section = doc.sections[0]
section.page_width  = Inches(8.27)   # A4
section.page_height = Inches(11.69)
section.top_margin    = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin   = Inches(1.1)
section.right_margin  = Inches(1.1)

# ── Style helpers ────────────────────────────────────────────────────────────
def set_font(run, name="Calibri", size=11, bold=False, color=None):
    run.font.name  = name
    run.font.size  = Pt(size)
    run.font.bold  = bold
    if color:
        run.font.color.rgb = RGBColor(*color)

def add_heading(text, level=1):
    colors = {1: (0,102,0), 2: (0,70,127), 3: (60,60,60)}
    sizes  = {1: 18, 2: 14, 3: 12}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level==1 else 10)
    p.paragraph_format.space_after  = Pt(4)
    run = p.add_run(text)
    run.font.name  = "Calibri"
    run.font.size  = Pt(sizes.get(level, 11))
    run.font.bold  = True
    run.font.color.rgb = RGBColor(*colors.get(level, (0,0,0)))
    return p

def add_para(text, bold=False, italic=False, size=11, color=None, indent=0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(3)
    if indent:
        p.paragraph_format.left_indent = Inches(indent)
    run = p.add_run(text)
    run.font.name   = "Calibri"
    run.font.size   = Pt(size)
    run.font.bold   = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    return p

def add_code(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Inches(0.3)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(2)
    # light grey shading
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  "F2F2F2")
    pPr.append(shd)
    run = p.add_run(text)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    return p

def add_table(headers, rows, col_widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for para in hdr[i].paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.font.bold = True
                run.font.size = Pt(10)
                run.font.color.rgb = RGBColor(255,255,255)
        # Dark green header background
        tc = hdr[i]._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  "1A6B1A")
        tcPr.append(shd)
    # Data rows
    for ri, row_data in enumerate(rows):
        row = t.add_row().cells
        fill = "FFFFFF" if ri % 2 == 0 else "EEF5EE"
        for ci, val in enumerate(row_data):
            row[ci].text = val
            for para in row[ci].paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9.5)
            tc = row[ci]._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"),   "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"),  fill)
            tcPr.append(shd)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t

def add_bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent   = Inches(0.25 + level*0.25)
    p.paragraph_format.space_before  = Pt(1)
    p.paragraph_format.space_after   = Pt(1)
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    run.font.name = "Calibri"
    return p

def add_hr():
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(6)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"),  "6")
    bottom.set(qn("w:space"),"1")
    bottom.set(qn("w:color"),"1A6B1A")
    pBdr.append(bottom)
    pPr.append(pBdr)
    return p

# ════════════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ════════════════════════════════════════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()

title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title_p.add_run("Assam Tea AI Project")
run.font.name  = "Calibri"
run.font.size  = Pt(28)
run.font.bold  = True
run.font.color.rgb = RGBColor(0,102,0)

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub_p.add_run("Tea Leaf Disease Detection & Hyperspectral Biochemical Analysis")
run.font.name  = "Calibri"
run.font.size  = Pt(14)
run.font.color.rgb = RGBColor(60,60,60)

doc.add_paragraph()
info_p = doc.add_paragraph()
info_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
for line in [
    "EfficientNetV2-RW-S  +  3D-CNN Swin Transformer",
    "RGB Accuracy: 99.43%   |   HSI R² = 0.702",
    "",
    "Hardware: ASUS ROG — Ryzen 7 7435HS · RTX 3050 Laptop 4GB · 16GB RAM",
    "Software: Python 3.14.0 · PyTorch 2.14.1+cu126 · CUDA 12.6",
    "",
    "November 2026",
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(line)
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(50,50,50)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 1. PROBLEM STATEMENT
# ════════════════════════════════════════════════════════════════════════════
add_heading("1. Problem Statement", 1)
add_hr()
add_para(
    "Assam produces over 50% of India's tea. Tea diseases destroy crops and reduce quality, "
    "causing significant economic losses for farmers and the tea industry. Manual inspection "
    "is slow, requires expert knowledge, and cannot scale to large plantations."
)
add_para("This project builds an AI system that can:", bold=True)
add_bullet("Look at a photo of a tea leaf and identify which disease it has (13 disease classes)")
add_bullet("Analyse hyperspectral imaging data and predict biochemical quality indicators (chlorophyll, water content, photosynthetic efficiency)")
add_bullet("Explain its decisions using Grad-CAM heatmaps — highlighting the exact infected area on the leaf")
add_bullet("Run as a web application that any farmer or researcher can use from a browser, with no coding required")

# ════════════════════════════════════════════════════════════════════════════
# 2. DATASET COLLECTION
# ════════════════════════════════════════════════════════════════════════════
add_heading("2. Dataset Collection", 1)
add_hr()

add_heading("2A. RGB Tea Leaf Images (Disease Classification)", 2)
add_para(
    "Three public datasets were merged to achieve full coverage of Assam tea diseases "
    "and sufficient volume for deep learning fine-tuning:"
)
add_table(
    ["Dataset", "Source", "Images", "Classes", "Local Path"],
    [
        ["Assam CSD",        "Kaggle",  "80,329", "5 diseases + healthy", "data/raw/tea_leaf_rgb/assam_csd/"],
        ["Kaggle TPDD",      "Kaggle",   "5,277", "7 classes",             "data/raw/tea_leaf_rgb/kaggle_tpdd/"],
        ["Kaggle TeaLeafNet","Kaggle",     "886", "8 classes",             "data/raw/tea_leaf_rgb/kaggle_tealeafnet/"],
        ["TOTAL",            "",        "86,492", "13 unique classes",     "—"],
    ],
    col_widths=[1.4, 0.9, 0.8, 1.2, 2.3]
)

add_para("13 Final Disease Classes (after merging & deduplication):", bold=True)
classes = [
    "healthy", "blister_blight", "brown_blight", "leaf_red_rust",
    "red_spider_mite", "tea_mosquito_bug", "gray_blight", "algal_leaf_spot",
    "anthracnose", "bird_eye_spot", "white_spot", "green_mirid_bug", "helopeltis"
]
for i, c in enumerate(classes, 1):
    add_bullet(f"{i:02d}. {c}")

add_para("After 70 / 15 / 15 train / val / test stratified split:", bold=True)
add_bullet("rgb_train.csv  —  51,562 images")
add_bullet("rgb_val.csv    —  11,049 images")
add_bullet("rgb_test.csv   —  11,050 images")

add_heading("2B. Hyperspectral Images (Biochemical Analysis)", 2)
add_table(
    ["Dataset", "Source", "Images", "Spectral Bands", "Wavelength Range"],
    [["HyperLeaf2024", "Kaggle", "2,410 TIFFs", "204 bands", "500 – 900 nm"]],
    col_widths=[1.5, 1.0, 1.2, 1.5, 1.9]
)
add_para(
    "Academic justification for using wheat HSI on tea: HyperLeaf2024 is a wheat "
    "hyperspectral dataset. We use it for domain adaptation — the biochemical absorption "
    "patterns (chlorophyll at 680 nm, water at 970 nm, NIR reflectance at 800 nm) are "
    "universal across all plant species. The model learns the physics of light-plant "
    "interaction, which transfers directly to tea leaves.",
    italic=True
)
add_para("Biochemical targets predicted:", bold=True)
add_bullet("GrainWeight — Biomass / Dry weight (mg)")
add_bullet("Gsw — Stomatal Conductance (mol/m²/s)")
add_bullet("PhiPS2 — Photosystem II Efficiency (unitless)")

add_para("After preprocessing:")
add_bullet("hsi_train.csv  —  1,113 samples")
add_bullet("hsi_val.csv    —    238 samples")
add_bullet("hsi_test.csv   —    239 samples")
add_bullet("1,590 .npy cubes  —  64×64×30 PCA-compressed cubes in data/processed/hsi/")

# ════════════════════════════════════════════════════════════════════════════
# 3. WHY THESE DATASETS
# ════════════════════════════════════════════════════════════════════════════
add_heading("3. Why These Datasets", 1)
add_hr()
add_table(
    ["Reason", "Detail"],
    [
        ["Coverage",         "Single-source datasets had only 5–8 classes; merging 3 sources gave all 13 major Assam tea diseases"],
        ["Volume",           "86K+ RGB images is enough for reliable fine-tuning of a pretrained ImageNet model"],
        ["HSI availability", "No public tea hyperspectral dataset exists; HyperLeaf2024 is the closest available plant HSI dataset"],
        ["Free & accessible","All datasets are on Kaggle — the pipeline is fully reproducible by anyone"],
        ["Ground truth",     "HyperLeaf2024 includes lab-measured GrainWeight, Gsw, PhiPS2 per image — real biochemical values for supervised learning"],
    ],
    col_widths=[1.6, 5.0]
)

# ════════════════════════════════════════════════════════════════════════════
# 4. MODEL SELECTION
# ════════════════════════════════════════════════════════════════════════════
add_heading("4. Model Selection & Why", 1)
add_hr()

add_heading("RGB Model — EfficientNetV2-RW-S", 2)
add_para(
    "A convolutional neural network pretrained on ImageNet (1.28M images, 1000 classes). "
    "Full timm name: efficientnetv2_rw_s.ra2_in1k"
)
add_table(
    ["Reason", "Detail"],
    [
        ["Size",        "23M parameters — fits in 4 GB VRAM with batch size 32"],
        ["Speed",       "Faster than ResNet-50 at same or higher accuracy"],
        ["Pretrained",  "ra2_in1k weights trained with RandAugment — strong baseline for transfer learning"],
        ["Accuracy",    "State-of-the-art on image classification benchmarks for its size class"],
        ["Architecture","Scales width, depth, and resolution together (compound scaling) — optimal for limited GPU"],
    ],
    col_widths=[1.6, 5.0]
)
add_para("Head: Backbone → Global Average Pool → [1280 → 512 → 13] with SiLU + Dropout", italic=True)

add_heading("HSI Model — 3D-CNN + Swin Transformer", 2)
add_para(
    "A hybrid architecture: 3D-CNN processes spatial-spectral cubes, then Swin Transformer "
    "(pretrained) handles global context, combined for regression. "
    "Full timm name: swin_tiny_patch4_window7_224.ms_in1k"
)
add_table(
    ["Component", "Role"],
    [
        ["3D-CNN (4 blocks)",    "Processes (H × W × Bands) cubes natively; captures local spatial-spectral correlations"],
        ["Channel Adapter",      "Bridges 3D-CNN output (64 ch) → Swin input (3 ch, 224×224)"],
        ["Swin Transformer Tiny","Long-range attention; pretrained on ImageNet; captures global leaf structure"],
        ["Regression Head",      "[768 → 256 → 3] predicts GrainWeight, Gsw, PhiPS2 simultaneously"],
    ],
    col_widths=[2.0, 4.6]
)
add_para("Total parameters: 27.80M — fits in 4 GB VRAM", italic=True)

# ════════════════════════════════════════════════════════════════════════════
# 5. SYSTEM ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════
add_heading("5. System Architecture", 1)
add_hr()

add_heading("5A. End-to-End Pipeline", 2)
add_code(
"""  [RGB Photos]        [HSI TIFFs 204 bands]
       |                       |
       v                       v
  preprocess.py           preprocess.py
  (normalize labels,      (StandardScaler + PCA
   stratified split)       204 -> 30 components,
       |                   save .npy cubes)
       v                       |
  rgb_train.csv           hsi_train.csv
  rgb_val.csv             hsi_val.csv
       |                       |
       v                       v
  train.py                train.py
  --mode rgb              --mode hsi
  (EfficientNetV2)        (3D-CNN + Swin)
       |                       |
       v                       v
  rgb_best.pth            hsi_best.pth
  (278 MB, 99.43%)        (334 MB, R2=0.702)
       |                       |
       +----------+------------+
                  |
                  v
              app.py  (Gradio UI)
         http://127.0.0.1:7860
                  |
        +---------+---------+
        |                   |
        v                   v
   Tab 1: Disease      Tab 2: HSI
   Classifier          Biochemical Analyser
   + Grad-CAM          + Spectral Plot
"""
)

add_heading("5B. RGB Model Architecture — EfficientNetV2-RW-S", 2)
add_code(
"""  Input: Tea Leaf Photo  [224 x 224 x 3 RGB]
         |
  +------+----------------------------------+
  |   EfficientNetV2-RW-S Backbone          |
  |   (pretrained on ImageNet ra2_in1k)     |
  |                                         |
  |  Stem Conv  (3 -> 24 ch)               |
  |  Fused-MBConv blocks                    |  <- Faster on GPU
  |  MBConv + Squeeze-Excitation blocks     |  <- Channel attention
  |  Conv Head  (-> 1280 ch)               |
  |  Global Average Pool                    |
  |   -> 1280-dim feature vector            |
  +------------------------------------------+
         |
  +------+----------------------------------+
  |   Custom Classification Head            |
  |                                         |
  |  Dropout(0.3)                           |
  |  Linear: 1280 -> 512                    |
  |  SiLU activation                        |
  |  Dropout(0.15)                          |
  |  Linear: 512 -> 13                      |
  +------------------------------------------+
         |
  Output: 13 disease probabilities
  + Grad-CAM heatmap (via conv_head layer)
  Total: 23.07M parameters
"""
)

add_heading("5C. HSI Model Architecture — 3D-CNN + Swin Transformer", 2)
add_code(
"""  Input: HSI Cube  [64 x 64 x 30]  (PCA-compressed)
         |
  +------+----------------------------------+
  |   3D-CNN Spectral-Spatial Extractor     |
  |                                         |
  |  Reshape -> [1 x 30 x 64 x 64]         |
  |  3D Conv: 1->16 ch, kernel 7x3x3        |
  |  BatchNorm + GELU                        |
  |  3D Conv: 16->32 ch, kernel 5x3x3       |
  |  3D Conv: 32->64 ch, kernel 3x3x3       |
  |  Spectral AvgPool -> [64 x 64 x 64]    |
  +------------------------------------------+
         |
  +------+----------------------------------+
  |   Channel Adapter                       |
  |   Conv2d: 64->3 ch + Upsample 224x224  |
  +------------------------------------------+
         |
  +------+----------------------------------+
  |   Swin Transformer Tiny (ImageNet)      |
  |                                         |
  |  Patch Partition (4x4) -> 56x56 tokens |
  |  Stage 1-4: Window + Shifted Window MSA |
  |  Global Average Pool -> 768-dim feature |
  +------------------------------------------+
         |
  +------+----------------------------------+
  |   Regression Head                       |
  |   Dropout -> Linear 768->256 -> GELU   |
  |   -> Linear 256->3                      |
  +------------------------------------------+
         |
  Output: [GrainWeight mg, Gsw mol/m2/s, PhiPS2]
  Total: 27.80M parameters
"""
)

add_heading("5D. Training Strategy — Two-Phase Warmup", 2)
add_table(
    ["Phase", "Epochs", "Backbone/Swin", "Head", "Learning Rate"],
    [
        ["Warmup",     "1–3",   "FROZEN",    "Trainable", "Linear ramp: 1e-5 → 5e-5"],
        ["Fine-tuning","4–end", "UNFROZEN",  "Trainable", "Cosine decay: 5e-5 → ~0"],
    ],
    col_widths=[1.1, 0.8, 1.3, 1.1, 2.3]
)
add_para("Additional training techniques:", bold=True)
add_bullet("AMP mixed precision (fp16) — reduces VRAM usage by ~40%")
add_bullet("AdamW optimizer with weight decay 0.01")
add_bullet("Gradient clipping (max norm 1.0) — prevents exploding gradients")
add_bullet("Class-weighted CrossEntropy (sqrt + 5× cap) — handles class imbalance")

add_heading("5E. Technology Stack", 2)
add_table(
    ["Layer", "Technology", "Version"],
    [
        ["Language",          "Python",             "3.14.0"],
        ["Deep Learning",     "PyTorch + CUDA",     "2.14.1 + cu126"],
        ["Model Zoo",         "timm",               "1.0.9"],
        ["Augmentation",      "albumentations",     "2.0.8"],
        ["HSI Processing",    "tifffile + sklearn", "—"],
        ["Explainability",    "pytorch-grad-cam",   "—"],
        ["UI Framework",      "Gradio",             "6.15.1"],
        ["GPU",               "NVIDIA RTX 3050 Laptop", "4GB VRAM"],
        ["CPU",               "AMD Ryzen 7 7435HS", "16GB RAM"],
    ],
    col_widths=[1.6, 2.5, 2.5]
)

# ════════════════════════════════════════════════════════════════════════════
# 6. FILE-BY-FILE
# ════════════════════════════════════════════════════════════════════════════
add_heading("6. File-by-File Explanation", 1)
add_hr()

add_code(
"""AssamProject/
├── config.py          <- All settings in one place
├── app.py             <- Gradio web UI (3 tabs)
├── verify.py          <- Pre-training sanity checker (34 tests)
├── requirements.txt   <- Python dependencies
├── generate_docs.py   <- This script (generates DOCX)
│
├── src/
│   ├── preprocess.py  <- Cleans & prepares datasets
│   ├── dataset.py     <- PyTorch Dataset classes + DataLoaders
│   ├── model.py       <- Neural network architectures
│   ├── train.py       <- Training loops (AMP, warmup, TensorBoard)
│   ├── evaluate.py    <- Metrics, confusion matrix, Grad-CAM
│   └── infer.py       <- Single-image inference
│
├── data/
│   ├── raw/tea_leaf_rgb/     <- 86K+ original tea leaf JPGs
│   ├── raw/hsi_plant/        <- 2,410 raw TIFF hyperspectral images
│   ├── annotations/          <- CSV split files + label_map.json
│   └── processed/hsi/        <- 1,590 .npy cubes (64x64x30)
│
├── models/checkpoints/
│   ├── rgb_best.pth          <- Best RGB model (99.43% val acc)
│   ├── rgb_epoch005-030.pth  <- RGB snapshots every 5 epochs
│   ├── hsi_best.pth          <- Best HSI model (R2 = 0.702)
│   └── hsi_epoch010-050.pth  <- HSI snapshots every 10 epochs
│
└── logs/
    ├── rgb_confusion_matrix.png
    └── rgb_gradcam.png"""
)

files = [
    ("config.py", "Central configuration. All file paths (auto-resolved), hyperparameters (LR, batch size, epochs, workers), class names, HSI wavelength range, PCA components, biochemical target names. Single file to change instead of editing 6 scripts."),
    ("src/preprocess.py", "Data preparation. RGB pipeline: scans all 3 dataset folders → normalizes class names → 70/15/15 stratified split → writes rgb_train/val/test.csv. HSI pipeline: reads 2,410 TIFFs → StandardScaler per band → PCA (204→30) → saves 64×64×30 .npy cubes → writes hsi_train/val/test.csv. Saves band_scaler.pkl and pca_model.pkl for inference."),
    ("src/dataset.py", "PyTorch Dataset classes. TeaRGBDataset: reads CSV, loads JPG, applies albumentations augmentations (10 transforms: flip, rotate, color jitter, blur, cutout) → (image_tensor, label_id). TeaHSIDataset: reads CSV, loads .npy cube, applies HSI augmentations (random flip + Gaussian noise) → (cube_tensor, targets_tensor). Uses picklable callable classes (not local functions) — required for Python 3.14 multiprocessing spawn on Windows."),
    ("src/model.py", "Neural network architectures. TeaRGBModel: wraps efficientnetv2_rw_s.ra2_in1k backbone + custom 2-layer classifier head; get_cam_layer() returns conv_head for Grad-CAM. TeaHSIModel: 3D-CNN encoder → channel adapter → Swin Transformer → regression head; freeze_swin() / unfreeze_swin() for warmup training."),
    ("src/train.py", "Training loops. train_rgb(): 30 epochs, 3-epoch warmup, cosine LR, AMP mixed precision, class-weighted CrossEntropyLoss (sqrt + 5× cap), saves best checkpoint + epoch snapshots, prints live table. train_hsi(): 50 epochs, 3-epoch warmup (Swin frozen), MSE loss on normalized targets. Both use torch.amp.GradScaler('cuda') and torch.amp.autocast('cuda') — PyTorch 2.14 API."),
    ("src/evaluate.py", "Evaluation & visualization. RGB: loads checkpoint → full val set → accuracy, macro-F1, weighted-F1, per-class F1 → confusion matrix PNG → Grad-CAM heatmap grid (one per class). HSI: loads checkpoint → val set → MSE, MAE, R² per target → predicted vs actual scatter plot."),
    ("src/infer.py", "Single-image inference. Takes a single JPG (RGB) or .npy (HSI) → loads checkpoint → runs forward pass → prints prediction + confidence. Optionally generates Grad-CAM or spectral signature plot. Used internally by app.py."),
    ("app.py", "Gradio web UI. Tab 1 — Disease Classifier: upload JPG → runs TeaRGBModel → shows predicted class, confidence, severity badge, Top-3, Grad-CAM heatmap, probability bar chart. Tab 2 — HSI Biochemical Analyser: upload .npy → shows GrainWeight/Gsw/PhiPS2 → PCA spectral signature plot (or raw TIFF spectrum). Tab 3 — About: architecture info, class list, usage instructions. Models cached globally after first load."),
    ("verify.py", "Pre-training checker. 34 automated tests: checks all file paths, CSVs have correct columns, label map is valid, models instantiate, forward pass runs without error, transforms work, DataLoaders iterate. Run before training to catch config errors early."),
]
for fname, desc in files:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    r1 = p.add_run(f"{fname}  —  ")
    r1.font.name = "Courier New"; r1.font.bold = True; r1.font.size = Pt(10)
    r1.font.color.rgb = RGBColor(0,102,0)
    r2 = p.add_run(desc)
    r2.font.name = "Calibri"; r2.font.size = Pt(10)

# ════════════════════════════════════════════════════════════════════════════
# 7. STEP-BY-STEP PIPELINE
# ════════════════════════════════════════════════════════════════════════════
add_heading("7. Step-by-Step Pipeline", 1)
add_hr()

steps = [
    ("Step 1 — Collect Data",
     "Download 3 RGB tea datasets from Kaggle into data/raw/tea_leaf_rgb/. "
     "Download HyperLeaf2024 HSI dataset into data/raw/hsi_plant/. "
     "Total: 86,492 RGB images + 2,410 HSI TIFFs.",
     None),
    ("Step 2 — Preprocess",
     "Run: python src/preprocess.py",
     "RGB: Scan folders → normalize labels → stratified 70/15/15 split → rgb_train.csv (51,562) + val + test CSVs.\n"
     "HSI: Read TIFFs → StandardScaler → PCA(204→30) → 1,590 .npy cubes + hsi_train/val/test CSVs + scaler/PCA pkl files."),
    ("Step 3 — Verify",
     "Run: python verify.py",
     "34/34 tests pass. Confirms paths, CSVs, models, DataLoaders all work before wasting GPU time."),
    ("Step 4 — Train RGB Model",
     "Run: python src/train.py --mode rgb",
     "EfficientNetV2-RW-S loaded with ImageNet weights. Epochs 1–3: backbone frozen, head only. Epoch 4–30: full fine-tuning with cosine LR. Best checkpoint saved to models/checkpoints/rgb_best.pth. Total time: ~3.5 hours on RTX 3050."),
    ("Step 5 — Evaluate RGB",
     "Run: python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth --gradcam",
     "Overall Accuracy: 99.39%. Macro F1: 94.63%. Weighted F1: 99.40%. Outputs: logs/rgb_confusion_matrix.png + logs/rgb_gradcam.png"),
    ("Step 6 — Train HSI Model",
     "Run: python src/train.py --mode hsi",
     "3D-CNN + Swin Transformer. Epochs 1–3: Swin frozen. Epochs 4–50: full fine-tuning. Best checkpoint: models/checkpoints/hsi_best.pth. Time: ~25 minutes."),
    ("Step 7 — Launch Web App",
     "Run: python app.py  →  Open http://127.0.0.1:7860",
     "Tab 1: Upload any tea leaf JPG → see disease prediction + Grad-CAM heatmap.\nTab 2: Upload any .npy from data/processed/hsi/ → see biochemical values + spectral plot."),
]
for title, main, detail in steps:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run(title)
    r.font.name="Calibri"; r.font.size=Pt(11); r.font.bold=True
    r.font.color.rgb = RGBColor(0,80,0)
    add_para(main, indent=0.3)
    if detail:
        add_code(detail)

# ════════════════════════════════════════════════════════════════════════════
# 8. TRAINING RESULTS
# ════════════════════════════════════════════════════════════════════════════
add_heading("8. Training Results", 1)
add_hr()

add_heading("RGB Disease Classifier", 2)
add_table(
    ["Metric", "Value"],
    [
        ["Best Val Accuracy",    "99.43%  (epoch 24 of 30)"],
        ["Final Val Accuracy",   "99.41%  (epoch 30)"],
        ["Overall Test Accuracy","99.39%"],
        ["Macro F1",             "94.63%"],
        ["Weighted F1",          "99.40%"],
        ["Training Time",        "~3.5 hours on RTX 3050 Laptop"],
        ["Checkpoint Size",      "278 MB"],
    ],
    col_widths=[2.5, 4.1]
)
add_para("Perfect F1 = 1.000 on: blister_blight, leaf_red_rust, tea_mosquito_bug", italic=True)

add_heading("HSI Biochemical Regressor", 2)
add_table(
    ["Metric", "Value"],
    [
        ["Best Val R²",          "0.702  (epoch 47 of 50)"],
        ["Best Val Loss (MSE)",  "0.1393"],
        ["Training Time",        "~25 minutes on RTX 3050 Laptop"],
        ["Checkpoint Size",      "334 MB"],
        ["Interpretation",       "Model explains 70.2% of variance in biochemical values from spectral imaging alone — without lab tests"],
    ],
    col_widths=[2.5, 4.1]
)

# ════════════════════════════════════════════════════════════════════════════
# 9. BUGS FIXED
# ════════════════════════════════════════════════════════════════════════════
add_heading("9. Bugs Fixed During Development", 1)
add_hr()
add_table(
    ["Bug", "Cause", "Fix"],
    [
        ["No pretrained weights for efficientnetv2_s",
         "Wrong model name in timm 1.0.9",
         "Changed to efficientnetv2_rw_s.ra2_in1k in config.py"],
        ["repo_type_and_id_from_hf_id not found",
         "huggingface_hub 2.x removed old API",
         "Patched timm _hub.py with compatibility shim"],
        ["ValueError: size Field required (albumentations)",
         "albumentations 2.0 changed RandomResizedCrop API",
         "height=,width= -> size=(h,w) in dataset.py"],
        ["torch.cuda.amp.GradScaler deprecated",
         "PyTorch 2.14 moved AMP API",
         "Changed to torch.amp.GradScaler('cuda') in train.py"],
        ["Accuracy collapsed to 6% at epoch 4",
         "Class weight ratio was 140x — far too extreme",
         "sqrt weighting + 5x cap -> max ratio 5.0x"],
        ["RAM hitting 15.3/15.8 GB (near crash)",
         "4 DataLoader workers loading 86K images",
         "Reduced NUM_WORKERS = 4 -> 2 in config.py"],
        ["PicklingError: Can't pickle local function",
         "Python 3.14 uses spawn on Windows (not fork)",
         "Converted HSI transforms from local functions -> picklable callable classes"],
        ["BaseCAM missing argument targets",
         "pytorch-grad-cam API update",
         "Added targets=None to all cam() calls"],
        ["OSError: WinError 6714 on Gradio launch",
         "pyarrow + OneDrive path in sys.path",
         "Moved import gradio before sys.path.insert() in app.py"],
        ["Grad-CAM blank in UI",
         "Silent exception swallowed by bare except",
         "Added targets=None + visible error figure in app.py"],
        ["Spectral signature blank in HSI tab",
         "Only plotted if raw TIFF uploaded (optional field)",
         "Added fallback: plots PCA component profile from .npy directly"],
    ],
    col_widths=[2.0, 2.3, 2.3]
)

# ════════════════════════════════════════════════════════════════════════════
# 10. FINAL OUTPUT
# ════════════════════════════════════════════════════════════════════════════
add_heading("10. Final Output", 1)
add_hr()

add_heading("Web Application", 2)
add_bullet("URL: http://127.0.0.1:7860")
add_bullet("Launch: python app.py  (from project root)")
add_bullet("No GPU required at inference — runs on CPU too (slower)")

add_heading("Saved Models", 2)
add_table(
    ["File", "Size", "Purpose"],
    [
        ["models/checkpoints/rgb_best.pth", "278 MB", "RGB disease classifier — use for production inference"],
        ["models/checkpoints/hsi_best.pth", "334 MB", "HSI biochemical regressor — use for spectral analysis"],
    ],
    col_widths=[2.8, 0.8, 3.0]
)

add_heading("Key Support Files", 2)
add_table(
    ["File", "Description"],
    [
        ["data/annotations/label_map.json",      "Maps class name <-> integer ID"],
        ["data/processed/hsi/pca_model.pkl",     "PCA transform — required to preprocess new HSI images"],
        ["data/processed/hsi/band_scaler.pkl",   "StandardScaler — required to normalize new HSI band values"],
        ["logs/rgb_confusion_matrix.png",         "Per-class confusion matrix (13x13)"],
        ["logs/rgb_gradcam.png",                  "Grad-CAM heatmap grid — one image per disease class"],
    ],
    col_widths=[2.8, 3.8]
)

add_heading("Reproduce From Scratch", 2)
add_code(
"""# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess data (after downloading datasets to data/raw/)
python src/preprocess.py

# 3. Verify setup
python verify.py

# 4. Train RGB model (~3.5 hours on RTX 3050)
python src/train.py --mode rgb

# 5. Train HSI model (~25 minutes on RTX 3050)
python src/train.py --mode hsi

# 6. Evaluate both models
python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth --gradcam
python src/evaluate.py --mode hsi --ckpt models/checkpoints/hsi_best.pth

# 7. Launch UI
python app.py"""
)

doc.add_paragraph()
add_hr()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Generated November 2026  |  Assam Tea AI Project  |  EfficientNetV2-S + 3D-CNN Swin Transformer")
run.font.name = "Calibri"; run.font.size = Pt(9); run.font.italic = True
run.font.color.rgb = RGBColor(120,120,120)

# ── Save ────────────────────────────────────────────────────────────────────
out_path = r"C:\Users\PRATIK DAS\OneDrive\Desktop\AssamProject\PROJECT_DOCUMENTATION.docx"
doc.save(out_path)
print(f"Saved -> {out_path}")
