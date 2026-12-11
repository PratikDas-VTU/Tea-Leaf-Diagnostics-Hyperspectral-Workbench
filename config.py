"""
Central configuration for Tea Leaf HSI Project.
All paths, hyperparameters, and label mappings live here.
"""

import os
from pathlib import Path

# ─────────────────────────── Base Paths ────────────────────────────
# Automatically resolves to the repository root on any machine.
# Override with ASSAM_PROJECT_BASE environment variable if needed.
BASE = Path(os.environ.get("ASSAM_PROJECT_BASE", Path(__file__).resolve().parent))


def resolve_data_path(path_value: "str | Path") -> Path:
    """
    Resolve a stored CSV file path cleanly across machines.
    If the exact path does not exist (e.g. saved on another PC under a different
    home folder), remap the relative '.../data/...' portion onto BASE.
    """
    p = Path(str(path_value))
    if p.exists():
        return p
    norm = str(path_value).replace("\\", "/")
    for marker in ("/data/", "data/"):
        idx = norm.find(marker)
        if idx != -1:
            rel = norm[idx:].lstrip("/")
            candidate = BASE / Path(rel)
            if candidate.exists():
                return candidate
    return p


def resolve_checkpoint(stem: str) -> Path:
    """
    Return the best available checkpoint in MODELS_DIR for a model stem
    (e.g. 'rgb_best' -> prefers 'rgb_best.pth', falls back to 'rgb_best_infer.pth').
    """
    full_ckpt = MODELS_DIR / f"{stem}.pth"
    if full_ckpt.exists():
        return full_ckpt
    infer_ckpt = MODELS_DIR / f"{stem}_infer.pth"
    if infer_ckpt.exists():
        return infer_ckpt
    return full_ckpt

# Raw data
RGB_ASSAM   = BASE / "data" / "raw" / "tea_leaf_rgb" / "assam_csd" / "Tea Leaf Dataset"
RGB_TPDD    = BASE / "data" / "raw" / "tea_leaf_rgb" / "kaggle_tpdd" / "teaLeafBD" / "teaLeafBD"
RGB_SICK    = BASE / "data" / "raw" / "tea_leaf_rgb" / "kaggle_tealeafnet" / "tea sickness dataset"
HSI_DIR     = BASE / "data" / "raw" / "hsi_plant" / "hyperleaf2024" / "images"
HSI_CSV     = BASE / "data" / "raw" / "hsi_plant" / "hyperleaf2024" / "train.csv"

# Processed / output
PROCESSED   = BASE / "data" / "processed"
ANNOTATIONS = BASE / "data" / "annotations"
MODELS_DIR  = BASE / "models" / "checkpoints"
LOGS_DIR    = BASE / "logs"

# ─────────────────────────── Disease Labels ─────────────────────────
# Canonical label set (12 disease classes + healthy = 13 total)
DISEASE_CLASSES = [
    "healthy",           # 0
    "blister_blight",    # 1
    "brown_blight",      # 2
    "leaf_red_rust",     # 3
    "red_spider_mite",   # 4
    "tea_mosquito_bug",  # 5
    "gray_blight",       # 6
    "algal_leaf_spot",   # 7
    "anthracnose",       # 8
    "bird_eye_spot",     # 9
    "white_spot",        # 10
    "green_mirid_bug",   # 11
    "helopeltis",        # 12  (same as mosquito bug but separate dataset label)
]
NUM_DISEASE_CLASSES = len(DISEASE_CLASSES)
DISEASE_TO_IDX = {c: i for i, c in enumerate(DISEASE_CLASSES)}

# Folder name → canonical label mapping (handles all 3 datasets)
FOLDER_TO_LABEL = {
    # assam_csd (Diseased Leaves subfolders + Healthy Leaves folder)
    "Healthy Leaves":          "healthy",
    "Blister_Blight":          "blister_blight",
    "Brown_Blight":            "brown_blight",
    "Leaf_Red_Rust":           "leaf_red_rust",
    "Red_Spider_Mite":         "red_spider_mite",
    "Tea_Mosquito_Bug":        "tea_mosquito_bug",

    # kaggle_tpdd (teaLeafBD)
    "1. Tea algal leaf spot":  "algal_leaf_spot",
    "2. Brown Blight":         "brown_blight",
    "3. Gray Blight":          "gray_blight",
    "4. Helopeltis":           "helopeltis",
    "5. Red spider":           "red_spider_mite",
    "6. Green mirid bug":      "green_mirid_bug",
    "7. Healthy leaf":         "healthy",

    # kaggle_tealeafnet (tea sickness dataset)
    "algal leaf":              "algal_leaf_spot",
    "Anthracnose":             "anthracnose",
    "bird eye spot":           "bird_eye_spot",
    "brown blight":            "brown_blight",
    "gray light":              "gray_blight",
    "healthy":                 "healthy",
    "red leaf spot":           "leaf_red_rust",
    "white spot":              "white_spot",
}

# ─────────────────────────── HSI Settings ───────────────────────────
HSI_BANDS        = 204          # original number of spectral bands
HSI_PCA_COMPS    = 30           # reduce to this many components
HSI_SPATIAL_SIZE = 64           # spatial resize (H x W) for HSI patches
HSI_WAVELENGTHS  = (400, 1000)  # nm range (approximate)

# HSI regression targets from train.csv
HSI_TARGETS = ["GrainWeight", "Gsw", "PhiPS2"]

# ─────────────────────────── RGB Settings ───────────────────────────
RGB_IMG_SIZE  = 224    # EfficientNetV2-S input
RGB_MEAN      = (0.485, 0.456, 0.406)   # ImageNet stats
RGB_STD       = (0.229, 0.224, 0.225)

# Train / val / test split ratios
SPLIT_TRAIN = 0.70
SPLIT_VAL   = 0.15
SPLIT_TEST  = 0.15

# ─────────────────────────── Training HPs ───────────────────────────
BATCH_SIZE      = 32
NUM_WORKERS     = 2        # was 4 — reduces RAM usage & CPU temp
EPOCHS_RGB      = 30
EPOCHS_HSI      = 50
LR_RGB          = 3e-5    # was 1e-4 — lower LR for pretrained backbone
LR_HSI          = 5e-5
WEIGHT_DECAY    = 1e-4
SCHEDULER       = "cosine"
WARMUP_EPOCHS   = 3
GRAD_CLIP       = 1.0
MIXED_PRECISION = True

# ─────────────────────────── Model Names ────────────────────────────
RGB_MODEL_NAME  = "efficientnetv2_rw_s.ra2_in1k"   # timm 1.0.9 pretrained tag
HSI_MODEL_NAME  = "3dcnn_swin"
SWIN_MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in1k"  # timm 1.0.9 pretrained tag

# ─────────────────────────── Misc ───────────────────────────────────
SEED            = 42
DEVICE          = "cuda"     # overridden at runtime if CUDA unavailable
