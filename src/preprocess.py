"""
preprocess.py — Tea Leaf HSI Project
=====================================
Runs TWO pipelines:
  1. RGB  — Crawls all 3 RGB datasets, maps folder names to canonical labels,
             builds train/val/test CSVs in data/annotations/
  2. HSI  — Loads HyperLeaf2024 TIFFs, applies PCA (204→30 bands),
             z-score normalises, saves .npy cubes to data/processed/hsi/

Usage:
    python src/preprocess.py           # runs both pipelines
    python src/preprocess.py --rgb     # RGB only
    python src/preprocess.py --hsi     # HSI only
"""

import sys, os, argparse, random, warnings
warnings.filterwarnings("ignore")

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import config as C

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = C.SEED):
    random.seed(seed)
    np.random.seed(seed)

def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def stratified_split(df: pd.DataFrame,
                     label_col: str = "label",
                     train_r: float = C.SPLIT_TRAIN,
                     val_r:   float = C.SPLIT_VAL,
                     seed:    int   = C.SEED):
    """Split a DataFrame into train/val/test with stratification."""
    from sklearn.model_selection import train_test_split

    train_rows, temp = train_test_split(
        df, test_size=(1 - train_r), stratify=df[label_col], random_state=seed)
    val_size = val_r / (val_r + C.SPLIT_TEST)
    val_rows, test_rows = train_test_split(
        temp, test_size=(1 - val_size), stratify=temp[label_col], random_state=seed)

    return train_rows.reset_index(drop=True), \
           val_rows.reset_index(drop=True), \
           test_rows.reset_index(drop=True)

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline 1 — RGB
# ──────────────────────────────────────────────────────────────────────────────

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def _crawl_dataset(root: Path, label_map: dict) -> list[dict]:
    """
    Walk `root` recursively. If a folder name is in label_map, every
    image directly inside it is assigned that label.
    Returns list of dicts: {path, label_name, label_id}
    """
    records = []
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name
        if name not in label_map:
            continue
        label_name = label_map[name]
        label_id   = C.DISEASE_TO_IDX[label_name]
        for img in folder.iterdir():
            if img.is_file() and img.suffix.lower() in VALID_EXTS:
                records.append({
                    "path":       str(img),
                    "label_name": label_name,
                    "label_id":   label_id,
                    "source":     root.parent.name,
                })
    return records


def run_rgb_pipeline():
    print("\n" + "="*60)
    print("  RGB PREPROCESSING PIPELINE")
    print("="*60)

    ensure_dirs(C.ANNOTATIONS)

    all_records = []

    # 1. assam_csd  ─ has "Healthy Leaves" + "Diseased Leaves/<class>" structure
    print(f"\n[1/3] Scanning ASSAM_CSD: {C.RGB_ASSAM}")
    assam_records = _crawl_dataset(C.RGB_ASSAM, C.FOLDER_TO_LABEL)
    print(f"      → {len(assam_records):,} images found")
    all_records.extend(assam_records)

    # 2. kaggle_tpdd (teaLeafBD)
    print(f"[2/3] Scanning KAGGLE_TPDD: {C.RGB_TPDD}")
    tpdd_records = _crawl_dataset(C.RGB_TPDD, C.FOLDER_TO_LABEL)
    print(f"      → {len(tpdd_records):,} images found")
    all_records.extend(tpdd_records)

    # 3. kaggle_tealeafnet (tea sickness dataset)
    print(f"[3/3] Scanning KAGGLE_TEALEAFNET: {C.RGB_SICK}")
    sick_records = _crawl_dataset(C.RGB_SICK, C.FOLDER_TO_LABEL)
    print(f"      → {len(sick_records):,} images found")
    all_records.extend(sick_records)

    df = pd.DataFrame(all_records)
    total = len(df)
    print(f"\nTotal RGB images collected: {total:,}")

    if total == 0:
        print("ERROR: No images found — check paths in config.py")
        return

    # Class distribution
    print("\nClass distribution:")
    dist = df.groupby("label_name").size().sort_values(ascending=False)
    for cls, cnt in dist.items():
        print(f"  {cls:<25} {cnt:>6,}")

    # Stratified split
    print("\nSplitting train / val / test …")
    train_df, val_df, test_df = stratified_split(df, label_col="label_id")
    print(f"  Train : {len(train_df):,}")
    print(f"  Val   : {len(val_df):,}")
    print(f"  Test  : {len(test_df):,}")

    # Save CSVs
    train_csv = C.ANNOTATIONS / "rgb_train.csv"
    val_csv   = C.ANNOTATIONS / "rgb_val.csv"
    test_csv  = C.ANNOTATIONS / "rgb_test.csv"
    full_csv  = C.ANNOTATIONS / "rgb_all.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv,     index=False)
    test_df.to_csv(test_csv,   index=False)
    df.to_csv(full_csv,        index=False)

    print(f"\nSaved CSVs to {C.ANNOTATIONS}:")
    print(f"  rgb_train.csv  ({len(train_df):,} rows)")
    print(f"  rgb_val.csv    ({len(val_df):,} rows)")
    print(f"  rgb_test.csv   ({len(test_df):,} rows)")
    print(f"  rgb_all.csv    ({total:,} rows)")

    # Save label map JSON for reference
    import json
    label_map_path = C.ANNOTATIONS / "label_map.json"
    with open(label_map_path, "w") as f:
        json.dump({"classes": C.DISEASE_CLASSES,
                   "disease_to_idx": C.DISEASE_TO_IDX}, f, indent=2)
    print(f"  label_map.json")

    print("\n✅ RGB pipeline complete!")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline 2 — HSI (HyperLeaf2024)
# ──────────────────────────────────────────────────────────────────────────────

def _load_tiff(path: Path) -> np.ndarray:
    """
    Load a hyperspectral TIFF.
    Returns array of shape (H, W, Bands) as float32.
    """
    import tifffile
    img = tifffile.imread(str(path))          # could be (B,H,W) or (H,W,B)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]           # single-band edge case
    if img.ndim == 3 and img.shape[0] == C.HSI_BANDS:
        img = np.transpose(img, (1, 2, 0))   # (B,H,W) → (H,W,B)
    return img.astype(np.float32)


def _spatial_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Resize spatial dims (H,W) keeping bands last."""
    import cv2
    H, W, B = img.shape
    if H == size and W == size:
        return img
    out = np.zeros((size, size, B), dtype=np.float32)
    for b in range(B):
        out[:, :, b] = cv2.resize(img[:, :, b], (size, size),
                                  interpolation=cv2.INTER_LINEAR)
    return out


def run_hsi_pipeline():
    print("\n" + "="*60)
    print("  HSI PREPROCESSING PIPELINE")
    print("="*60)

    hsi_out = C.PROCESSED / "hsi"
    ensure_dirs(hsi_out, C.ANNOTATIONS)

    # Load metadata CSV
    print(f"\nLoading {C.HSI_CSV.name} …")
    meta = pd.read_csv(C.HSI_CSV)
    # ImageId is zero-padded 5-digit string in CSV
    meta["ImageId"] = meta["ImageId"].apply(lambda x: f"{int(x):05d}")
    print(f"  {len(meta):,} entries in train.csv")
    print(f"  Columns: {list(meta.columns)}")

    # Validate that TIFF files exist
    tiff_files = {p.stem: p for p in C.HSI_DIR.glob("*.tiff")}
    tiff_files.update({p.stem: p for p in C.HSI_DIR.glob("*.tif")})
    print(f"  {len(tiff_files):,} TIFF files in {C.HSI_DIR.name}/")

    meta = meta[meta["ImageId"].isin(tiff_files)].reset_index(drop=True)
    print(f"  {len(meta):,} entries matched to TIFF files")

    if len(meta) == 0:
        print("ERROR: No TIFFs matched — check HSI_DIR in config.py")
        return

    # ── Step 1: Load all images and flatten for PCA ──────────────────
    print(f"\n[1/3] Loading TIFFs and resizing to {C.HSI_SPATIAL_SIZE}×{C.HSI_SPATIAL_SIZE} …")
    S = C.HSI_SPATIAL_SIZE
    n = len(meta)
    # We'll accumulate pixels for PCA fitting (sample pixels, not all)
    pixel_sample = []     # for fitting PCA — subsample to save RAM
    raw_cubes    = {}     # image_id → (S, S, Bands) array

    for _, row in tqdm(meta.iterrows(), total=n, desc="Loading HSI"):
        img_id = row["ImageId"]
        path   = tiff_files[img_id]
        try:
            cube = _load_tiff(path)
            cube = _spatial_resize(cube, S)      # (S, S, 204)
            raw_cubes[img_id] = cube
            # Sample every 8th pixel row for PCA fitting
            flat = cube[::4, ::4, :].reshape(-1, cube.shape[-1])  # (pixels, 204)
            pixel_sample.append(flat)
        except Exception as e:
            print(f"  WARN: Failed to load {path.name} — {e}")

    print(f"  Loaded {len(raw_cubes):,} cubes")

    # ── Step 2: Fit PCA on pixel samples ─────────────────────────────
    print(f"\n[2/3] Fitting PCA ({C.HSI_BANDS} → {C.HSI_PCA_COMPS} components) …")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import joblib

    pixel_array = np.vstack(pixel_sample)        # (N_pixels, 204)
    print(f"  Pixel sample shape: {pixel_array.shape}")

    # z-score per band before PCA
    print("  Z-score normalising pixel sample …")
    scaler = StandardScaler()
    pixel_array_scaled = scaler.fit_transform(pixel_array)

    print("  Running PCA …")
    pca = PCA(n_components=C.HSI_PCA_COMPS, whiten=False, random_state=C.SEED)
    pca.fit(pixel_array_scaled)
    var_explained = pca.explained_variance_ratio_.sum() * 100
    print(f"  Variance explained by {C.HSI_PCA_COMPS} PCs: {var_explained:.1f}%")

    # Save scaler + PCA models
    joblib.dump(scaler, hsi_out / "band_scaler.pkl")
    joblib.dump(pca,    hsi_out / "pca_model.pkl")
    print(f"  Saved band_scaler.pkl and pca_model.pkl to {hsi_out}")

    # ── Step 3: Transform each cube and save as .npy ─────────────────
    print(f"\n[3/3] Transforming & saving PCA cubes …")
    records = []
    for img_id, cube in tqdm(raw_cubes.items(), desc="Saving .npy"):
        flat        = cube.reshape(-1, C.HSI_BANDS)                 # (S*S, 204)
        flat_scaled = scaler.transform(flat)
        flat_pca    = pca.transform(flat_scaled)                     # (S*S, 30)
        pca_cube    = flat_pca.reshape(S, S, C.HSI_PCA_COMPS)       # (S, S, 30)

        out_path = hsi_out / f"{img_id}.npy"
        np.save(str(out_path), pca_cube.astype(np.float32))

        # Grab regression targets from metadata row
        row   = meta[meta["ImageId"] == img_id].iloc[0]
        rec   = {"image_id": img_id, "npy_path": str(out_path)}
        for t in C.HSI_TARGETS:
            rec[t] = row[t] if t in row else np.nan
        # Fertilizer & cultivar flags
        for col in ["Fertilizer", "Heerup", "Kvium", "Rembrandt", "Sheriff"]:
            if col in row:
                rec[col] = row[col]
        records.append(rec)

    hsi_df = pd.DataFrame(records)

    # Simple 70/15/15 split (no stratification — regression task)
    idx    = np.arange(len(hsi_df))
    np.random.shuffle(idx)
    n_tr   = int(len(idx) * C.SPLIT_TRAIN)
    n_vl   = int(len(idx) * C.SPLIT_VAL)
    hsi_train = hsi_df.iloc[idx[:n_tr]].reset_index(drop=True)
    hsi_val   = hsi_df.iloc[idx[n_tr:n_tr+n_vl]].reset_index(drop=True)
    hsi_test  = hsi_df.iloc[idx[n_tr+n_vl:]].reset_index(drop=True)

    hsi_train.to_csv(C.ANNOTATIONS / "hsi_train.csv", index=False)
    hsi_val.to_csv(  C.ANNOTATIONS / "hsi_val.csv",   index=False)
    hsi_test.to_csv( C.ANNOTATIONS / "hsi_test.csv",  index=False)

    print(f"\nSaved HSI CSVs to {C.ANNOTATIONS}:")
    print(f"  hsi_train.csv  ({len(hsi_train):,} rows)")
    print(f"  hsi_val.csv    ({len(hsi_val):,} rows)")
    print(f"  hsi_test.csv   ({len(hsi_test):,} rows)")
    print(f"\nSaved {len(raw_cubes):,} .npy cubes to {hsi_out}")
    print("\n✅ HSI pipeline complete!")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Tea Leaf HSI Preprocessing")
    parser.add_argument("--rgb", action="store_true", help="Run RGB pipeline only")
    parser.add_argument("--hsi", action="store_true", help="Run HSI pipeline only")
    args = parser.parse_args()

    set_seed()

    run_both = not args.rgb and not args.hsi

    if args.rgb or run_both:
        run_rgb_pipeline()

    if args.hsi or run_both:
        run_hsi_pipeline()

    print("\n" + "="*60)
    print("  ALL DONE")
    print("="*60)


if __name__ == "__main__":
    main()
