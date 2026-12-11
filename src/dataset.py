"""
dataset.py — PyTorch Dataset classes
======================================
  TeaRGBDataset   — loads JPG/PNG images + disease label
  TeaHSIDataset   — loads preprocessed .npy PCA cubes + regression targets

Both accept an albumentations transform pipeline.

Usage example:
    from src.dataset import TeaRGBDataset, TeaHSIDataset, get_rgb_transforms, get_hsi_transforms
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Callable

import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

import config as C


# ──────────────────────────────────────────────────────────────────────────────
# Albumentations transform factories
# ──────────────────────────────────────────────────────────────────────────────

def get_rgb_transforms(split: str = "train") -> A.Compose:
    """
    Returns albumentations pipeline for RGB images.
    split: 'train' | 'val' | 'test'
    """
    size = C.RGB_IMG_SIZE
    mean = C.RGB_MEAN
    std  = C.RGB_STD

    if split == "train":
        return A.Compose([
            A.RandomResizedCrop(size=(size, size), scale=(0.7, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                               rotate_limit=15, p=0.4),
            A.OneOf([
                A.ColorJitter(brightness=0.3, contrast=0.3,
                              saturation=0.3, hue=0.1, p=1.0),
                A.HueSaturationValue(hue_shift_limit=20,
                                     sat_shift_limit=30,
                                     val_shift_limit=20, p=1.0),
            ], p=0.5),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=size, width=size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


class _HSITrainTransform:
    """Picklable train-time augmentation for HSI cubes (Python 3.14 spawn-safe)."""
    def __call__(self, cube: np.ndarray) -> torch.Tensor:
        # cube: (H, W, PCA_COMPS) float32
        if np.random.rand() < 0.5:
            cube = np.flip(cube, axis=1).copy()
        if np.random.rand() < 0.3:
            cube = np.flip(cube, axis=0).copy()
        cube = cube + np.random.normal(0, 0.01, cube.shape).astype(np.float32)
        return torch.from_numpy(cube.transpose(2, 0, 1))


class _HSIValTransform:
    """Picklable val/test transform for HSI cubes (Python 3.14 spawn-safe)."""
    def __call__(self, cube: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(cube.transpose(2, 0, 1))


def get_hsi_transforms(split: str = "train") -> Callable:
    """
    Returns a callable transform for HSI cubes (numpy float32 arrays).
    HSI cubes are already PCA-compressed and z-scored from preprocess.py.
    Uses top-level callable classes so they are picklable under Python 3.14
    multiprocessing spawn (Windows default).
    """
    return _HSITrainTransform() if split == "train" else _HSIValTransform()


# ──────────────────────────────────────────────────────────────────────────────
# TeaRGBDataset
# ──────────────────────────────────────────────────────────────────────────────

class TeaRGBDataset(Dataset):
    """
    Loads RGB tea leaf images from a CSV produced by preprocess.py.

    CSV columns expected: path, label_id, label_name

    Args:
        csv_path  : path to rgb_train.csv / rgb_val.csv / rgb_test.csv
        split     : 'train' | 'val' | 'test'  (controls augmentation)
        transform : optional albumentations Compose (overrides default)
    """

    def __init__(self,
                 csv_path: str | Path,
                 split:    str = "train",
                 transform: Optional[A.Compose] = None):
        self.df        = pd.read_csv(csv_path)
        self.split     = split
        self.transform = transform if transform is not None else get_rgb_transforms(split)
        self.classes   = C.DISEASE_CLASSES

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        path  = C.resolve_data_path(row["path"])
        label = int(row["label_id"])

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            # Return blank tensor if image is corrupted
            img = np.zeros((C.RGB_IMG_SIZE, C.RGB_IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(image=img)["image"]  # → (3, H, W) tensor

        return img, torch.tensor(label, dtype=torch.long)

    def class_weights(self) -> torch.Tensor:
        """
        Compute class weights using SQUARE ROOT of inverse frequency.
        Much softer than linear inverse — prevents rare classes from
        dominating loss when imbalance ratio is > 100x.
        Max weight is capped at 5x the minimum weight.
        """
        counts = self.df["label_id"].value_counts().sort_index()
        # sqrt dampens extreme imbalance (140x → ~12x)
        weights = 1.0 / np.sqrt(counts.values.astype(np.float32))
        # cap: no class gets more than 5x the weight of the most common class
        min_w   = weights.min()
        weights = np.minimum(weights, min_w * 5.0)
        # normalise so mean weight == 1
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────────────────────────────────────────
# TeaHSIDataset
# ──────────────────────────────────────────────────────────────────────────────

class TeaHSIDataset(Dataset):
    """
    Loads preprocessed HSI .npy cubes (PCA-compressed) from a CSV
    produced by preprocess.py.

    CSV columns expected: image_id, npy_path, GrainWeight, Gsw, PhiPS2

    Args:
        csv_path  : path to hsi_train.csv / hsi_val.csv / hsi_test.csv
        split     : 'train' | 'val' | 'test'
        targets   : list of regression target column names
        transform : optional callable(ndarray) → Tensor
    """

    def __init__(self,
                 csv_path: str | Path,
                 split:    str = "train",
                 targets:  list[str] = None,
                 transform: Optional[Callable] = None):
        self.df        = pd.read_csv(csv_path)
        self.split     = split
        self.targets   = targets if targets is not None else C.HSI_TARGETS
        self.transform = transform if transform is not None else get_hsi_transforms(split)

        # Normalise regression targets (z-score) so all targets ~N(0,1)
        self.target_means = {t: self.df[t].mean() for t in self.targets
                             if t in self.df.columns}
        self.target_stds  = {t: (self.df[t].std() + 1e-8) for t in self.targets
                             if t in self.df.columns}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row  = self.df.iloc[idx]
        path = C.resolve_data_path(row["npy_path"])

        cube = np.load(str(path)).astype(np.float32)   # (H, W, PCA_COMPS)

        if self.transform:
            cube = self.transform(cube)                 # → (PCA_COMPS, H, W) tensor

        # Build regression target tensor
        target_vals = []
        for t in self.targets:
            if t in self.df.columns:
                val = (float(row[t]) - self.target_means[t]) / self.target_stds[t]
            else:
                val = 0.0
            target_vals.append(val)
        targets = torch.tensor(target_vals, dtype=torch.float32)

        return cube, targets

    def denormalise_targets(self, preds: torch.Tensor) -> dict:
        """Convert normalised model outputs back to original scale."""
        result = {}
        for i, t in enumerate(self.targets):
            result[t] = preds[:, i] * self.target_stds[t] + self.target_means[t]
        return result


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ──────────────────────────────────────────────────────────────────────────────

def build_rgb_loaders(batch_size: int = C.BATCH_SIZE,
                      num_workers: int = C.NUM_WORKERS):
    """Returns (train_loader, val_loader, test_loader, class_weights)."""
    train_ds = TeaRGBDataset(C.ANNOTATIONS / "rgb_train.csv", split="train")
    val_ds   = TeaRGBDataset(C.ANNOTATIONS / "rgb_val.csv",   split="val")
    test_ds  = TeaRGBDataset(C.ANNOTATIONS / "rgb_test.csv",  split="test")

    cw = train_ds.class_weights()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    return train_loader, val_loader, test_loader, cw


def build_hsi_loaders(batch_size: int = 16,
                      num_workers: int = C.NUM_WORKERS):
    """Returns (train_loader, val_loader, test_loader)."""
    train_ds = TeaHSIDataset(C.ANNOTATIONS / "hsi_train.csv", split="train")
    val_ds   = TeaHSIDataset(C.ANNOTATIONS / "hsi_val.csv",   split="val")
    test_ds  = TeaHSIDataset(C.ANNOTATIONS / "hsi_test.csv",  split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))
    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing TeaRGBDataset …")
    ds = TeaRGBDataset(C.ANNOTATIONS / "rgb_train.csv", split="train")
    img, lbl = ds[0]
    print(f"  Image tensor : {img.shape}  dtype={img.dtype}")
    print(f"  Label        : {lbl.item()} = {C.DISEASE_CLASSES[lbl.item()]}")
    cw = ds.class_weights()
    print(f"  Class weights: {cw.numpy().round(3)}")

    print("\nTesting TeaHSIDataset …")
    hsi_ds = TeaHSIDataset(C.ANNOTATIONS / "hsi_train.csv", split="train")
    cube, tgt = hsi_ds[0]
    print(f"  Cube tensor  : {cube.shape}  dtype={cube.dtype}")
    print(f"  Targets      : {tgt.numpy().round(4)}")
    print("\n✅ Dataset classes OK")
