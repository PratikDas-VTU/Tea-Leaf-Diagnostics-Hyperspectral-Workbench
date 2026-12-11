"""
evaluate.py — Tea Leaf HSI Project
=====================================
Post-training evaluation:
  - RGB model  : confusion matrix, per-class F1, accuracy, Grad-CAM heatmaps
  - HSI model  : MAE / RMSE / R² per biochemical target

Usage:
    python src/evaluate.py --mode rgb --ckpt models/checkpoints/rgb_best.pth
    python src/evaluate.py --mode hsi --ckpt models/checkpoints/hsi_best.pth
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

import config as C
from src.dataset import build_rgb_loaders, build_hsi_loaders, TeaRGBDataset
from src.model   import build_rgb_model, build_hsi_model


# ──────────────────────────────────────────────────────────────────────────────
# RGB Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_rgb(ckpt_path: str):
    print("\n" + "="*60)
    print("  EVALUATING RGB MODEL")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_rgb_model(pretrained=False, device=str(device))

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Loaded: {ckpt_path}")

    _, _, test_loader, _ = build_rgb_loaders(
        batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Evaluating"):
            imgs = imgs.to(device)
            logits = model(imgs)
            preds  = logits.argmax(dim=1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    preds_np  = torch.cat(all_preds).numpy()
    labels_np = torch.cat(all_labels).numpy()

    # Metrics
    from sklearn.metrics import (classification_report, confusion_matrix,
                                  accuracy_score, f1_score)

    acc    = accuracy_score(labels_np, preds_np) * 100
    f1_mac = f1_score(labels_np, preds_np, average="macro") * 100
    f1_wt  = f1_score(labels_np, preds_np, average="weighted") * 100

    print(f"\n  Overall Accuracy     : {acc:.2f}%")
    print(f"  Macro F1             : {f1_mac:.2f}%")
    print(f"  Weighted F1          : {f1_wt:.2f}%")

    present_labels = sorted(np.unique(np.concatenate([labels_np, preds_np])))
    target_names   = [C.DISEASE_CLASSES[i] for i in present_labels]
    print("\n" + classification_report(
        labels_np, preds_np, labels=present_labels,
        target_names=target_names, digits=3))

    # Confusion matrix plot
    cm = confusion_matrix(labels_np, preds_np, labels=present_labels)
    _plot_confusion_matrix(cm, target_names)

    return acc, f1_mac


def _plot_confusion_matrix(cm: np.ndarray, class_names: list):
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=class_names,
           yticklabels=class_names,
           xlabel="Predicted",
           ylabel="True",
           title="Confusion Matrix — RGB Tea Disease Classifier")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)

    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=7)

    fig.tight_layout()
    out = C.LOGS_DIR / "rgb_confusion_matrix.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved → {out}")


# ──────────────────────────────────────────────────────────────────────────────
# Grad-CAM for RGB model
# ──────────────────────────────────────────────────────────────────────────────

def generate_gradcam(ckpt_path: str, num_samples: int = 8):
    """Generate Grad-CAM heatmaps on random test images."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_rgb_model(pretrained=False, device=str(device))
    ckpt   = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_ds = TeaRGBDataset(C.ANNOTATIONS / "rgb_test.csv", split="test")

    cam = GradCAM(model=model, target_layers=[model.get_cam_layer()])

    fig, axes = plt.subplots(2, num_samples // 2, figsize=(4 * num_samples // 2, 8))
    axes = axes.flatten()

    import random
    indices = random.sample(range(len(test_ds)), min(num_samples, len(test_ds)))

    for ax_idx, ds_idx in enumerate(indices):
        img_tensor, label = test_ds[ds_idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)

        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]

        # Denormalise for display
        mean = np.array(C.RGB_MEAN)
        std  = np.array(C.RGB_STD)
        rgb  = img_tensor.permute(1, 2, 0).numpy()
        rgb  = (rgb * std + mean).clip(0, 1).astype(np.float32)

        cam_img = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)

        pred_label   = model(input_tensor).argmax(1).item()
        true_cls     = C.DISEASE_CLASSES[label.item()]
        pred_cls     = C.DISEASE_CLASSES[pred_label]
        colour       = "green" if label.item() == pred_label else "red"

        axes[ax_idx].imshow(cam_img)
        axes[ax_idx].set_title(f"True: {true_cls}\nPred: {pred_cls}",
                               color=colour, fontsize=7)
        axes[ax_idx].axis("off")

    fig.suptitle("Grad-CAM Heatmaps — Tea Disease Detection", fontsize=12)
    fig.tight_layout()
    out = C.LOGS_DIR / "rgb_gradcam.png"
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    print(f"  Grad-CAM saved → {out}")


# ──────────────────────────────────────────────────────────────────────────────
# HSI Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_hsi(ckpt_path: str):
    print("\n" + "="*60)
    print("  EVALUATING HSI MODEL")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_hsi_model(pretrained=False, with_cls=False, device=str(device))

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  Loaded: {ckpt_path}")

    _, _, test_loader = build_hsi_loaders(batch_size=16, num_workers=C.NUM_WORKERS)

    all_preds, all_tgts = [], []
    with torch.no_grad():
        for cubes, targets in tqdm(test_loader, desc="Evaluating"):
            cubes = cubes.to(device)
            reg_out, _ = model(cubes)
            all_preds.append(reg_out.cpu())
            all_tgts.append(targets)

    preds_np = torch.cat(all_preds).numpy()
    tgts_np  = torch.cat(all_tgts).numpy()

    print(f"\n  {'Target':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print("  " + "-" * 46)
    for i, t in enumerate(C.HSI_TARGETS):
        p, g    = preds_np[:, i], tgts_np[:, i]
        mae     = np.abs(p - g).mean()
        rmse    = np.sqrt(((p - g) ** 2).mean())
        ss_res  = ((g - p) ** 2).sum()
        ss_tot  = ((g - g.mean()) ** 2).sum()
        r2      = 1 - ss_res / (ss_tot + 1e-8)
        print(f"  {t:<20} {mae:>8.4f} {rmse:>8.4f} {r2:>8.4f}")

    # Scatter plots
    fig, axes = plt.subplots(1, len(C.HSI_TARGETS),
                              figsize=(5 * len(C.HSI_TARGETS), 4))
    for i, (t, ax) in enumerate(zip(C.HSI_TARGETS, axes)):
        p, g = preds_np[:, i], tgts_np[:, i]
        ax.scatter(g, p, alpha=0.4, s=10)
        lims = [min(g.min(), p.min()), max(g.max(), p.max())]
        ax.plot(lims, lims, "r--", lw=1)
        ax.set_xlabel(f"True {t}")
        ax.set_ylabel(f"Pred {t}")
        ss_res = ((g - p)**2).sum()
        ss_tot = ((g - g.mean())**2).sum()
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        ax.set_title(f"R² = {r2:.4f}")

    fig.suptitle("HSI Model — Biochemical Target Predictions", fontsize=11)
    fig.tight_layout()
    out = C.LOGS_DIR / "hsi_scatter.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    print(f"\n  Scatter plots saved → {out}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate Tea Leaf Models")
    parser.add_argument("--mode",    choices=["rgb", "hsi"], required=True)
    parser.add_argument("--ckpt",    type=str, required=True)
    parser.add_argument("--gradcam", action="store_true",
                        help="Generate Grad-CAM heatmaps (RGB mode only)")
    args = parser.parse_args()

    if args.mode == "rgb":
        evaluate_rgb(args.ckpt)
        if args.gradcam:
            generate_gradcam(args.ckpt)
    else:
        evaluate_hsi(args.ckpt)


if __name__ == "__main__":
    main()
