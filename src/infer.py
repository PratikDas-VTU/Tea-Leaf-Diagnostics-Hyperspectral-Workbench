"""
infer.py — Tea Leaf HSI Project
==================================
Single-image inference for both models.
Outputs: predicted class + confidence (RGB) / biochemical values (HSI)
         + Grad-CAM heatmap saved to disk.

Usage:
    python src/infer.py --mode rgb --image path/to/leaf.jpg
    python src/infer.py --mode hsi --image path/to/cube.npy
    python src/infer.py --mode rgb --image path/to/leaf.jpg --gradcam
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import config as C
from src.model import build_rgb_model, build_hsi_model
from src.dataset import get_rgb_transforms, get_hsi_transforms


# ──────────────────────────────────────────────────────────────────────────────
# RGB Inference
# ──────────────────────────────────────────────────────────────────────────────

def infer_rgb(image_path: str,
              ckpt_path:  str = None,
              gradcam:    bool = False) -> dict:
    """
    Run disease classification on a single RGB image.

    Returns dict with keys:
        predicted_class, confidence, all_probs, gradcam_path (if requested)
    """
    ckpt_path = ckpt_path or str(C.resolve_checkpoint("rgb_best"))
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_rgb_model(pretrained=False, device=str(device))
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Preprocess image
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_rgb   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    transform = get_rgb_transforms("test")
    tensor    = transform(image=img_rgb)["image"].unsqueeze(0).to(device)  # (1,3,224,224)

    # Forward pass
    with torch.no_grad():
        logits = model(tensor)                          # (1, num_classes)
        probs  = F.softmax(logits, dim=1)[0].cpu()

    pred_idx   = probs.argmax().item()
    pred_class = C.DISEASE_CLASSES[pred_idx]
    confidence = probs[pred_idx].item() * 100

    result = {
        "predicted_class": pred_class,
        "confidence":      confidence,
        "all_probs":       {C.DISEASE_CLASSES[i]: round(probs[i].item() * 100, 2)
                            for i in range(len(C.DISEASE_CLASSES))},
        "gradcam_path":    None,
    }

    # Grad-CAM
    if gradcam:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image

        cam            = GradCAM(model=model, target_layers=[model.get_cam_layer()])
        grayscale_cam  = cam(input_tensor=tensor, targets=None)[0]

        # Denormalise for overlay
        mean = np.array(C.RGB_MEAN)
        std  = np.array(C.RGB_STD)
        rgb_disp = transform(image=img_rgb)["image"].permute(1, 2, 0).numpy()
        rgb_disp = (rgb_disp * std + mean).clip(0, 1).astype(np.float32)
        cam_img  = show_cam_on_image(rgb_disp, grayscale_cam, use_rgb=True)

        # Side-by-side plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.imshow(img_rgb)
        ax1.set_title("Original")
        ax1.axis("off")
        ax2.imshow(cam_img)
        ax2.set_title(f"Grad-CAM\n{pred_class} ({confidence:.1f}%)")
        ax2.axis("off")

        # Probability bar chart
        fig2, ax3 = plt.subplots(figsize=(8, 4))
        sorted_probs = sorted(result["all_probs"].items(),
                              key=lambda x: x[1], reverse=True)
        names  = [x[0] for x in sorted_probs]
        values = [x[1] for x in sorted_probs]
        bars   = ax3.barh(names, values, color="steelblue")
        bars[0].set_color("tomato")  # highlight top prediction
        ax3.set_xlabel("Confidence (%)")
        ax3.set_title("Disease Probability")
        ax3.set_xlim(0, 100)
        fig2.tight_layout()

        out_dir  = C.LOGS_DIR / "infer"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem     = Path(image_path).stem
        cam_path = out_dir / f"{stem}_gradcam.png"
        bar_path = out_dir / f"{stem}_probs.png"
        fig.savefig(str(cam_path), dpi=150, bbox_inches="tight")
        fig2.savefig(str(bar_path), dpi=150, bbox_inches="tight")
        plt.close("all")

        result["gradcam_path"] = str(cam_path)
        result["probs_path"]   = str(bar_path)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# HSI Inference
# ──────────────────────────────────────────────────────────────────────────────

def infer_hsi(npy_path:  str,
              ckpt_path: str = None) -> dict:
    """
    Run biochemical regression on a single preprocessed HSI .npy cube.

    Returns dict with keys: GrainWeight, Gsw, PhiPS2 (original scale)
    """
    ckpt_path = ckpt_path or str(C.resolve_checkpoint("hsi_best"))
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_hsi_model(pretrained=False, with_cls=False, device=str(device))
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    cube       = np.load(str(npy_path)).astype(np.float32)   # (H, W, PCA)
    transform  = get_hsi_transforms("test")
    tensor     = transform(cube).unsqueeze(0).to(device)      # (1, PCA, H, W)

    with torch.no_grad():
        reg_out, _ = model(tensor)   # (1, num_targets)

    preds = reg_out[0].cpu().numpy()

    # Note: values here are in z-score space. For original scale we'd need
    # the dataset's target_means and target_stds.
    # Load them from hsi_train.csv on the fly:
    import pandas as pd
    df = pd.read_csv(C.ANNOTATIONS / "hsi_train.csv")

    result = {}
    for i, t in enumerate(C.HSI_TARGETS):
        if t in df.columns:
            mean = df[t].mean()
            std  = df[t].std() + 1e-8
            result[t] = float(preds[i] * std + mean)
        else:
            result[t] = float(preds[i])

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Spectral signature plot (for a raw TIFF)
# ──────────────────────────────────────────────────────────────────────────────

def plot_spectral_signature(tiff_path: str, out_path: str = None):
    """
    Plot the mean spectral signature of a hyperspectral TIFF file.
    Useful for visualising which wavelengths are most discriminative.
    """
    import tifffile

    img = tifffile.imread(str(tiff_path)).astype(np.float32)
    if img.ndim == 3 and img.shape[0] == C.HSI_BANDS:
        img = np.transpose(img, (1, 2, 0))   # → (H, W, B)

    mean_spectrum = img.reshape(-1, img.shape[-1]).mean(axis=0)
    wavelengths   = np.linspace(*C.HSI_WAVELENGTHS, num=img.shape[-1])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(wavelengths, mean_spectrum, lw=1.5, color="darkgreen")
    ax.fill_between(wavelengths, mean_spectrum, alpha=0.2, color="green")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title(f"Mean Spectral Signature — {Path(tiff_path).name}")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = out_path or str(C.LOGS_DIR / "infer" / f"{Path(tiff_path).stem}_spectrum.png")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Spectral signature saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Single-image inference")
    parser.add_argument("--mode",    choices=["rgb", "hsi", "spectrum"], required=True)
    parser.add_argument("--image",   type=str, required=True,
                        help="Path to RGB image (.jpg), HSI .npy cube, or TIFF")
    parser.add_argument("--ckpt",    type=str, default=None)
    parser.add_argument("--gradcam", action="store_true")
    args = parser.parse_args()

    if args.mode == "rgb":
        result = infer_rgb(args.image, ckpt_path=args.ckpt, gradcam=args.gradcam)
        print(f"\n  Predicted : {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print("\n  Top 5 probabilities:")
        top5 = sorted(result["all_probs"].items(), key=lambda x: x[1], reverse=True)[:5]
        for cls, prob in top5:
            bar = "█" * int(prob / 5)
            print(f"    {cls:<25} {prob:>5.1f}%  {bar}")
        if result.get("gradcam_path"):
            print(f"\n  Grad-CAM  : {result['gradcam_path']}")

    elif args.mode == "hsi":
        result = infer_hsi(args.image, ckpt_path=args.ckpt)
        print("\n  Biochemical Predictions:")
        for k, v in result.items():
            print(f"    {k:<20} {v:.4f}")

    elif args.mode == "spectrum":
        plot_spectral_signature(args.image)


if __name__ == "__main__":
    main()
