"""
app.py — Tea Leaf Disease Diagnostics & Hyperspectral Workbench (FastAPI Server)
"""

import sys
import os
import io
import time
import base64
import argparse
import warnings
import threading
import webbrowser
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import fastapi
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import config as C
from src.model import build_rgb_model, build_hsi_model
from src.dataset import get_rgb_transforms, get_hsi_transforms


# ──────────────────────────────────────────────────────────────────────────────
# Global Model & Reference Caches
# ──────────────────────────────────────────────────────────────────────────────

_rgb_model = None
_hsi_model = None
_hsi_stats = None
_hsi_samples = None
_model_lock = threading.Lock()

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
WEB_DIR  = C.BASE / "web"

_DISEASE_META = {
    "healthy": (
        "Healthy",
        "No visible foliar lesions or pest feeding damage detected.",
        "Maintain standard plucking intervals and routine field scouting."
    ),
    "blister_blight": (
        "High Severity",
        "Fungal infection (Exobasidium vexans) causing translucent blister-like spots on young shoots.",
        "Prune heavily infected shoots, reduce excess shade, and evaluate copper-based fungicide spray."
    ),
    "brown_blight": (
        "High Severity",
        "Fungal blight (Colletotrichum camelliae) forming irregular reddish-brown necrotic patches.",
        "Remove affected foliage, improve canopy air circulation, and avoid waterlogging stress."
    ),
    "leaf_red_rust": (
        "Medium Severity",
        "Algal rust spotting (Cephaleuros parasiticus) producing raised orange-red velvety lesions.",
        "Correct soil drainage and potash/nutrient balance; prune dense lower branches."
    ),
    "red_spider_mite": (
        "Medium Severity",
        "Mite infestation (Oligonychus coffeae) causing bronzing and stippling along the midrib.",
        "Inspect leaf undersides for mites/webbing; target dry-weather hotspots with approved acaricides."
    ),
    "tea_mosquito_bug": (
        "Medium Severity",
        "Sap-sucking puncture damage (Helopeltis) leaving dark brown necrotic rings on tender leaves.",
        "Monitor morning/evening flush feeding and synchronize plucking rounds to break egg cycles."
    ),
    "gray_blight": (
        "High Severity",
        "Fungal blight (Pestalotiopsis theae) showing concentric gray-brown lesions with dark margins.",
        "Sanitize pruning tools, remove severely blighted leaves, and check for mechanical or sun-scorch injury."
    ),
    "algal_leaf_spot": (
        "Low-Medium",
        "Superficial algal colonization forming grayish-green to rust-colored circular crusts.",
        "Typically secondary to weak bush vigor; improve drainage, shade regulation, and nutrition."
    ),
    "anthracnose": (
        "High Severity",
        "Fungal lesioning characterized by sunken dark necrotic areas along leaf margins and tips.",
        "Remove infected twigs during skiffing/pruning and minimize prolonged leaf wetness."
    ),
    "bird_eye_spot": (
        "Low-Medium",
        "Fungal leaf spot (Cercospora theae) with pale gray centers bordered by dark brown rings.",
        "Inspect nursery and young tea sections; avoid overhead irrigation late in the day."
    ),
    "white_spot": (
        "Low-Medium",
        "Discrete bleached white necrotic spots indicative of localized foliar stress or infection.",
        "Assess localized sun scorch, chemical drift, or early fungal spotting across adjacent bushes."
    ),
    "green_mirid_bug": (
        "Medium Severity",
        "Mirid feeding punctures on young flush causing leaf curling and brown necrotic speckles.",
        "Scout young buds for nymphs and manage weed hosts along section borders."
    ),
    "helopeltis": (
        "Medium Severity",
        "Helopeltis feeding injury producing angular water-soaked lesions that darken rapidly.",
        "Intensify plucking of damaged flush and inspect shaded, humid pockets in the section."
    ),
}

_HSI_META = {
    "GrainWeight": ("Biomass / Grain Weight",    "mg",            "Dry biomass accumulation proxy"),
    "Gsw":         ("Stomatal Conductance",      "mol m^-2 s^-1", "Leaf gas exchange & transpiration rate"),
    "PhiPS2":      ("Photosystem II Efficiency", "dimensionless", "Photochemical quantum yield of PSII"),
}


def _load_rgb_model():
    global _rgb_model
    if _rgb_model is not None:
        return _rgb_model
    with _model_lock:
        if _rgb_model is not None:
            return _rgb_model
        ckpt_path = C.resolve_checkpoint("rgb_best")
        if not ckpt_path.exists():
            return None
        model = build_rgb_model(pretrained=False, device=str(DEVICE))
        ckpt  = torch.load(str(ckpt_path), map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        model.eval()
        _rgb_model = model
    return _rgb_model


def _load_hsi_model():
    global _hsi_model
    if _hsi_model is not None:
        return _hsi_model
    with _model_lock:
        if _hsi_model is not None:
            return _hsi_model
        ckpt_path = C.resolve_checkpoint("hsi_best")
        if not ckpt_path.exists():
            return None
        model = build_hsi_model(pretrained=False, with_cls=False, device=str(DEVICE))
        ckpt  = torch.load(str(ckpt_path), map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        model.eval()
        _hsi_model = model
    return _hsi_model


def _get_hsi_stats() -> dict:
    global _hsi_stats
    if _hsi_stats is not None:
        return _hsi_stats
    stats = {}
    csv_path = C.ANNOTATIONS / "hsi_train.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        for t in C.HSI_TARGETS:
            if t in df.columns:
                col = df[t].dropna()
                stats[t] = {
                    "min":  float(col.min()),
                    "mean": float(col.mean()),
                    "std":  float(col.std() + 1e-8),
                    "max":  float(col.max()),
                }
    _hsi_stats = stats
    return _hsi_stats


def _get_hsi_samples(limit: int = 25) -> dict:
    global _hsi_samples
    if _hsi_samples is not None:
        return _hsi_samples
    samples = {}
    csv_path = C.ANNOTATIONS / "hsi_test.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path).head(limit)
        for _, row in df.iterrows():
            img_id = f"{int(row['image_id']):05d}"
            npy_p  = C.resolve_data_path(row["npy_path"])
            if npy_p.exists():
                samples[img_id] = {
                    "id":       img_id,
                    "label":    f"Sample {img_id}",
                    "npy_path": str(npy_p),
                    "targets": {
                        t: float(row[t]) for t in C.HSI_TARGETS
                        if t in row and pd.notna(row[t])
                    },
                }
    _hsi_samples = samples
    return _hsi_samples


def _rgb_to_data_url(rgb_img: np.ndarray, ext: str = ".jpg", quality: int = 92) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError("Failed to encode image.")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    b64  = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _resize_for_display(image: np.ndarray, max_dim: int = 640) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        return cv2.resize(
            image, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI App & Routes
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="Tea Leaf Diagnostics & Hyperspectral Workbench")
BOOT_VERSION = str(int(time.time()))


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace("/static/styles.css", f"/static/styles.css?v={BOOT_VERSION}")
    html = html.replace("/static/app.js", f"/static/app.js?v={BOOT_VERSION}")
    return HTMLResponse(content=html)


@app.get("/api/diagnostics")
def get_diagnostics():
    rgb_ckpt = C.resolve_checkpoint("rgb_best")
    hsi_ckpt = C.resolve_checkpoint("hsi_best")
    rgb_ok   = rgb_ckpt.exists()
    hsi_ok   = hsi_ckpt.exists()

    rgb_summary = "Checkpoint not found"
    rgb_val_acc = None
    hsi_summary = "Checkpoint not found"

    if rgb_ok:
        try:
            d = torch.load(str(rgb_ckpt), map_location="cpu")
            val_acc     = f"{d.get('val_acc', 0.0):.2f}%"
            rgb_val_acc = val_acc
            rgb_summary = f"Epoch {d.get('epoch', '--')} · Val Acc {val_acc}"
        except Exception:
            rgb_summary = "Checkpoint present"

    if hsi_ok:
        try:
            d = torch.load(str(hsi_ckpt), map_location="cpu")
            hsi_summary = (
                f"Epoch {d.get('epoch', '--')} · "
                f"Val Loss {d.get('val_loss', 0.0):.4f} · R2 {d.get('r2', 0.0):.4f}"
            )
        except Exception:
            hsi_summary = "Checkpoint present"

    return {
        "rgb_ready":       rgb_ok,
        "hsi_ready":       hsi_ok,
        "rgb_val_acc":     rgb_val_acc,
        "rgb_ckpt_summary": rgb_summary,
        "hsi_ckpt_summary": hsi_summary,
        "rgb_ckpt_path":   str(rgb_ckpt),
        "hsi_ckpt_path":   str(hsi_ckpt),
        "cuda_available":  torch.cuda.is_available(),
        "gpu_name":        GPU_NAME,
        "torch_version":   torch.__version__,
        "fastapi_version": fastapi.__version__,
    }


@app.get("/api/samples")
def list_samples():
    test_dir = C.BASE / "data" / "test_images"
    exts     = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files    = sorted(
        [p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )
    return {
        "samples": [
            {"name": p.name, "url": f"/api/sample-image/{p.name}"}
            for p in files
        ]
    }


@app.get("/api/sample-image/{filename}")
def get_sample_image(filename: str):
    test_dir = (C.BASE / "data" / "test_images").resolve()
    target   = (test_dir / filename).resolve()
    if target.parent != test_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(str(target))


@app.get("/api/hsi-samples")
def list_hsi_samples():
    samples = _get_hsi_samples()
    return {
        "samples": [
            {"id": v["id"], "label": v["label"]}
            for v in samples.values()
        ]
    }


@app.post("/api/classify")
async def classify_endpoint(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
):
    model = _load_rgb_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"RGB model checkpoint not found at {C.resolve_checkpoint('rgb_best')}",
        )

    if file is not None:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Unsupported or corrupted image file.")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif sample_name:
        test_dir = (C.BASE / "data" / "test_images").resolve()
        target   = (test_dir / sample_name).resolve()
        if target.parent != test_dir or not target.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found.")
        bgr = cv2.imread(str(target), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Could not read sample image.")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_name.")

    t0             = time.perf_counter()
    orig_h, orig_w = image.shape[:2]
    transform      = get_rgb_transforms("test")
    tensor         = transform(image=image)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx   = int(probs.argmax())
    pred_class = C.DISEASE_CLASSES[pred_idx]
    confidence = float(probs[pred_idx] * 100.0)
    sorted_idx = np.argsort(probs)[::-1]

    # Grad-CAM spatial attribution + pure colormap layer for instant client-side opacity
    from pytorch_grad_cam import GradCAM
    with GradCAM(model=model, target_layers=[model.get_cam_layer()]) as cam:
        grayscale_cam = cam(input_tensor=tensor, targets=None)[0]

    disp_orig = _resize_for_display(image, max_dim=640)
    dh, dw    = disp_orig.shape[:2]
    cam_up    = cv2.resize(grayscale_cam, (dw, dh), interpolation=cv2.INTER_CUBIC)
    cam_up    = np.clip(cam_up, 0.0, 1.0)
    heat_bgr  = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb  = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sev, note, action = _DISEASE_META.get(pred_class, ("Unknown", "", ""))

    return JSONResponse({
        "scan_id":         int(time.time() * 1000),
        "predicted_class": pred_class,
        "predicted_label": pred_class.replace("_", " ").title(),
        "confidence":      round(confidence, 2),
        "severity":        sev,
        "pathology_note":  note,
        "management_note": action,
        "latency_ms":      round(elapsed_ms, 1),
        "orig_w":          orig_w,
        "orig_h":          orig_h,
        "probabilities": [
            {
                "class": C.DISEASE_CLASSES[int(i)],
                "label": C.DISEASE_CLASSES[int(i)].replace("_", " ").title(),
                "prob":  round(float(probs[int(i)] * 100.0), 2),
            }
            for i in sorted_idx
        ],
        "original_b64": _rgb_to_data_url(disp_orig, ".jpg", quality=92),
        "heatmap_b64":  _rgb_to_data_url(heat_rgb, ".png"),
    })


@app.post("/api/hsi")
async def analyse_hsi_endpoint(
    npy_file: Optional[UploadFile] = File(None),
    tiff_file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
):
    samples      = _get_hsi_samples()
    ground_truth = None
    cube         = None
    source_label = ""

    if npy_file is not None:
        raw          = await npy_file.read()
        cube         = np.load(io.BytesIO(raw)).astype(np.float32)
        source_label = npy_file.filename or "Uploaded .npy cube"
    elif sample_id and sample_id in samples:
        info         = samples[sample_id]
        cube         = np.load(info["npy_path"]).astype(np.float32)
        ground_truth = info.get("targets")
        source_label = info["label"]

    predictions = []
    spectrum    = None
    elapsed_ms  = 0.0

    if cube is not None:
        model = _load_hsi_model()
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="HSI model checkpoint not found. Run: python src/train.py --mode hsi",
            )
        t0        = time.perf_counter()
        transform = get_hsi_transforms("test")
        tensor    = transform(cube).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            reg_out, _ = model(tensor)

        preds      = reg_out[0].cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats      = _get_hsi_stats()

        for i, t in enumerate(C.HSI_TARGETS):
            st    = stats.get(t, {})
            mean  = st.get("mean", 0.0)
            std   = st.get("std", 1.0)
            val   = float(preds[i] * std + mean)
            label, unit, desc = _HSI_META.get(t, (t, "", ""))
            predictions.append({
                "key":         t,
                "label":       label,
                "unit":        unit,
                "description": desc,
                "value":       round(val, 4),
                "min":         st.get("min", 0.0),
                "mean":        mean,
                "max":         st.get("max", 0.0),
                "actual":      ground_truth.get(t) if ground_truth else None,
            })

        mean_pca   = cube.reshape(-1, cube.shape[-1]).mean(axis=0)
        components = np.arange(1, len(mean_pca) + 1)
        spectrum   = {
            "title":   "Spectral Signature — 30-Band PCA Component Profile",
            "x_label": "PCA Component",
            "y_label": "Mean Activation",
            "x":       components.tolist(),
            "y":       [round(float(v), 5) for v in mean_pca],
        }

    if tiff_file is not None:
        try:
            import tifffile
            raw = await tiff_file.read()
            img = tifffile.imread(io.BytesIO(raw)).astype(np.float32)
            if img.ndim == 3 and img.shape[0] == C.HSI_BANDS:
                img = np.transpose(img, (1, 2, 0))
            mean_spec   = img.reshape(-1, img.shape[-1]).mean(axis=0)
            wavelengths = np.linspace(*C.HSI_WAVELENGTHS, num=img.shape[-1])
            spectrum    = {
                "title":   "Mean Spectral Reflectance Signature (Raw TIFF)",
                "x_label": "Wavelength (nm)",
                "y_label": "Reflectance",
                "x":       [round(float(w), 2) for w in wavelengths],
                "y":       [round(float(v), 5) for v in mean_spec],
            }
            if not source_label:
                source_label = tiff_file.filename or "Uploaded TIFF"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read TIFF file: {e}")

    if cube is None and spectrum is None:
        raise HTTPException(status_code=400, detail="Provide a .npy cube, sample_id, or raw TIFF.")

    return JSONResponse({
        "source_label": source_label,
        "cube_shape":   " x ".join(str(x) for x in cube.shape) if cube is not None else "--",
        "latency_ms":   round(elapsed_ms, 1),
        "predictions":  predictions,
        "spectrum":     spectrum,
    })


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Tea Leaf Analyser — Web UI")
    parser.add_argument("--browser", action="store_true",
                        help="Open the browser automatically on launch")
    parser.add_argument("--port",    type=int, default=7860)
    parser.add_argument("--server",  type=str, default="127.0.0.1")
    args = parser.parse_args()

    print()
    print(f"  Device    : {DEVICE} ({GPU_NAME})")
    print("  Preloading models into memory...")
    rgb_ok = _load_rgb_model() is not None
    hsi_ok = _load_hsi_model() is not None
    _get_hsi_stats()
    _get_hsi_samples()
    if rgb_ok and DEVICE.type == "cuda":
        from pytorch_grad_cam import GradCAM
        dummy = torch.zeros(1, 3, C.RGB_IMG_SIZE, C.RGB_IMG_SIZE, device=DEVICE)
        with GradCAM(model=_rgb_model, target_layers=[_rgb_model.get_cam_layer()]) as cam:
            cam(input_tensor=dummy, targets=None)
    url = f"http://{args.server}:{args.port}"
    print(f"  RGB model : {'ready' if rgb_ok else 'NOT FOUND'}")
    print(f"  HSI model : {'ready' if hsi_ok else 'NOT FOUND'}")
    print(f"  URL       : {url}")
    print()

    if args.browser:
        threading.Timer(0.8, webbrowser.open, args=[url]).start()

    uvicorn.run(app, host=args.server, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
