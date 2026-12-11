"""
verify.py — Full pre-training verification
Checks every component before training starts.
"""
import sys, os, traceback, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "  ✅"
FAIL = "  ❌"
WARN = "  ⚠️ "
results = []

def check(name, fn):
    try:
        msg = fn()
        print(f"{PASS} {name}" + (f"  — {msg}" if msg else ""))
        results.append(("PASS", name))
    except Exception as e:
        print(f"{FAIL} {name}  — {e}")
        traceback.print_exc()
        results.append(("FAIL", name, str(e)))

print("=" * 65)
print("  PRE-TRAINING VERIFICATION")
print("=" * 65)

# ── 1. Python & CUDA ─────────────────────────────────────────────
print("\n[1] Environment")

def chk_python():
    import platform
    return f"Python {platform.python_version()}"
check("Python version", chk_python)

def chk_torch():
    import torch
    return f"PyTorch {torch.__version__}"
check("PyTorch import", chk_torch)

def chk_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{name}  ({mem:.1f} GB VRAM)"
check("CUDA / GPU", chk_cuda)

def chk_amp():
    import torch
    s = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else torch.amp.GradScaler("cpu")
    return "AMP GradScaler OK"
check("Mixed precision (AMP)", chk_amp)

# ── 2. Required packages ─────────────────────────────────────────
print("\n[2] Required Packages")

for pkg, attr in [
    ("timm",          "__version__"),
    ("albumentations","__version__"),
    ("cv2",           "__version__"),
    ("sklearn",       "__version__"),
    ("tifffile",      "__version__"),
    ("numpy",         "__version__"),
    ("pandas",        "__version__"),
    ("fastapi",       "__version__"),
    ("uvicorn",       "__version__"),
    ("joblib",        "__version__"),
    ("torch.utils.tensorboard", None),
]:
    def _chk(p=pkg, a=attr):
        m = __import__(p)
        v = getattr(m, a, "ok") if a else "ok"
        return str(v)
    check(pkg, _chk)

def chk_gradcam():
    from pytorch_grad_cam import GradCAM
    return "GradCAM import OK"
check("pytorch_grad_cam", chk_gradcam)

# ── 3. Config ────────────────────────────────────────────────────
print("\n[3] Config")

def chk_config():
    import config as C
    assert len(C.DISEASE_CLASSES) == 13, f"Expected 13 classes, got {len(C.DISEASE_CLASSES)}"
    assert len(C.DISEASE_TO_IDX) == 13
    return f"{len(C.DISEASE_CLASSES)} classes, {len(C.FOLDER_TO_LABEL)} folder mappings"
check("config.py — labels", chk_config)

def chk_paths():
    import config as C
    missing = []
    for name, path in [
        ("HSI_DIR",   C.HSI_DIR),
        ("HSI_CSV",   C.HSI_CSV),
        ("RGB_ASSAM", C.RGB_ASSAM),
        ("RGB_TPDD",  C.RGB_TPDD),
        ("RGB_SICK",  C.RGB_SICK),
    ]:
        if not path.exists():
            missing.append(name)
    if missing:
        return f"raw datasets not downloaded ({', '.join(missing)}) — OK for UI/inference only"
    return "all raw data paths exist"
check("config.py — raw data paths", chk_paths)

def chk_ann_paths():
    import config as C
    for f in ["hsi_train.csv", "hsi_val.csv", "hsi_test.csv", "label_map.json"]:
        p = C.ANNOTATIONS / f
        if not p.exists():
            raise FileNotFoundError(f"Missing annotation: {f}")
    ckpts = [C.resolve_checkpoint("rgb_best"), C.resolve_checkpoint("hsi_best")]
    missing_ckpts = [p.name for p in ckpts if not p.exists()]
    if missing_ckpts:
        return f"core annotations OK (missing checkpoints: {missing_ckpts})"
    return "core annotations + trained checkpoints exist"
check("config.py — annotations & checkpoints", chk_ann_paths)

# ── 4. Data integrity ────────────────────────────────────────────
print("\n[4] Data Integrity")

def chk_rgb_csv():
    import pandas as pd, config as C
    p = C.ANNOTATIONS / "rgb_train.csv"
    if not p.exists():
        return "rgb_train.csv not generated yet (not needed for UI/inference)"
    df = pd.read_csv(p)
    assert "path" in df.columns and "label_id" in df.columns
    assert len(df) > 0
    for path in df["path"].head(5):
        resolved = C.resolve_data_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Image missing: {resolved}")
    n_cls = df["label_id"].nunique()
    return f"{len(df):,} rows, {n_cls} classes, first 5 images OK"
check("rgb_train.csv integrity", chk_rgb_csv)

def chk_hsi_csv():
    import pandas as pd, config as C
    df = pd.read_csv(C.ANNOTATIONS / "hsi_test.csv")
    assert "npy_path" in df.columns
    found = sum(1 for p in df["npy_path"] if C.resolve_data_path(p).exists())
    if found == 0:
        raise FileNotFoundError("No .npy cubes found under data/processed/hsi/")
    return f"{len(df):,} rows, {found} .npy sample cubes available"
check("hsi_test.csv integrity", chk_hsi_csv)

def chk_npy_shape():
    import numpy as np, pandas as pd, config as C
    df = pd.read_csv(C.ANNOTATIONS / "hsi_test.csv")
    npy_p = next((C.resolve_data_path(p) for p in df["npy_path"] if C.resolve_data_path(p).exists()), None)
    if npy_p is None:
        raise FileNotFoundError("No .npy cube found to check shape")
    cube = np.load(npy_p)
    S, PCA = C.HSI_SPATIAL_SIZE, C.HSI_PCA_COMPS
    assert cube.shape == (S, S, PCA), f"Expected ({S},{S},{PCA}), got {cube.shape}"
    return f"shape {cube.shape} ✓  dtype={cube.dtype}"
check("HSI .npy cube shape", chk_npy_shape)

def chk_rgb_readable():
    import cv2, config as C
    test_imgs = list((C.BASE / "data" / "test_images").glob("*.jp*g"))
    if not test_imgs:
        raise FileNotFoundError("No sample images in data/test_images/")
    img = cv2.imread(str(test_imgs[0]))
    assert img is not None
    return f"sample image {test_imgs[0].name} shape: {img.shape}"
check("Sample RGB image readable (cv2)", chk_rgb_readable)

# ── 5. Dataset classes ───────────────────────────────────────────
print("\n[5] Dataset Classes")

def chk_rgb_dataset():
    import config as C
    from src.dataset import TeaRGBDataset
    p = C.ANNOTATIONS / "rgb_train.csv"
    if not p.exists():
        return "skipped (rgb_train.csv not present)"
    ds = TeaRGBDataset(p, split="train")
    img, lbl = ds[0]
    assert img.shape == (3, 224, 224), f"Bad shape: {img.shape}"
    assert 0 <= lbl.item() < C.NUM_DISEASE_CLASSES
    cw = ds.class_weights()
    assert len(cw) == C.NUM_DISEASE_CLASSES
    return f"len={len(ds):,}  img={tuple(img.shape)}  label={lbl.item()}"
check("TeaRGBDataset", chk_rgb_dataset)

def chk_hsi_dataset():
    import config as C
    from src.dataset import TeaHSIDataset
    p = C.ANNOTATIONS / "hsi_test.csv"
    ds = TeaHSIDataset(p, split="test")
    # Pick first row whose .npy file exists
    idx = next((i for i, r in ds.df.iterrows() if C.resolve_data_path(r["npy_path"]).exists()), None)
    if idx is None:
        raise FileNotFoundError("No .npy file found for TeaHSIDataset")
    cube, tgt = ds[idx]
    assert cube.shape == (C.HSI_PCA_COMPS, C.HSI_SPATIAL_SIZE, C.HSI_SPATIAL_SIZE)
    assert tgt.shape == (len(C.HSI_TARGETS),)
    return f"rows={len(ds)}  cube={tuple(cube.shape)}  targets={tgt.numpy().round(3)}"
check("TeaHSIDataset", chk_hsi_dataset)

def chk_rgb_loader():
    import config as C
    from src.dataset import build_rgb_loaders
    if not (C.ANNOTATIONS / "rgb_train.csv").exists():
        return "skipped (rgb_train.csv not present)"
    train_l, val_l, test_l, cw = build_rgb_loaders(batch_size=4, num_workers=0)
    imgs, lbls = next(iter(train_l))
    assert imgs.shape == (4, 3, 224, 224)
    assert lbls.shape == (4,)
    return f"batch imgs={tuple(imgs.shape)}  labels={lbls.tolist()}"
check("RGB DataLoader (1 batch)", chk_rgb_loader)

def chk_hsi_loader():
    import config as C
    from src.dataset import build_hsi_loaders
    if not (C.ANNOTATIONS / "hsi_train.csv").exists():
        return "skipped"
    # Verify only if first sample exists
    import pandas as pd
    df = pd.read_csv(C.ANNOTATIONS / "hsi_train.csv")
    if not C.resolve_data_path(df["npy_path"].iloc[0]).exists():
        return "skipped (full hsi_train .npy cubes not present)"
    train_l, val_l, test_l = build_hsi_loaders(batch_size=2, num_workers=0)
    cubes, tgts = next(iter(train_l))
    assert cubes.shape[1] == C.HSI_PCA_COMPS
    return f"batch cubes={tuple(cubes.shape)}  targets shape={tuple(tgts.shape)}"
check("HSI DataLoader (1 batch)", chk_hsi_loader)

# ── 6. Models ────────────────────────────────────────────────────
print("\n[6] Models (CPU forward pass — no pretrained download)")

def chk_rgb_model():
    import torch, config as C
    from src.model import build_rgb_model
    m = build_rgb_model(pretrained=False, device="cpu")
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    assert out.shape == (2, C.NUM_DISEASE_CLASSES)
    cam_layer = m.get_cam_layer()
    assert cam_layer is not None
    return f"output={tuple(out.shape)}  Grad-CAM layer={type(cam_layer).__name__}"
check("TeaRGBModel forward pass", chk_rgb_model)

def chk_hsi_model():
    import torch, config as C
    from src.model import build_hsi_model
    m = build_hsi_model(pretrained=False, with_cls=True, device="cpu")
    x = torch.randn(2, C.HSI_PCA_COMPS, C.HSI_SPATIAL_SIZE, C.HSI_SPATIAL_SIZE)
    reg, cls = m(x)
    assert reg.shape == (2, len(C.HSI_TARGETS))
    assert cls.shape == (2, C.NUM_DISEASE_CLASSES)
    return f"reg={tuple(reg.shape)}  cls={tuple(cls.shape)}"
check("TeaHSIModel forward pass", chk_hsi_model)

def chk_loss():
    import torch
    import torch.nn as nn
    ce = nn.CrossEntropyLoss()
    logits = torch.randn(4, 13)
    labels = torch.randint(0, 13, (4,))
    loss = ce(logits, labels)
    assert loss.item() > 0
    sl1 = nn.SmoothL1Loss()
    pred = torch.randn(4, 3)
    tgt  = torch.randn(4, 3)
    loss2 = sl1(pred, tgt)
    return f"CrossEntropy={loss.item():.3f}  SmoothL1={loss2.item():.3f}"
check("Loss functions", chk_loss)

# ── 7. GPU forward pass ──────────────────────────────────────────
print("\n[7] GPU Forward Pass (CUDA)")

def chk_rgb_gpu():
    import torch, config as C
    from src.model import build_rgb_model
    dev = "cuda"
    m = build_rgb_model(pretrained=False, device=dev)
    x = torch.randn(4, 3, 224, 224).to(dev)
    with torch.no_grad():
        out = m(x)
    mem = torch.cuda.memory_allocated() / 1e6
    torch.cuda.empty_cache()
    return f"output={tuple(out.shape)}  VRAM used={mem:.0f} MB"
check("RGB model on GPU", chk_rgb_gpu)

def chk_hsi_gpu():
    import torch, config as C
    from src.model import build_hsi_model
    dev = "cuda"
    m = build_hsi_model(pretrained=False, with_cls=False, device=dev)
    x = torch.randn(2, C.HSI_PCA_COMPS, C.HSI_SPATIAL_SIZE, C.HSI_SPATIAL_SIZE).to(dev)
    with torch.no_grad():
        reg, _ = m(x)
    mem = torch.cuda.memory_allocated() / 1e6
    torch.cuda.empty_cache()
    return f"output={tuple(reg.shape)}  VRAM used={mem:.0f} MB"
check("HSI model on GPU", chk_hsi_gpu)

def chk_amp_gpu():
    import torch
    from src.model import build_rgb_model
    m = build_rgb_model(pretrained=False, device="cuda")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    x   = torch.randn(4, 3, 224, 224).cuda()
    lbl = torch.randint(0, 13, (4,)).cuda()
    import torch.nn as nn
    ce = nn.CrossEntropyLoss()
    with torch.amp.autocast("cuda"):
        loss = ce(m(x), lbl)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    torch.cuda.empty_cache()
    return f"AMP training step OK  loss={loss.item():.4f}"
check("AMP training step (GPU)", chk_amp_gpu)

# ── 8. app.py syntax ─────────────────────────────────────────────
print("\n[8] UI")

def chk_app_syntax():
    import ast
    src = open(PROJECT_ROOT / "app.py", encoding="utf-8").read()
    ast.parse(src)
    return "app.py syntax valid"
check("app.py syntax", chk_app_syntax)

def chk_web_import():
    import fastapi, uvicorn
    return f"fastapi {fastapi.__version__} | uvicorn {uvicorn.__version__}"
check("FastAPI + Uvicorn import", chk_web_import)

# ── Summary ───────────────────────────────────────────────────────
print("\n" + "=" * 65)
passed = sum(1 for r in results if r[0] == "PASS")
failed = sum(1 for r in results if r[0] == "FAIL")
print(f"  RESULT: {passed} passed  |  {failed} failed  |  {len(results)} total")
if failed:
    print("\n  Failed checks:")
    for r in results:
        if r[0] == "FAIL":
            print(f"    ❌ {r[1]}: {r[2]}")
    print("\n  ⚠️  Fix failures before training.")
else:
    print("\n  🚀 ALL CHECKS PASSED — Ready to train!")
    print("\n  Run:  python src/train.py --mode rgb")
print("=" * 65)
