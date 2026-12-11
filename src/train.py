"""
train.py — Tea Leaf HSI Project
=================================
Training loops for both models:
  - RGB  : EfficientNetV2-S, 13-class disease classification
  - HSI  : 3D-CNN + Swin Transformer, biochemical regression

Usage:
    python src/train.py --mode rgb
    python src/train.py --mode hsi
    python src/train.py --mode rgb --resume models/checkpoints/rgb_best.pth
"""

import sys, os, argparse, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

import config as C
from src.dataset  import build_rgb_loaders, build_hsi_loaders
from src.model    import build_rgb_model, build_hsi_model, count_params


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = C.SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(state: dict, path: Path, tag: str = ""):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    if tag:
        print(f"  💾 Checkpoint saved → {path.name}  [{tag}]")


def load_checkpoint(model: nn.Module,
                    optimizer,
                    scheduler,
                    path: str) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    epoch = ckpt.get("epoch", 0)
    print(f"  ✅ Resumed from {Path(path).name}  (epoch {epoch})")
    return epoch


def build_scheduler(optimizer, epochs: int, warmup: int):
    """Cosine LR with linear warmup."""
    def lr_lambda(epoch):
        if epoch < warmup:
            return float(epoch + 1) / float(max(1, warmup))
        progress = float(epoch - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val   = val
        self.sum  += val * n
        self.count += n
    @property
    def avg(self): return self.sum / max(1, self.count)


# ──────────────────────────────────────────────────────────────────────────────
# RGB Training
# ──────────────────────────────────────────────────────────────────────────────

def train_rgb(resume: str = None):
    print("\n" + "="*60)
    print("  TRAINING RGB MODEL (EfficientNetV2-S)")
    print("="*60)
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    # Data
    print("\nBuilding data loaders …")
    train_loader, val_loader, _, class_weights = build_rgb_loaders(
        batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS)
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val batches   : {len(val_loader)}")

    # Model
    model = build_rgb_model(pretrained=True, device=str(device))
    print(f"  {count_params(model)}")

    # Loss (weighted cross-entropy for class imbalance)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=0.1)

    # Optimizer — AdamW
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=C.LR_RGB, weight_decay=C.WEIGHT_DECAY)

    scheduler = build_scheduler(optimizer, C.EPOCHS_RGB, C.WARMUP_EPOCHS)
    scaler    = GradScaler("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda")
    writer    = SummaryWriter(log_dir=str(C.LOGS_DIR / "rgb"))

    start_epoch = 0
    best_val_acc = 0.0

    if resume:
        start_epoch = load_checkpoint(model, optimizer, scheduler, resume)

    # Warmup: freeze backbone for first few epochs
    print(f"\n  Freezing backbone for {C.WARMUP_EPOCHS} warmup epochs …")
    model.freeze_backbone(freeze=True)

    print(f"\n{'Epoch':>5} | {'LR':>8} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>9} | {'Val Acc':>8}")
    print("-" * 65)

    for epoch in range(start_epoch, C.EPOCHS_RGB):
        # Unfreeze after warmup
        if epoch == C.WARMUP_EPOCHS:
            model.freeze_backbone(freeze=False)
            print(f"  🔓 Backbone unfrozen at epoch {epoch}")

        # ── Train ────────────────────────────────────────────────────
        model.train()
        loss_m = AverageMeter()
        correct = total = 0
        t0 = time.time()

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            with autocast("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda"):
                logits = model(imgs)
                loss   = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            loss_m.update(loss.item(), imgs.size(0))
            preds    = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)

        train_acc  = correct / total * 100
        train_loss = loss_m.avg

        # ── Validate ─────────────────────────────────────────────────
        model.eval()
        val_loss_m = AverageMeter()
        val_correct = val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                with autocast("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda"):
                    logits = model(imgs)
                    loss   = criterion(logits, labels)
                val_loss_m.update(loss.item(), imgs.size(0))
                preds       = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += imgs.size(0)

        val_acc  = val_correct / val_total * 100
        val_loss = val_loss_m.avg
        lr_now   = scheduler.get_last_lr()[0]

        scheduler.step()

        # TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("Acc/train",  train_acc,  epoch)
        writer.add_scalar("Acc/val",    val_acc,    epoch)
        writer.add_scalar("LR",         lr_now,     epoch)

        print(f"{epoch+1:>5} | {lr_now:>8.2e} | {train_loss:>10.4f} | "
              f"{train_acc:>8.2f}% | {val_loss:>9.4f} | {val_acc:>7.2f}%  "
              f"({time.time()-t0:.0f}s)")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_acc": val_acc,
            }, C.MODELS_DIR / "rgb_best.pth", tag=f"val_acc={val_acc:.2f}%")

        # Save latest every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_checkpoint({
                "epoch": epoch + 1,
                "model": model.state_dict(),
            }, C.MODELS_DIR / f"rgb_epoch{epoch+1:03d}.pth")

    writer.close()
    print(f"\n✅ RGB training complete! Best val accuracy: {best_val_acc:.2f}%")
    print(f"   Best model: {C.MODELS_DIR / 'rgb_best.pth'}")


# ──────────────────────────────────────────────────────────────────────────────
# HSI Training
# ──────────────────────────────────────────────────────────────────────────────

def train_hsi(resume: str = None):
    print("\n" + "="*60)
    print("  TRAINING HSI MODEL (3D-CNN + Swin Transformer)")
    print("="*60)
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    # Data (smaller batch for HSI — heavier model)
    HSI_BATCH = 8
    print("\nBuilding HSI data loaders …")
    train_loader, val_loader, _ = build_hsi_loaders(
        batch_size=HSI_BATCH, num_workers=C.NUM_WORKERS)
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val batches   : {len(val_loader)}")

    # Model
    model = build_hsi_model(pretrained=True, with_cls=False, device=str(device))
    print(f"  {count_params(model)}")

    # Loss — Smooth L1 (Huber) for regression
    criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=C.LR_HSI, weight_decay=C.WEIGHT_DECAY)
    scheduler = build_scheduler(optimizer, C.EPOCHS_HSI, C.WARMUP_EPOCHS)
    scaler    = GradScaler("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda")
    writer    = SummaryWriter(log_dir=str(C.LOGS_DIR / "hsi"))

    start_epoch = 0
    best_val_loss = float("inf")

    if resume:
        start_epoch = load_checkpoint(model, optimizer, scheduler, resume)

    # Warmup: freeze Swin
    print(f"\n  Freezing Swin for {C.WARMUP_EPOCHS} warmup epochs …")
    model.freeze_swin(freeze=True)

    print(f"\n{'Epoch':>5} | {'LR':>8} | {'Train Loss':>10} | {'Val Loss':>10} | {'Val R²':>8}")
    print("-" * 55)

    for epoch in range(start_epoch, C.EPOCHS_HSI):
        if epoch == C.WARMUP_EPOCHS:
            model.freeze_swin(freeze=False)
            print(f"  🔓 Swin unfrozen at epoch {epoch}")

        # ── Train ────────────────────────────────────────────────────
        model.train()
        loss_m = AverageMeter()
        t0 = time.time()

        for cubes, targets in train_loader:
            cubes, targets = cubes.to(device), targets.to(device)
            optimizer.zero_grad()

            with autocast("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda"):
                reg_out, _ = model(cubes)
                loss = criterion(reg_out, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            loss_m.update(loss.item(), cubes.size(0))

        train_loss = loss_m.avg

        # ── Validate ─────────────────────────────────────────────────
        model.eval()
        val_loss_m = AverageMeter()
        all_preds = []
        all_tgts  = []

        with torch.no_grad():
            for cubes, targets in val_loader:
                cubes, targets = cubes.to(device), targets.to(device)
                with autocast("cuda", enabled=C.MIXED_PRECISION and device.type == "cuda"):
                    reg_out, _ = model(cubes)
                    loss = criterion(reg_out, targets)
                val_loss_m.update(loss.item(), cubes.size(0))
                all_preds.append(reg_out.cpu())
                all_tgts.append(targets.cpu())

        val_loss = val_loss_m.avg
        lr_now   = scheduler.get_last_lr()[0]
        scheduler.step()

        # R² score (mean across targets)
        preds_np  = torch.cat(all_preds).numpy()
        tgts_np   = torch.cat(all_tgts).numpy()
        ss_res    = ((tgts_np - preds_np) ** 2).sum(0)
        ss_tot    = ((tgts_np - tgts_np.mean(0)) ** 2).sum(0)
        r2        = (1 - ss_res / (ss_tot + 1e-8)).mean()

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("R2/val",     r2,         epoch)
        writer.add_scalar("LR",         lr_now,     epoch)

        print(f"{epoch+1:>5} | {lr_now:>8.2e} | {train_loss:>10.4f} | "
              f"{val_loss:>10.4f} | {r2:>7.4f}  ({time.time()-t0:.0f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_loss": val_loss,
                "r2": float(r2),
            }, C.MODELS_DIR / "hsi_best.pth", tag=f"val_loss={val_loss:.4f}  R²={r2:.4f}")

        if (epoch + 1) % 10 == 0:
            save_checkpoint({
                "epoch": epoch + 1,
                "model": model.state_dict(),
            }, C.MODELS_DIR / f"hsi_epoch{epoch+1:03d}.pth")

    writer.close()
    print(f"\n✅ HSI training complete! Best val loss: {best_val_loss:.4f}")
    print(f"   Best model: {C.MODELS_DIR / 'hsi_best.pth'}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Tea Leaf Models")
    parser.add_argument("--mode",   choices=["rgb", "hsi"], required=True)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    if args.mode == "rgb":
        train_rgb(resume=args.resume)
    else:
        train_hsi(resume=args.resume)


if __name__ == "__main__":
    main()
