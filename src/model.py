"""
model.py — Tea Leaf HSI Project
=================================
Two model architectures:

1. TeaRGBModel   — EfficientNetV2-S (timm, pretrained ImageNet-21k)
                   Fine-tuned for 13-class disease classification.

2. TeaHSIModel   — 3D-CNN feature extractor + Swin Transformer encoder
                   Regression head for GrainWeight, Gsw, PhiPS2.
                   (Adaptable to classification by swapping the head.)

Both expose:
    model.forward(x)      → logits / predictions
    model.get_cam_layer() → layer for Grad-CAM
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

import config as C


# ──────────────────────────────────────────────────────────────────────────────
# 1. RGB Model — EfficientNetV2-S
# ──────────────────────────────────────────────────────────────────────────────

class TeaRGBModel(nn.Module):
    """
    EfficientNetV2-S backbone (pretrained) with a custom classification head.

    Args:
        num_classes : number of disease classes (default from config)
        pretrained  : load ImageNet weights
        dropout     : dropout before classifier
    """

    def __init__(self,
                 num_classes: int = C.NUM_DISEASE_CLASSES,
                 pretrained:  bool = True,
                 dropout:     float = 0.3):
        super().__init__()

        self.backbone = timm.create_model(
            C.RGB_MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,          # remove built-in head
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features  # 1280 for efficientnetv2_s

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, 512),
            nn.SiLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) → logits: (B, num_classes)"""
        features = self.backbone(x)        # (B, feat_dim)
        return self.classifier(features)   # (B, num_classes)

    def get_cam_layer(self):
        """Return the last conv block for Grad-CAM."""
        return self.backbone.conv_head

    def freeze_backbone(self, freeze: bool = True):
        """Freeze/unfreeze backbone weights (useful for warmup phase)."""
        for p in self.backbone.parameters():
            p.requires_grad = not freeze


# ──────────────────────────────────────────────────────────────────────────────
# 2. HSI Model — 3D-CNN + Swin Transformer
# ──────────────────────────────────────────────────────────────────────────────

class SpectralSpatial3DCNN(nn.Module):
    """
    3D-CNN that processes (B, C, H, W) PCA-compressed HSI cubes.
    Treats PCA components as the depth/spectral dimension.

    Input : (B, PCA_COMPS, H, W)  — interpreted as (B, 1, PCA_COMPS, H, W)
    Output: (B, out_channels, H', W')  — 2-D spatial feature map
    """

    def __init__(self,
                 in_bands:    int = C.HSI_PCA_COMPS,
                 out_channels: int = 64):
        super().__init__()

        self.conv3d = nn.Sequential(
            # (B, 1, D, H, W)
            nn.Conv3d(1, 16, kernel_size=(7, 3, 3), padding=(3, 1, 1)),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.Conv3d(16, 32, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.Conv3d(32, out_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(out_channels),
            nn.GELU(),
        )
        # Collapse spectral dim → (B, out_channels * in_bands, H, W)
        self.spectral_pool = nn.AdaptiveAvgPool3d((1, None, None))

        # Project to fixed channel count
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, PCA_COMPS, H, W)"""
        B, C_, H, W = x.shape
        x = x.unsqueeze(1)                      # (B, 1, C_, H, W)
        x = self.conv3d(x)                      # (B, out_ch, C_, H, W)
        x = self.spectral_pool(x)               # (B, out_ch, 1, H, W)
        x = x.squeeze(2)                        # (B, out_ch, H, W)
        return self.proj(x)                     # (B, out_ch, H, W)


class TeaHSIModel(nn.Module):
    """
    3D-CNN → Swin Transformer → regression / classification head.

    Pipeline:
        HSI cube (B, PCA_COMPS, H, W)
            ↓  SpectralSpatial3DCNN
        spatial feature map (B, 64, H, W)
            ↓  reshape to patch sequence
            ↓  Swin Transformer (via timm swin_tiny_patch4_window7_224)
        global feature (B, 768)
            ↓  head
        output (B, num_targets)

    Args:
        num_targets  : for regression (3 biochemical targets)
        num_classes  : set >0 to add classification head (disease)
        pretrained   : load Swin ImageNet weights (we adapt input conv)
    """

    def __init__(self,
                 num_targets:  int = len(C.HSI_TARGETS),
                 num_classes:  int = 0,
                 spatial_size: int = C.HSI_SPATIAL_SIZE,
                 pca_comps:    int = C.HSI_PCA_COMPS,
                 pretrained:   bool = True,
                 dropout:      float = 0.3):
        super().__init__()

        self.num_targets = num_targets
        self.num_classes = num_classes

        # ── 3D-CNN spectral-spatial extractor ────────────────────────
        self.cnn3d = SpectralSpatial3DCNN(in_bands=pca_comps, out_channels=64)

        # ── Adapt CNN output → Swin input (need 3-ch, 224×224) ───────
        # Swin patch embed expects (B, 3, 224, 224)
        # We upsample spatial + project channels
        self.adapter = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=1),    # 64→3 channels
            nn.GELU(),
        )
        self.upsample = nn.Upsample(size=(224, 224), mode="bilinear",
                                    align_corners=False)

        # ── Swin Transformer backbone (tiny, pretrained) ──────────────
        self.swin = timm.create_model(
            C.SWIN_MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        swin_dim = self.swin.num_features   # 768

        # ── Regression head ───────────────────────────────────────────
        self.reg_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(swin_dim, 256),
            nn.GELU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_targets),
        )

        # ── Optional classification head (disease) ────────────────────
        if num_classes > 0:
            self.cls_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(swin_dim, 256),
                nn.GELU(),
                nn.Linear(256, num_classes),
            )
        else:
            self.cls_head = None

    def forward(self, x: torch.Tensor):
        """
        x: (B, PCA_COMPS, H, W)
        Returns:
            reg_out  : (B, num_targets)  — always
            cls_out  : (B, num_classes) | None
        """
        # 3D-CNN
        feat = self.cnn3d(x)             # (B, 64, H, W)
        # Adapt for Swin
        feat = self.adapter(feat)        # (B, 3, H, W)
        feat = self.upsample(feat)       # (B, 3, 224, 224)
        # Swin encode
        feat = self.swin(feat)           # (B, 768)
        # Heads
        reg_out = self.reg_head(feat)
        cls_out = self.cls_head(feat) if self.cls_head else None
        return reg_out, cls_out

    def get_cam_layer(self):
        """Return layer for Grad-CAM (last Swin stage norm)."""
        return self.swin.layers[-1].blocks[-1].norm2

    def freeze_swin(self, freeze: bool = True):
        for p in self.swin.parameters():
            p.requires_grad = not freeze


# ──────────────────────────────────────────────────────────────────────────────
# Factory helpers
# ──────────────────────────────────────────────────────────────────────────────

def build_rgb_model(pretrained: bool = True,
                    device: str = None) -> TeaRGBModel:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TeaRGBModel(pretrained=pretrained)
    return model.to(dev)


def build_hsi_model(pretrained: bool = True,
                    with_cls: bool = False,
                    device: str = None) -> TeaHSIModel:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_cls = C.NUM_DISEASE_CLASSES if with_cls else 0
    model = TeaHSIModel(pretrained=pretrained, num_classes=num_cls)
    return model.to(dev)


def count_params(model: nn.Module) -> str:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total/1e6:.2f}M  |  Trainable: {trainable/1e6:.2f}M"


# ──────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}\n")

    # RGB
    print("── RGB Model ─────────────────────────")
    rgb_model = build_rgb_model(pretrained=False, device=dev)
    dummy_rgb = torch.randn(2, 3, 224, 224).to(dev)
    out = rgb_model(dummy_rgb)
    print(f"  Input : {dummy_rgb.shape}")
    print(f"  Output: {out.shape}  (expected: [2, {C.NUM_DISEASE_CLASSES}])")
    print(f"  Params: {count_params(rgb_model)}")

    # HSI
    print("\n── HSI Model ─────────────────────────")
    hsi_model = build_hsi_model(pretrained=False, with_cls=True, device=dev)
    dummy_hsi = torch.randn(2, C.HSI_PCA_COMPS, C.HSI_SPATIAL_SIZE, C.HSI_SPATIAL_SIZE).to(dev)
    reg_out, cls_out = hsi_model(dummy_hsi)
    print(f"  Input      : {dummy_hsi.shape}")
    print(f"  Reg output : {reg_out.shape}  (expected: [2, {len(C.HSI_TARGETS)}])")
    print(f"  Cls output : {cls_out.shape}  (expected: [2, {C.NUM_DISEASE_CLASSES}])")
    print(f"  Params     : {count_params(hsi_model)}")

    print("\n✅ Models OK")
