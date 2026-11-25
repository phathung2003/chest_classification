# ============================================================
# FreqDual-Mamba: Frequency-Decoupled Dual-Stream CNN-Mamba with
# 2D Haar Wavelet High-Frequency GRN-CNN Branch & Bidirectional Cross-Gating
#
# Architectural Paradigm (Independent Proposal 2):
#   Addresses two core findings from empirical audit:
#     (1) VMamba-T (d_state=1) behaves as a directional low-pass IIR integrator,
#         attenuating sharp high-frequency structures (Edema Kerley B lines,
#         no-tube Pneumothorax pleural line, fine reticular Fibrosis).
#     (2) Naive parallel fusion (Duo) degraded BOTH branches due to shared-trunk
#         gradient conflict, lack of intermediate interaction, and 56M bloat.
#   Mechanism:
#     - Parameter-free 2D Haar DWT splits input into high-frequency subbands (LH, HL, HH)
#     - Compact dedicated GRN-CNN stream (~3.5M params) processes HF bands independently
#       (ZERO shared-trunk gradient conflict!)
#     - Pretrained Global SSM stream (ccmm or vmamba) extracts full-band global context
#     - Bidirectional Cross-Modal Gated Interaction (BCGI) at stride 16 & stride 32:
#       Mamba global context spatially gates HF-CNN (suppressing rib/clavicle clutter),
#       while gated HF-CNN details inject crisp boundary cues back into Mamba!
#     - Dual-Spectrum Disentangled Head fuses Global GAP + HF Max+Avg via adaptive gating.
#
# Standalone module: does not modify any existing files or experiment signatures.
# ============================================================

import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import config
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from utilities.file import load_torch

MODEL_NAME = "FreqDual-Mamba CXR"
VMAMBA_SOURCE = Path(vmx.__file__).resolve()


def model_name(variant = "full", size = None):
    return f"{MODEL_NAME} {variant} {size or config.IMAGE_SIZE}px"


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps = 1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels, eps = eps)

    def forward(self, x):
        return self.norm(x)


# Global Response Normalization (ConvNeXt-V2, Woo et al. CVPR 2023) in NCHW format
class GRN2d(nn.Module):
    def __init__(self, channels, eps = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        gx = torch.linalg.vector_norm(x.float(), ord = 2, dim = (2, 3), keepdim = True)
        nx = gx / (gx.mean(dim = 1, keepdim = True) + self.eps)
        return x + (self.gamma * (x * nx.to(x.dtype)) + self.beta)


# Exact orthogonal 2D Haar Discrete Wavelet Transform (parameter-free, invertible, deterministic)
class HaarDWT2D(nn.Module):
    def forward(self, x):
        # x: (B, C, H, W) with even H, W
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 + x01 - x10 - x11)          # Horizontal edges (e.g. Kerley B lines, diaphragm)
        hl = 0.5 * (x00 - x01 + x10 - x11)          # Vertical edges (e.g. lateral pleural line, cardiac border)
        hh = 0.5 * (x00 - x01 - x10 + x11)          # Diagonal micro-textures (nodule rim, reticulation)
        return ll, torch.cat([lh, hl, hh], dim = 1)


# Compact Multi-Kernel GRN-CNN block tailored for high-frequency detail extraction
class MultiKernelGRNBlock(nn.Module):
    def __init__(self, dim, expand = 2):
        super().__init__()
        self.dw3 = nn.Conv2d(dim, dim, kernel_size = 3, padding = 1, groups = dim, bias = False)
        self.dw5 = nn.Conv2d(dim, dim, kernel_size = 5, padding = 2, groups = dim, bias = False)
        self.norm = LayerNorm2d(dim)
        hidden = int(dim * expand)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size = 1)
        self.grn = GRN2d(hidden)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size = 1)
        self.ls = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, x):
        h = self.norm(self.dw3(x) + self.dw5(x))
        h = self.pw2(self.grn(F.gelu(self.pw1(h))))
        return x + self.ls * h


# Bidirectional Cross-Modal Gated Interaction (Global SSM <-> High-Frequency CNN)
class BidirectionalCrossGate(nn.Module):
    def __init__(self, dim_global, dim_hf, init_inject = 0.05):
        super().__init__()
        # Global Mamba -> HF-CNN spatial-channel mask (suppresses rib/clavicle artifacts)
        self.g2hf = nn.Sequential(
            LayerNorm2d(dim_global),
            nn.Conv2d(dim_global, dim_hf, kernel_size = 1),
        )
        # HF-CNN -> Global Mamba boundary injection
        self.hf2g = nn.Sequential(
            LayerNorm2d(dim_hf),
            nn.Conv2d(dim_hf, dim_global, kernel_size = 1),
        )
        self.inject_scale = nn.Parameter(torch.full((1, dim_global, 1, 1), init_inject))

    def forward(self, f_global, f_hf):
        gate = torch.sigmoid(self.g2hf(f_global))                   # (B, C_hf, H, W) in (0, 1)
        f_hf_out = f_hf * (0.5 + gate)                              # Range (0.5, 1.5): preserves gradient, modulates artifacts
        f_global_out = f_global + self.inject_scale * self.hf2g(f_hf_out)
        return f_global_out, f_hf_out


# ============================================================
# Full Model: FreqDual-Mamba
# ============================================================
class FreqDualMambaCXR(nn.Module):
    def __init__(
        self,
        num_classes,
        global_layout = "ccmm",
        hf_dims = (64, 128, 192, 256),
        use_dwt = True,
        use_bidir_gate = True,
        use_hf_stream = True,
        stitch_init = "lstsq",
        pinned_sha256 = None,
        grad_checkpoint = False,
        pretrained = True,
        init_from = None,
        drop_path_rate = 0.0,
        dropout = 0.1,
    ):
        super().__init__()
        if global_layout not in ("ccmm", "mmmm"):
            raise ValueError(f"global_layout must be 'ccmm' or 'mmmm', got {global_layout!r}")
        pinned_sha256 = dict(pinned_sha256 or {})
        if VMAMBA_SOURCE.name in pinned_sha256 and vmx.sha256_file(VMAMBA_SOURCE) != pinned_sha256[VMAMBA_SOURCE.name]:
            raise RuntimeError(f"{VMAMBA_SOURCE}: SHA-256 mismatch")

        self.global_layout = global_layout
        self.use_dwt = bool(use_dwt)
        self.use_bidir_gate = bool(use_bidir_gate)
        self.use_hf_stream = bool(use_hf_stream)
        self.grad_checkpoint = bool(grad_checkpoint)
        load_imagenet = bool(pretrained) and init_from is None

        # 1. Global Stream (Pretrained ccmm or pure VMamba-T)
        self.global_backbone = stx.StitchCXR(
            num_classes,
            layout = global_layout,
            stitch_init = stitch_init,
            pinned_sha256 = pinned_sha256,
            grad_checkpoint = grad_checkpoint,
            pretrained = load_imagenet,
            drop_path_rate = drop_path_rate,
        )
        # Replace unused classifier inside StitchCXR (we use unified dual-spectrum head below)
        self.global_backbone.classifier = nn.Identity()

        # 2. Dedicated High-Frequency Local CNN Stream (independent stem -> ZERO trunk gradient conflict)
        if self.use_hf_stream:
            d1, d2, d3, d4 = hf_dims
            self.dwt = HaarDWT2D()
            in_ch_l1 = 9 if self.use_dwt else 3

            # Level 1 HF (H/2 -> H/4 -> H/8) + Level 2 Haar HF injection at H/4
            self.hf_stem1 = nn.Sequential(
                nn.Conv2d(in_ch_l1, d1, kernel_size = 3, stride = 2 if self.use_dwt else 4, padding = 1, bias = False),
                LayerNorm2d(d1),
                nn.GELU(),
            )
            if self.use_dwt:
                self.hf_l2_proj = nn.Sequential(nn.Conv2d(9, d1, kernel_size = 3, padding = 1, bias = False), LayerNorm2d(d1), nn.GELU())
            self.hf_stage2 = nn.Sequential(
                nn.Conv2d(d1, d2, kernel_size = 3, stride = 2, padding = 1, bias = False),
                LayerNorm2d(d2),
                MultiKernelGRNBlock(d2),
            )
            self.hf_stage3 = nn.Sequential(
                nn.Conv2d(d2, d3, kernel_size = 3, stride = 2, padding = 1, bias = False),
                LayerNorm2d(d3),
                MultiKernelGRNBlock(d3),
                MultiKernelGRNBlock(d3),
            )
            self.hf_stage4 = nn.Sequential(
                nn.Conv2d(d3, d4, kernel_size = 3, stride = 2, padding = 1, bias = False),
                LayerNorm2d(d4),
                MultiKernelGRNBlock(d4),
                MultiKernelGRNBlock(d4),
            )

            if self.use_bidir_gate:
                self.bcgi3 = BidirectionalCrossGate(384, d3, init_inject = 0.05)
                self.bcgi4 = BidirectionalCrossGate(768, d4, init_inject = 0.05)

            # Dual-Spectrum Disentangled Head
            self.hf_pool_proj = nn.Sequential(nn.Linear(2 * d4, d4), nn.LayerNorm(d4), nn.GELU())
            self.spectrum_gate = nn.Sequential(nn.Linear(768 + d4, 768 + d4), nn.Sigmoid())
            self.drop = nn.Dropout(dropout)
            self.classifier_global = nn.Linear(768, num_classes)
            self.classifier_fused = nn.Linear(768 + d4, num_classes)
            self.fusion_gamma = nn.Parameter(torch.full((num_classes,), 0.25))
        else:
            self.classifier_global = nn.Linear(768, num_classes)

        self.PRETRAINED_MODULES = ("global_backbone",)

        if init_from is not None:
            saved = load_torch(init_from)
            self.load_state_dict(saved["model_state_dict"], strict = True)

    def no_weight_decay(self):
        base = {f"global_backbone.{n}" for n in self.global_backbone.no_weight_decay()}
        extra = {name for name, _ in self.named_parameters() if name.rsplit(".", 1)[-1] in ("ls", "inject_scale", "fusion_gamma", "gamma", "beta")}
        return base | extra

    def _run_global_stage(self, stage_idx, x):
        x = self.global_backbone.stage(stage_idx, x)
        if str(stage_idx) in self.global_backbone.stitches:
            x = self.global_backbone.stitches[str(stage_idx)](x)
        return x

    def forward(self, x):
        # Global Stream Stages 1-3
        g = self._run_global_stage(0, x)
        g = self._run_global_stage(1, g)
        g3 = self._run_global_stage(2, g)                                   # (B, 384, H/16, W/16)

        if not self.use_hf_stream:
            g4 = self._run_global_stage(3, g3)
            feat_g = self.global_backbone.mamba.classifier(g4)
            return self.classifier_global(feat_g)

        # High-Frequency CNN Stream Stages 1-3
        if self.use_dwt:
            ll1, hf1 = self.dwt(x)                                          # hf1: (B, 9, H/2, W/2)
            _, hf2 = self.dwt(ll1)                                          # hf2: (B, 9, H/4, W/4)
            h = self.hf_stem1(hf1) + self.hf_l2_proj(hf2)                   # (B, d1, H/4, W/4)
        else:
            h = self.hf_stem1(x)
        h = self.hf_stage2(h)                                               # (B, d2, H/8, W/8)
        h3 = self.hf_stage3(h)                                              # (B, d3, H/16, W/16)

        # Bidirectional Cross-Gating at stride 16
        if self.use_bidir_gate:
            g3, h3 = self.bcgi3(g3, h3)

        # Stage 4 in both streams
        g4 = self._run_global_stage(3, g3)                                  # (B, 768, H/32, W/32)
        h4 = self.hf_stage4(h3)                                             # (B, d4, H/32, W/32)

        # Bidirectional Cross-Gating at stride 32
        if self.use_bidir_gate:
            g4, h4 = self.bcgi4(g4, h4)

        # Global GAP vector (pretrained norm+avgpool)
        feat_g = self.global_backbone.mamba.classifier(g4)                  # (B, 768)
        logits_g = self.classifier_global(feat_g)

        # High-Frequency Max + Avg Pooled vector
        h_max = h4.amax(dim = (2, 3))
        h_avg = h4.mean(dim = (2, 3))
        feat_hf = self.hf_pool_proj(torch.cat([h_max, h_avg], dim = -1))    # (B, d4)

        # Adaptive channel-gated dual-spectrum fusion
        joint = torch.cat([feat_g, feat_hf], dim = -1)
        joint = joint * self.spectrum_gate(joint)
        logits_fused = self.classifier_fused(self.drop(joint))
        return logits_g + self.fusion_gamma[None, :] * logits_fused

    def uncounted_flops(self, height, width):
        return self.global_backbone.uncounted_flops(height, width)
