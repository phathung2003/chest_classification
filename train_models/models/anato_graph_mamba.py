# ============================================================
# AnatoGraph-Mamba: Content-Adaptive Anatomical-Zone Contralateral Comparison
# with Multi-Scale CNN-Mamba Hybrid Backbone
#
# Architectural Paradigm (Independent Proposal 4):
#   Resolves why pixel-level mirror scanning (CLIS) failed in prior work:
#   radiographs exhibit natural anatomical asymmetry (heart, aortic arch,
#   elevated right hemidiaphragm) and slight patient rotation, making pixel-to-pixel
#   mirror pairing noisy. Instead, radiologists compare homologous LUNG ZONES
#   (Right/Left Upper, Mid, Lower) plus Central Mediastinal/Retrocardiac regions.
#
#   Mechanism:
#     1. Local CNN Stages 1-2 (ConvNeXt-T) + Global SSM Stages 3-4 (VMamba-T)
#        + Multi-Scale Stride-16 Fusion Map F_fuse (32x32)
#     2. Content-Adaptive Soft Anatomical Zone Extractor (8 thoracic zones initialized
#        with 2D Gaussian spatial priors + learned semantic affinity so masks adapt
#        even on unaligned external X-rays like Open-i!)
#     3. Explicit Contralateral Regional Asymmetry (z_L - z_R) & Bilateral Symmetry
#        (0.5 * (z_L + z_R)) tokens across Upper/Mid/Lower lung pairs -> 14 anatomical tokens
#     4. Disease-to-Anatomy Cross-Attention Readout anchored to Stage-4 GAP.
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

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from utilities.file import load_torch

MODEL_NAME = "AnatoGraph-Mamba CXR"
VMAMBA_SOURCE = Path(vmx.__file__).resolve()

# 8 clinical thoracic zone priors: (center_y, center_x, sigma_y, sigma_x) in normalized [0, 1] coords
# Pairs (0,1)=Upper, (2,3)=Mid, (4,5)=Lower (Right lung on image left x~0.26, Left lung on image right x~0.74),
# Zone 6=Central Cardiac/Mediastinal, Zone 7=Retrocardiac/Diaphragmatic
ANATOMICAL_PRIORS = (
    (0.24, 0.26, 0.14, 0.14),   # 0: Right Upper
    (0.24, 0.74, 0.14, 0.14),   # 1: Left Upper
    (0.50, 0.25, 0.15, 0.14),   # 2: Right Mid
    (0.50, 0.75, 0.15, 0.14),   # 3: Left Mid
    (0.76, 0.25, 0.15, 0.15),   # 4: Right Lower / Costophrenic
    (0.76, 0.75, 0.15, 0.15),   # 5: Left Lower / Costophrenic
    (0.58, 0.52, 0.18, 0.16),   # 6: Central Cardiac / Mediastinum
    (0.80, 0.50, 0.14, 0.22),   # 7: Retrocardiac / Diaphragmatic
)


def model_name(variant = "full", size = None):
    return f"{MODEL_NAME} {variant} {size or config.IMAGE_SIZE}px"


def upsample2x(x):
    b, c, h, w = x.shape
    return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps = 1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels, eps = eps)

    def forward(self, x):
        return self.norm(x)


class ContentAdaptiveAnatoZoneModule(nn.Module):
    def __init__(self, dim = 256, use_contralateral = True, use_spatial_prior = True):
        super().__init__()
        self.dim = dim
        self.num_zones = len(ANATOMICAL_PRIORS)
        self.use_contralateral = bool(use_contralateral)
        self.use_spatial_prior = bool(use_spatial_prior)

        # Learnable spatial Gaussian parameters initialized from thoracic radiology layout
        priors = torch.tensor(ANATOMICAL_PRIORS, dtype = torch.float32)
        self.zone_centers = nn.Parameter(priors[:, :2].clone())                     # (Z, 2)
        self.zone_log_sigma = nn.Parameter(torch.log(priors[:, 2:4].clone()))       # (Z, 2)
        self.prior_weight = nn.Parameter(torch.tensor(1.0))

        # Content-adaptive semantic zone queries (enables tracking lung fields even on unaligned Open-i scans)
        self.key_proj = nn.Conv2d(dim, dim, kernel_size = 1, bias = False)
        self.val_proj = nn.Conv2d(dim, dim, kernel_size = 1, bias = False)
        self.zone_queries = nn.Parameter(torch.randn(self.num_zones, dim) * 0.02)
        self.zone_temp = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))

        # Fuse zone mean + zone peak evidence
        self.zone_fuse = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU())

        # Contralateral asymmetry & bilateral symmetry projections for 3 lung zone pairs
        if self.use_contralateral:
            self.asym_norm = nn.LayerNorm(dim)
            self.sym_norm = nn.LayerNorm(dim)
            self.asym_proj = nn.Linear(dim, dim)
            self.sym_proj = nn.Linear(dim, dim)

    def _gaussian_log_prior(self, h, w, device):
        ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device = device)
        xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device = device)
        gy, gx = torch.meshgrid(ys, xs, indexing = "ij")                            # (H, W)
        cy = self.zone_centers[:, 0].float().clamp(0.05, 0.95)[:, None, None]
        cx = self.zone_centers[:, 1].float().clamp(0.05, 0.95)[:, None, None]
        sy = torch.exp(self.zone_log_sigma[:, 0].float()).clamp(0.05, 0.60)[:, None, None]
        sx = torch.exp(self.zone_log_sigma[:, 1].float()).clamp(0.05, 0.60)[:, None, None]
        log_g = -0.5 * (((gy[None] - cy) / sy) ** 2 + ((gx[None] - cx) / sx) ** 2)
        return log_g.flatten(1)                                                     # (Z, H*W)

    def forward(self, f_map):
        # f_map: (B, D, H, W)
        b, d, h, w = f_map.shape
        k = F.normalize(self.key_proj(f_map).flatten(2).transpose(1, 2).float(), p = 2, dim = -1, eps = 1e-6)  # (B, L, D)
        q = F.normalize(self.zone_queries.float(), p = 2, dim = -1, eps = 1e-6)                                 # (Z, D)
        v = self.val_proj(f_map).flatten(2).transpose(1, 2)                                                     # (B, L, D)

        tau = F.softplus(self.zone_temp.float()).clamp(max = 20.0)
        logits = torch.einsum("bld,zd->bzl", k, q) * tau
        if self.use_spatial_prior:
            logits = logits + F.softplus(self.prior_weight.float()) * self._gaussian_log_prior(h, w, f_map.device)[None, :, :]

        attn = F.softmax(logits, dim = -1)                                          # (B, Z, L)
        z_mean = torch.einsum("bzl,bld->bzd", attn.to(v.dtype), v)                  # (B, Z, D)
        # Soft peak readout inside each zone (sharpens focal lesions inside regional zones)
        attn_sharp = F.softmax(logits * 2.5, dim = -1)
        z_peak = torch.einsum("bzl,bld->bzd", attn_sharp.to(v.dtype), v)            # (B, Z, D)
        zones = self.zone_fuse(torch.cat([z_mean, z_peak], dim = -1))               # (B, 8, D)

        if not self.use_contralateral:
            return zones                                                            # (B, 8, D)

        # Pair homologous lung zones: (0:RU, 1:LU), (2:RM, 3:LM), (4:RL, 5:LL)
        right = zones[:, (0, 2, 4), :]                                              # (B, 3, D)
        left = zones[:, (1, 3, 5), :]                                               # (B, 3, D)
        # Signed & absolute asymmetry cues + bilateral average
        asym = self.asym_proj(self.asym_norm(left - right))                         # (B, 3, D)
        sym = self.sym_proj(self.sym_norm(0.5 * (left + right)))                    # (B, 3, D)
        return torch.cat([zones, asym, sym], dim = 1)                               # (B, 14, D)


class AnatoGraphMambaCXR(nn.Module):
    def __init__(
        self,
        num_classes,
        dim = 256,
        use_contralateral = True,
        use_spatial_prior = True,
        stitch_init = "lstsq",
        pinned_sha256 = None,
        grad_checkpoint = False,
        pretrained = True,
        init_from = None,
        drop_path_rate = 0.0,
        dropout = 0.1,
    ):
        super().__init__()
        pinned_sha256 = dict(pinned_sha256 or {})
        if VMAMBA_SOURCE.name in pinned_sha256 and vmx.sha256_file(VMAMBA_SOURCE) != pinned_sha256[VMAMBA_SOURCE.name]:
            raise RuntimeError(f"{VMAMBA_SOURCE}: SHA-256 mismatch")

        self.backbone = stx.StitchCXR(
            num_classes,
            layout = "ccmm",
            stitch_init = stitch_init,
            pinned_sha256 = pinned_sha256,
            grad_checkpoint = grad_checkpoint,
            pretrained = bool(pretrained) and init_from is None,
            drop_path_rate = drop_path_rate,
        )
        self.backbone.classifier = nn.Identity()

        # Multi-scale stride-16 fusion of CNN stage 2 + Mamba stage 3 + Mamba stage 4
        self.proj2 = nn.Sequential(nn.Conv2d(192, dim, 1, bias = False), LayerNorm2d(dim))
        self.proj3 = nn.Sequential(nn.Conv2d(384, dim, 1, bias = False), LayerNorm2d(dim))
        self.proj4 = nn.Sequential(nn.Conv2d(768, dim, 1, bias = False), LayerNorm2d(dim))
        self.fuse_s2 = nn.Sequential(nn.Conv2d(2 * dim, dim, 1, bias = False), LayerNorm2d(dim))

        # Anatomical Zone + Contralateral Comparison module
        self.anato = ContentAdaptiveAnatoZoneModule(dim = dim, use_contralateral = use_contralateral, use_spatial_prior = use_spatial_prior)

        # Inter-Zone Anatomical Graph Self-Attention (1-layer symmetric SDPA) + Disease Cross-Attention (SDPA)
        self.heads = 4
        self.head_dim = dim // self.heads
        self.attn_drop = float(dropout)
        self.zone_norm = nn.LayerNorm(dim)
        self.zone_qkv = nn.Linear(dim, 3 * dim)
        self.zone_proj = nn.Linear(dim, dim)
        self.zone_gamma = nn.Parameter(torch.full((dim,), 0.1))

        self.disease_queries = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.dq_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.dx_proj = nn.Linear(dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.class_weight = nn.Parameter(torch.randn(num_classes, dim) * (dim ** -0.5))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

        self.classifier_gap = nn.Linear(768, num_classes)
        self.anato_gamma = nn.Parameter(torch.full((num_classes,), 0.25))

        self.PRETRAINED_MODULES = ("backbone",)

        if init_from is not None:
            saved = load_torch(init_from)
            self.load_state_dict(saved["model_state_dict"], strict = True)

    def no_weight_decay(self):
        base = {f"backbone.{n}" for n in self.backbone.no_weight_decay()}
        extra = {name for name, _ in self.named_parameters() if name.rsplit(".", 1)[-1] in (
            "zone_centers", "zone_log_sigma", "prior_weight", "zone_queries", "zone_temp", "zone_gamma", "disease_queries", "anato_gamma"
        )}
        return base | extra

    def forward(self, x):
        # Extract multi-scale features from CNN stages 1-2 and Mamba stages 3-4
        f1 = self.backbone.stage(0, x)
        f2 = self.backbone.stage(1, f1)
        s2 = self.backbone.stitches["1"](f2)
        f3 = self.backbone.stage(2, s2)
        f4 = self.backbone.stage(3, f3)

        # Stage-4 pretrained GAP anchor
        head = self.backbone.mamba.classifier
        f4_normed = head.permute(head.norm(f4))
        g_base = head.flatten(head.avgpool(f4_normed))
        logits_gap = self.classifier_gap(g_base)

        # Multi-scale stride-16 anatomical feature map
        p4 = self.proj4(f4_normed)
        p3 = self.proj3(f3) + upsample2x(p4)
        p2 = self.proj2(f2)
        p2_down = torch.cat([F.max_pool2d(p2, 2, 2), F.avg_pool2d(p2, 2, 2)], dim = 1)
        f_fuse = p3 + self.fuse_s2(p2_down)                                          # (B, D, H/16, W/16)

        # Extract 14 anatomical zone + contralateral asymmetry/symmetry tokens
        anato_tokens = self.anato(f_fuse)                                           # (B, Z', D)
        b, z_len, d = anato_tokens.shape
        zg_in = self.zone_norm(anato_tokens)
        zq, zk, zv = self.zone_qkv(zg_in).view(b, z_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        z_scores = torch.matmul(zq.float(), zk.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        z_attn = F.dropout(F.softmax(z_scores, dim = -1), p = self.attn_drop, training = self.training)
        zg_out = torch.matmul(z_attn.to(zv.dtype), zv)
        anato_tokens = anato_tokens + self.zone_gamma * self.zone_proj(zg_out.transpose(1, 2).reshape(b, z_len, d))

        # Disease queries attend to refined anatomical & contralateral zone graph
        dq = self.disease_queries.unsqueeze(0).expand(b, -1, -1)
        c_len = dq.size(1)
        q = self.dq_proj(self.q_norm(dq)).view(b, c_len, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.kv_norm(anato_tokens)).view(b, z_len, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        d_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        d_attn = F.dropout(F.softmax(d_scores, dim = -1), p = self.attn_drop, training = self.training)
        d_out = torch.matmul(d_attn.to(v.dtype), v)
        d_out = self.dx_proj(d_out.transpose(1, 2).reshape(b, c_len, d))
        d_out = self.drop(self.out_norm(dq + d_out))
        logits_anato = (d_out * self.class_weight[None, :, :]).sum(dim = -1) + self.class_bias

        return logits_gap + self.anato_gamma[None, :] * logits_anato

    def uncounted_flops(self, height, width):
        return self.backbone.uncounted_flops(height, width)
