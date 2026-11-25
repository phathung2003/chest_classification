# ============================================================
# MS-CSG-Mamba: Multi-Scale Cross-Stage Gated CNN-Mamba Pyramid with
# Scale-Adaptive Class-Specific Residual Attention & Label-Graph Refinement
#
# Architectural Paradigm (Independent Proposal 1):
#   1. High-Res Local CNN Encoder (ConvNeXt-T / ConvNeXt-V2-T Stages 1-2, stride 4 & 8)
#   2. Context-Preserving Spatial Stitch (CP-Stitch): ridge-aligned 1x1 core +
#      multi-dilation (d=1, d=2) depthwise spatial context bridge to recover missing
#      neighborhood variance at the CNN -> Mamba transition (fixing ccmm's R^2=0.51 bottleneck)
#   3. Global Long-Range SSM Encoder (VMamba-T Stages 3-4, stride 16 & 32, 4-way SS2D)
#   4. Top-Down Mamba-to-CNN Gated Feature Pyramid (M2C-FPN): Mamba Stage 3-4 semantic
#      context gates crisp CNN Stage 2 (64x64) features + detail-preserving Max+Avg pooling
#   5. Scale-Adaptive Class-Specific Residual Attention + Symmetric Label-Graph Head (SAC-LG):
#      order-invariant per-disease spatial attention across fine (32x32) & coarse (16x16) scales,
#      learnable per-disease scale gate pi_c, and symmetric 14-class residual self-attention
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
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import config
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from utilities.file import load_torch

MODEL_NAME = "MS-CSG-Mamba CXR"
CHANNELS = (96, 192, 384, 768)
VMAMBA_SOURCE = Path(vmx.__file__).resolve()

# Xương sống của mô hình (prereg mục 7, dòng 2026-11-25 13:58): ccmm = ConvNeXt-T stage 1-2 + VMamba-T stage 3-4 (MS-CSG-Mamba);
# mmmm = VMamba-T đủ 4 stage, cccc = ConvNeXt-T đủ 4 stage: hai đối chứng gắn CÙNG nhánh FPN + đầu đọc SAC-LG, không có lớp nối
LAYOUTS = ("ccmm", "mmmm", "cccc")


def model_name(variant = "full", size = None):
    return f"{MODEL_NAME} {variant} {size or config.IMAGE_SIZE}px"


# Deterministic 2x nearest upsampling via expand + reshape (CUDA deterministic backward safe)
def upsample2x(x):
    b, c, h, w = x.shape
    return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


# Channel-first LayerNorm2d implemented via GroupNorm(1, C) for NCHW tensors
class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps = 1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels, eps = eps)

    def forward(self, x):
        return self.norm(x)


# ============================================================
# 1. Context-Preserving Spatial Stitch (CP-Stitch)
# Combines ridge-aligned 1x1 linear core with a multi-dilation 3x3 depthwise residual bridge.
# ============================================================
# Cầu ngữ cảnh: DW 3x3 (d = 1, d = 2) --> LayerNorm2d --> GELU --> 1x1, khởi tạo nhỏ để bước 0 gần trùng lõi ridge
class ContextBridge(nn.Module):
    def __init__(self, channels, bridge_init_scale = 1e-3):
        super().__init__()
        self.dw_local = nn.Conv2d(channels, channels, kernel_size = 3, padding = 1, groups = channels, bias = False)
        self.dw_dilated = nn.Conv2d(channels, channels, kernel_size = 3, padding = 2, dilation = 2, groups = channels, bias = False)
        self.norm = LayerNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size = 1, bias = True)
        # Small non-zero init preserves step-0 alignment (~0.9999 cosine) while giving immediate gradient to dw convs
        nn.init.normal_(self.pw.weight, mean = 0.0, std = bridge_init_scale / math.sqrt(channels))
        nn.init.zeros_(self.pw.bias)

    def forward(self, x):
        return self.pw(F.gelu(self.norm(self.dw_local(x) + self.dw_dilated(x))))


class ContextPreservingStitch(nn.Module):
    def __init__(self, channels, use_context_bridge = True, bridge_init_scale = 1e-3):
        super().__init__()
        self.use_context_bridge = bool(use_context_bridge)
        self.core = nn.Conv2d(channels, channels, kernel_size = 1)
        with torch.no_grad():
            self.core.weight.copy_(torch.eye(channels).view(channels, channels, 1, 1))
            self.core.bias.zero_()
        self.bridge = ContextBridge(channels, bridge_init_scale) if self.use_context_bridge else None

    def load_ridge(self, path, pinned = None):
        if not path.is_file():
            raise FileNotFoundError(f"Missing ridge stitch checkpoint: {path}")
        if pinned and vmx.sha256_file(path) != pinned.get(path.name):
            raise RuntimeError(f"{path}: SHA-256 mismatch against pinned_sha256")
        saved = torch.load(path, map_location = "cpu", weights_only = True)
        with torch.no_grad():
            self.core.weight.copy_(saved["weight"].view_as(self.core.weight))
            self.core.bias.copy_(saved["bias"])

    def forward(self, x):
        out = self.core(x)
        return out + self.bridge(x) if self.bridge is not None else out


# ============================================================
# 2. Top-Down Mamba-to-CNN Gated Feature Pyramid (M2C-FPN)
# Modulates stride-8 CNN features with Mamba global semantics and fuses into stride-16 fine map.
# ============================================================
class MambaToCNNGatedPyramid(nn.Module):
    def __init__(self, c2 = 192, c3 = 384, c4 = 768, dim = 256):
        super().__init__()
        self.proj4 = nn.Sequential(nn.Conv2d(c4, dim, 1, bias = False), LayerNorm2d(dim))
        self.proj3 = nn.Sequential(nn.Conv2d(c3, dim, 1, bias = False), LayerNorm2d(dim))
        self.proj2 = nn.Sequential(nn.Conv2d(c2, dim, 1, bias = False), LayerNorm2d(dim))

        # Top-down semantic spatial-channel gate from stride-16 Mamba onto stride-8 CNN
        self.gate2 = nn.Conv2d(dim, dim, kernel_size = 1)
        nn.init.zeros_(self.gate2.bias)

        # Detail-preserving Max+Avg pooling fusion from stride-8 (64x64) -> stride-16 (32x32)
        self.fuse_s2 = nn.Sequential(nn.Conv2d(2 * dim, dim, kernel_size = 1, bias = False), LayerNorm2d(dim))
        self.refine_fine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size = 3, padding = 1, groups = dim, bias = False),
            LayerNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size = 1, bias = False),
            LayerNorm2d(dim),
        )

    def forward(self, f2_cnn, f3_ssm, f4_normed):
        p4 = self.proj4(f4_normed)                                          # (B, D, H/32, W/32)
        p3 = self.proj3(f3_ssm) + upsample2x(p4)                            # (B, D, H/16, W/16)

        # Semantic gate modulates fine CNN features (1 + sigmoid in (1, 2) preserves gradient & detail)
        g2 = torch.sigmoid(self.gate2(upsample2x(p3)))                      # (B, D, H/8, W/8)
        p2 = self.proj2(f2_cnn) * (1.0 + g2)                                # (B, D, H/8, W/8)

        # Max+Avg preserves micro-nodule peaks and diffuse parenchyma simultaneously
        p2_down = torch.cat([F.max_pool2d(p2, 2, 2), F.avg_pool2d(p2, 2, 2)], dim = 1)
        f_fine = p3 + self.fuse_s2(p2_down)
        f_fine = f_fine + self.refine_fine(f_fine)                          # (B, D, H/16, W/16)
        return f_fine, p4


# ============================================================
# 3. Order-Invariant Scale-Adaptive Class-Specific Residual Attention + Label-Graph Head
# ============================================================
class ClassSpatialAttentionPool(nn.Module):
    def __init__(self, num_classes, dim, init_temp = 4.0):
        super().__init__()
        self.key_proj = nn.Linear(dim, dim, bias = False)
        self.val_proj = nn.Linear(dim, dim, bias = False)
        self.queries = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        # Learnable per-class temperature via softplus -> strictly positive, bounded cosine logits in [-tau, tau]
        inv_sp = math.log(math.expm1(init_temp))
        self.temp_raw = nn.Parameter(torch.full((num_classes,), inv_sp))

    def forward(self, tokens):
        # tokens: (B, L, D)
        k = F.normalize(self.key_proj(tokens).float(), p = 2, dim = -1, eps = 1e-6)
        q = F.normalize(self.queries.float(), p = 2, dim = -1, eps = 1e-6)          # (C, D)
        v = self.val_proj(tokens)                                                    # (B, L, D)
        tau = F.softplus(self.temp_raw.float()).clamp(max = 30.0)                   # (C,)
        scores = torch.einsum("bld,cd->bcl", k, q) * tau[None, :, None]             # (B, C, L)
        attn = F.softmax(scores, dim = -1)                                          # (B, C, L)
        pooled = torch.einsum("bcl,bld->bcd", attn.to(v.dtype), v)                  # (B, C, D)
        return pooled, attn


class SymmetricLabelGraph(nn.Module):
    def __init__(self, dim, heads = 4, dropout = 0.1, init_scale = 0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )
        self.gamma1 = nn.Parameter(torch.full((dim,), init_scale))
        self.gamma2 = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x):
        # x: (B, C, D) -- strictly permutation-equivariant across all C disease classes
        b, c, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, c, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.dropout(F.softmax(scores, dim = -1), p = self.dropout, training = self.training)
        attn_out = torch.matmul(attn.to(v.dtype), v)
        attn_out = self.proj(attn_out.transpose(1, 2).reshape(b, c, d))
        x = x + self.gamma1 * attn_out
        x = x + self.gamma2 * self.ffn(self.norm2(x))
        return x


class ScaleAdaptiveClassHead(nn.Module):
    def __init__(self, num_classes, dim = 256, use_fine = True, use_label_graph = True, dropout = 0.1):
        super().__init__()
        self.use_fine = bool(use_fine)
        self.use_label_graph = bool(use_label_graph)

        self.pool_coarse = ClassSpatialAttentionPool(num_classes, dim)
        if self.use_fine:
            self.pool_fine = ClassSpatialAttentionPool(num_classes, dim)
            # Initialize per-class fine-scale gate pi_c = sigmoid(-0.85) ~ 0.30 (non-zero -> immediate fine gradient!)
            self.scale_logit = nn.Parameter(torch.full((num_classes,), -0.85))
        if self.use_label_graph:
            self.label_graph = SymmetricLabelGraph(dim, heads = 4, dropout = dropout)

        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.class_weight = nn.Parameter(torch.randn(num_classes, dim) * (dim ** -0.5))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def scale_weights(self):
        if not self.use_fine:
            return None
        return torch.sigmoid(self.scale_logit)

    def forward(self, f_fine, p4):
        # p4: (B, D, H/32, W/32), f_fine: (B, D, H/16, W/16) or None
        tok_coarse = p4.flatten(2).transpose(1, 2)
        e_coarse, _ = self.pool_coarse(tok_coarse)                                  # (B, C, D)
        if self.use_fine and f_fine is not None:
            tok_fine = f_fine.flatten(2).transpose(1, 2)
            e_fine, _ = self.pool_fine(tok_fine)                                    # (B, C, D)
            pi = torch.sigmoid(self.scale_logit)[None, :, None]                     # (1, C, 1)
            emb = pi * e_fine + (1.0 - pi) * e_coarse
        else:
            emb = e_coarse

        if self.use_label_graph:
            emb = self.label_graph(emb)

        emb = self.drop(self.norm(emb))
        return (emb * self.class_weight[None, :, :]).sum(dim = -1) + self.class_bias


# ============================================================
# Full Model: MS-CSG-Mamba
# ============================================================
class MSCSGMambaCXR(nn.Module):
    def __init__(
        self,
        num_classes,
        cnn_backbone = "convnext_tiny.fb_in1k",
        layout = "ccmm",
        pyramid_dim = 256,
        use_cp_stitch = True,
        use_m2c_fpn = True,
        use_sac_head = True,
        use_label_graph = True,
        stitch_init = "lstsq",
        pinned_sha256 = None,
        grad_checkpoint = False,
        pretrained = True,
        init_from = None,
        drop_path_rate = 0.0,
        dropout = 0.1,
    ):
        super().__init__()
        if stitch_init not in stx.STITCH_INITS:
            raise ValueError(f"stitch_init must be in {stx.STITCH_INITS}, got {stitch_init!r}")

        # Kiểm tra: layout hợp lệ; CP-Stitch chỉ có ở ranh giới CNN --> Mamba của layout ccmm
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be in {LAYOUTS}, got {layout!r}")
        if layout != "ccmm" and use_cp_stitch:
            raise ValueError(f"layout {layout!r} has no CNN -> Mamba boundary: use_cp_stitch must be False")
        pinned_sha256 = dict(pinned_sha256 or {})
        if VMAMBA_SOURCE.name in pinned_sha256 and vmx.sha256_file(VMAMBA_SOURCE) != pinned_sha256[VMAMBA_SOURCE.name]:
            raise RuntimeError(f"{VMAMBA_SOURCE}: SHA-256 mismatch")

        self.cnn_backbone_name = cnn_backbone
        self.layout = layout
        self.use_cp_stitch = bool(use_cp_stitch)
        self.use_m2c_fpn = bool(use_m2c_fpn)
        self.use_sac_head = bool(use_sac_head)
        self.use_label_graph = bool(use_label_graph)
        self.grad_checkpoint = bool(grad_checkpoint)
        load_imagenet = bool(pretrained) and init_from is None

        # 1. Pretrained CNN: stage 1-2 (ccmm) hoặc đủ 4 stage và đầu GAP + LayerNorm của timm như models/convnext_tiny.py (cccc)
        if layout in ("ccmm", "cccc"):
            self.cnn = timm.create_model(cnn_backbone, pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate)
            if layout == "ccmm":
                self.cnn.stages[2] = nn.Identity()
                self.cnn.stages[3] = nn.Identity()
                self.cnn.head = nn.Identity()

        # 2. Pretrained VMamba-T: stage 3-4 (ccmm) hoặc đủ 4 stage như models/vmamba_cxr.py vm_ras (mmmm)
        if layout in ("ccmm", "mmmm"):
            self.mamba = vmx.VMambaCXR(num_classes, mixer = "vm_ras", pretrained = load_imagenet, drop_path_rate = drop_path_rate).backbone
            if layout == "ccmm":
                self.mamba.patch_embed = nn.Identity()
                self.mamba.layers[0].blocks = nn.Identity()
                self.mamba.layers[0].downsample = nn.Identity()
                self.mamba.layers[1].blocks = nn.Identity()

        # 3. Lớp nối sau stage 2 (chỉ ccmm): lõi 1x1 nạp nghiệm ridge, học ở LR backbone như lớp nối của ccmm (khối "stitch");
        #    cầu ngữ cảnh khởi tạo mới là khối riêng "stitch_bridge" để học ở LR lớp mới (sửa 25/11: trước đây nằm trong "stitch")
        if layout == "ccmm":
            self.stitch = ContextPreservingStitch(CHANNELS[1], use_context_bridge = False)
            if stitch_init == "lstsq" and load_imagenet:
                path = stx.stitch_path("c", "m", 1)
                if path.is_file():
                    self.stitch.load_ridge(path, pinned_sha256)
            if self.use_cp_stitch:
                self.stitch_bridge = ContextBridge(CHANNELS[1])

        # 4. Pretrained-space GAP anchor classifier
        self.classifier_gap = nn.Linear(CHANNELS[-1], num_classes)

        # 5. Multi-Scale Pyramid + Scale-Adaptive Class-Specific Head
        if self.use_sac_head:
            if self.use_m2c_fpn:
                self.fpn = MambaToCNNGatedPyramid(CHANNELS[1], CHANNELS[2], CHANNELS[3], dim = pyramid_dim)
            else:
                self.coarse_proj = nn.Sequential(nn.Conv2d(CHANNELS[3], pyramid_dim, 1, bias = False), LayerNorm2d(pyramid_dim))
            self.sac_head = ScaleAdaptiveClassHead(
                num_classes,
                dim = pyramid_dim,
                use_fine = self.use_m2c_fpn,
                use_label_graph = self.use_label_graph,
                dropout = dropout,
            )
            # Non-zero per-class fusion weight (0.25) guarantees strong gradient from step 0 (avoids v2 dead-branch trap)
            self.head_gamma = nn.Parameter(torch.full((num_classes,), 0.25))
        elif self.use_m2c_fpn:
            # Ablation mode: M2C-FPN + simple multi-scale GAP (no SAC head)
            self.fpn = MambaToCNNGatedPyramid(CHANNELS[1], CHANNELS[2], CHANNELS[3], dim = pyramid_dim)
            self.classifier_fpn = nn.Linear(pyramid_dim, num_classes)
            self.head_gamma = nn.Parameter(torch.full((num_classes,), 0.25))

        # Parameter LR groups: pretrained backbones + ridge stitch core at backbone LR; new FPN/head/bridge at head LR
        self.PRETRAINED_MODULES = {"ccmm": ("cnn", "mamba", "stitch"), "mmmm": ("mamba",), "cccc": ("cnn",)}[layout]

        if init_from is not None:
            saved = load_torch(init_from)
            self.load_state_dict(saved["model_state_dict"], strict = True)

    def no_weight_decay(self):
        exempt_suffixes = ("A_logs", "Ds", "dt_projs_bias", "queries", "temp_raw", "scale_logit", "head_gamma", "gamma1", "gamma2")
        return {name for name, _ in self.named_parameters() if name.rsplit(".", 1)[-1] in exempt_suffixes}

    # Một stage VMamba (0-3): stage 0 bắt đầu từ patch embed, stage sau từ downsample của stage trước (như models/stitch_cxr.py)
    def _run_mamba_stage(self, stage_idx, x):
        layers = self.mamba.layers
        x = self.mamba.patch_embed(x) if stage_idx == 0 else layers[stage_idx - 1].downsample(x)
        for block in layers[stage_idx].blocks:
            x = checkpoint(block, x, use_reentrant = False) if self.grad_checkpoint and self.training and torch.is_grad_enabled() else block(x)
        return x

    def forward_stages(self, x):
        # step Stage 1-2: VMamba-T (mmmm) hoặc CNN (ccmm, cccc)
        if self.layout == "mmmm":
            f1 = self._run_mamba_stage(0, x)                                # (B, 96, H/4, W/4)
            f2 = self._run_mamba_stage(1, f1)                               # (B, 192, H/8, W/8)
        else:
            f1 = self.cnn.stages[0](self.cnn.stem(x))                       # (B, 96, H/4, W/4)
            f2 = self.cnn.stages[1](f1)                                     # (B, 192, H/8, W/8)

        # step Stage 3-4: CNN (cccc) hoặc VMamba-T, ở ccmm qua lớp nối (lõi ridge + cầu ngữ cảnh)
        if self.layout == "cccc":
            f3 = self.cnn.stages[2](f2)                                     # (B, 384, H/16, W/16)
            f4 = self.cnn.stages[3](f3)                                     # (B, 768, H/32, W/32)
            return f1, f2, f3, f4
        s2 = f2
        if self.layout == "ccmm":
            s2 = self.stitch(f2)                                            # (B, 192, H/8, W/8)
            if self.use_cp_stitch:
                s2 = s2 + self.stitch_bridge(f2)
        f3 = self._run_mamba_stage(2, s2)                                   # (B, 384, H/16, W/16)
        f4 = self._run_mamba_stage(3, f3)                                   # (B, 768, H/32, W/32)
        return f1, f2, f3, f4

    def forward(self, x):
        _, f2, f3, f4 = self.forward_stages(x)

        # step Đặc trưng stage 4 đã chuẩn hóa (cho FPN / đầu đọc) và vector GAP (đầu neo)
        if self.layout == "cccc":
            f4 = self.cnn.norm_pre(f4)
            f4_normed = self.cnn.head.norm(f4)                              # LayerNorm theo kênh tại từng vị trí: (B, 768, H/32, W/32)
            g_base = self.cnn.head(f4)                                      # GAP rồi LayerNorm như ConvNeXt-T gốc: (B, 768)
        else:
            head = self.mamba.classifier                                    # VMamba Stage 4 pretrained LayerNorm2d -> GAP anchor
            f4_normed = head.permute(head.norm(f4))                         # (B, 768, H/32, W/32)
            g_base = head.flatten(head.avgpool(f4_normed))                  # (B, 768)
        logits_gap = self.classifier_gap(g_base)                            # (B, C)

        if self.use_sac_head:
            if self.use_m2c_fpn:
                f_fine, p4 = self.fpn(f2, f3, f4_normed)
            else:
                f_fine, p4 = None, self.coarse_proj(f4_normed)
            logits_sac = self.sac_head(f_fine, p4)
            return logits_gap + self.head_gamma[None, :] * logits_sac

        if self.use_m2c_fpn:
            f_fine, _ = self.fpn(f2, f3, f4_normed)
            logits_fpn = self.classifier_fpn(f_fine.mean(dim = (2, 3)))
            return logits_gap + self.head_gamma[None, :] * logits_fpn

        return logits_gap

    def uncounted_flops(self, height, width):
        total = 0
        for stage in {"ccmm": (2, 3), "mmmm": (0, 1, 2, 3), "cccc": ()}[self.layout]:
            tokens = (height // (4 * 2 ** stage)) * (width // (4 * 2 ** stage))
            total += sum(9 * tokens * block.op.k_group * block.op.d_inner * block.op.d_state for block in self.mamba.layers[stage].blocks)
        return total
