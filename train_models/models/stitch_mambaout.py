# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import timm
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import config
import models.stitch_cxr as stx
from models.vmamba_cxr import sha256_file
from utilities.file import load_torch

# ============================================================
# ConvNeXt-MambaOut CXR (ccoo): đối chứng quy kết của ccmm (prereg/analysis_plan.md mục 7, dòng 2026-11-21 21:20, phương án A3)
# Mục tiêu: Tách phần lợi thế của ccmm do SSM với phần do khối gated tiền huấn luyện. Giữ nguyên thân CNN, lớp nối và cách ghép của ccmm,
# chỉ thay stage 3-4 VMamba-T bằng stage 3-4 MambaOut-T: cùng khối Gated CNN nhưng bỏ hẳn SSM (Yu & Wang, CVPR 2025; ImageNet-1k 82,7%,
# ConvNeXt-T 82,1%). ccmm − ccoo > 0 rõ ràng --> SSM đóng góp thực chất; ≈ 0 --> lợi thế đến từ khối gated tiền huấn luyện
#
# Kiến trúc (512 px):
#   1. Stem + stage 1-2 của ConvNeXt-T --> (b, 192, 64, 64)
#   2. Lớp nối 1 x 1 c --> o (bình phương tối thiểu, analysis/fit_stitch_mambaout.py) rồi đổi NCHW --> NHWC (MambaOut làm việc ở NHWC)
#   3. Stage 3-4 của MambaOut-T (timm mambaout_tiny.in1k): downsample + 9 khối Gated CNN (384 kênh), downsample + 3 khối (576 kênh)
#   4. Đầu MlpHead tiền huấn luyện của MambaOut-T, bỏ lớp fc ImageNet: GAP --> LayerNorm 576 --> Linear 576-2304 --> GELU --> LayerNorm 2304 --> Linear 14 lớp
#   Khác ccmm về số tham số (khoảng 24 triệu so với 29,6 triệu): ghi kèm khi báo cáo
#
# pinned_sha256 (models/run_hybrid.py tự điền): SHA-256 tệp lớp nối; trọng số ImageNet do timm quản lý như ConvNeXt-T

MODEL_NAME = "ConvNeXt-MambaOut CXR"
LAYOUT = "ccoo"
MAMBAOUT_WEIGHTS = "mambaout_tiny.in1k"
CHANNELS = (96, 192, 384, 576)                  # Số kênh sau stage 1-4 của MambaOut-T; stage 1-2 trùng ConvNeXt-T nên ghép được sau stage 2
BOUNDARY = 1                                    # Ranh giới c --> o sau stage 2 (chỉ số stage 0-3)
FEATURES = 2304                                 # Đầu ra pre_logits của MlpHead (4 x 576)


# ============================================================
# Tên mô hình theo độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả)
def model_name(size = None):
    return f"{MODEL_NAME} {LAYOUT} {size or config.IMAGE_SIZE}px"


# Tệp lớp nối c --> o sau stage 2 (pretrained/stitch/stitch_c2o_stage2.pt)
# Trả về: Path
def stitch_path():
    return stx.stitch_path(LAYOUT[BOUNDARY], LAYOUT[BOUNDARY + 1], BOUNDARY)


# ============================================================
# Mô hình đầy đủ
class StitchMambaOutCXR(nn.Module):
    def __init__(self, num_classes, stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, pretrained = True, init_from = None, drop_path_rate = 0.0):
        super().__init__()

        # Kiểm tra cách khởi tạo lớp nối
        if stitch_init not in stx.STITCH_INITS:
            raise ValueError(f"stitch_init '{stitch_init}' không hợp lệ: {list(stx.STITCH_INITS)}")
        pinned_sha256 = dict(pinned_sha256 or {})
        self.grad_checkpoint = bool(grad_checkpoint)
        load_imagenet = bool(pretrained) and init_from is None

        # 1. ConvNeXt-T chỉ giữ stem + stage 1-2; MambaOut-T chỉ giữ stage 3-4 và MlpHead (num_classes = 0: bỏ fc ImageNet)
        self.cnn = timm.create_model("convnext_tiny.fb_in1k", pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate)
        for stage in range(BOUNDARY + 1, len(CHANNELS)):
            self.cnn.stages[stage] = nn.Identity()
        self.cnn.head = nn.Identity()
        self.mambaout = timm.create_model(MAMBAOUT_WEIGHTS, pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate)
        self.mambaout.stem = nn.Identity()
        for stage in range(BOUNDARY + 1):
            self.mambaout.stages[stage] = nn.Identity()

        # 2. Lớp nối c --> o
        channels = CHANNELS[BOUNDARY]
        stitch = nn.Conv2d(channels, channels, kernel_size = 1)
        with torch.no_grad():
            stitch.weight.copy_(torch.eye(channels).view(channels, channels, 1, 1))
            stitch.bias.zero_()
        if stitch_init == "lstsq" and load_imagenet:
            self.load_stitch(stitch, pinned_sha256)
        self.stitches = nn.ModuleDict({str(BOUNDARY): stitch})

        # 3. Đầu phân loại
        self.classifier = nn.Linear(FEATURES, num_classes)

        # 4. Nhóm LR backbone (training/optimizer.py): hai backbone và lớp nối; đầu phân loại là nhóm lớp mới
        self.PRETRAINED_MODULES = ("cnn", "mambaout", "stitches")

        # 5. Khởi tạo từ best_model.pt của chính mô hình này
        if init_from is not None:
            self.load_state_dict(load_torch(init_from)["model_state_dict"], strict = True)

    # Nạp nghiệm bình phương tối thiểu của lớp nối; pinned rỗng thì không kiểm tra SHA-256 (dùng tay / kiểm thử)
    def load_stitch(self, stitch, pinned):
        path = stitch_path()
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}: chạy analysis/fit_stitch_mambaout.py trước, hoặc dùng stitch_init = 'identity'")
        if pinned and sha256_file(path) != pinned.get(path.name):
            raise RuntimeError(f"{path}: SHA-256 khác bản đã ghim trong model_kwargs")
        saved = torch.load(path, map_location = "cpu", weights_only = True)
        with torch.no_grad():
            stitch.weight.copy_(saved["weight"].view_as(stitch.weight))
            stitch.bias.copy_(saved["bias"])

    # Một stage của MambaOut-T trên tensor NHWC: downsample rồi các khối Gated CNN; gradient checkpointing từng khối khi huấn luyện
    def stage(self, index, x):
        stage = self.mambaout.stages[index]
        x = stage.downsample(x)
        for block in stage.blocks:
            x = checkpoint(block, x, use_reentrant = False) if self.grad_checkpoint and self.training and torch.is_grad_enabled() else block(x)
        return x

    # Đặc trưng sau MlpHead (b, 2304)
    def features(self, x):
        x = self.cnn.stem(x)
        for stage in range(BOUNDARY + 1):
            x = self.cnn.stages[stage](x)
        x = self.stitches[str(BOUNDARY)](x).permute(0, 2, 3, 1)                      # NCHW (ConvNeXt) --> NHWC (MambaOut)
        for stage in range(BOUNDARY + 1, len(CHANNELS)):
            x = self.stage(stage, x)
        return self.mambaout.head(x)

    def forward(self, x):
        return self.classifier(self.features(x))
