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

import config
from utilities.file import load_torch

# ============================================================
# Đối chứng toàn backbone ngày 30/11 (prereg/analysis_plan.md mục 7, dòng 2026-12-02 12:22)
# Mục tiêu: Thêm ba backbone tiền huấn luyện ImageNet-1k cùng cỡ làm đối chứng của ccmm, chạy bằng đúng công thức chung:
#   coatnet0   : CoAtNet-0 nguyên bản (lai CNN-Transformer có sẵn; cặp ccaa - CoAtNet-0 song song với ccmm - MambaVision-T)
#   mambaout_t : MambaOut-Tiny (Gated CNN, không SSM, cả backbone)
#   swin_t     : Swin-T (Transformer thuần; ở 512 px dùng cửa sổ 8 để chia hết bản đồ 128 / 64 / 32 / 16, timm nội suy bảng bias vị trí)
#
# Kiến trúc: backbone timm (num_classes = 0, giữ pooling và tiền logit của chính mô hình) --> Linear 14 lớp
#   ** Ảnh vào đã chuẩn hóa mean / std ImageNet như mọi mô hình; mô hình nào tiền huấn luyện với mean / std khác (CoAtNet-0: 0,5)
#      thì đổi lại bên trong forward bằng phép affine theo kênh, không đổi pipeline dữ liệu
#   ** Nhóm LR: backbone (1e-4) / đầu phân loại (x m, nhóm lớp mới)

MODEL_NAME = "CXR baseline"
ARCHITECTURES = {                                                    # Tên dòng lệnh --> (tên hiển thị, trọng số timm, tham số dựng thêm)
    "coatnet0"   : ("CoAtNet-0", "coatnet_0_rw_224.sw_in1k", {"img_size": None}),
    "mambaout_t" : ("MambaOut-T", "mambaout_tiny.in1k", {}),
    "swin_t"     : ("Swin-T", "swin_tiny_patch4_window7_224.ms_in1k", {"img_size": None, "window_size": 8}),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# Tên mô hình theo độ phân giải (dùng làm tên thư mục kết quả), ví dụ "CoAtNet-0 CXR baseline 512px"
def model_name(arch, size = None):
    return f"{ARCHITECTURES[arch][0]} {MODEL_NAME} {size or config.IMAGE_SIZE}px"


# ============================================================
# Mô hình đầy đủ
class TimmBaselineCXR(nn.Module):
    def __init__(self, num_classes, arch, pretrained = True, grad_checkpoint = False, drop_path_rate = 0.0, init_from = None, image_size = None):
        super().__init__()

        # Kiểm tra tên kiến trúc
        if arch not in ARCHITECTURES:
            raise ValueError(f"arch '{arch}' không hợp lệ: {list(ARCHITECTURES)}")
        _, weights, extra = ARCHITECTURES[arch]
        extra = {key: (int(image_size or config.IMAGE_SIZE) if key == "img_size" else value) for key, value in extra.items()}

        # 1. Backbone timm, bỏ lớp fc ImageNet (num_classes = 0: đầu ra là đặc trưng sau pooling / tiền logit)
        self.backbone = timm.create_model(weights, pretrained = bool(pretrained) and init_from is None, num_classes = 0, drop_path_rate = drop_path_rate, **extra)
        if grad_checkpoint:
            self.backbone.set_grad_checkpointing(True)

        # 2. Đổi chuẩn hóa ImageNet --> chuẩn hóa lúc tiền huấn luyện của backbone: x' = x * scale + shift (theo kênh)
        mean = torch.tensor(self.backbone.pretrained_cfg.get("mean", IMAGENET_MEAN))
        std = torch.tensor(self.backbone.pretrained_cfg.get("std", IMAGENET_STD))
        scale = torch.tensor(IMAGENET_STD) / std
        shift = (torch.tensor(IMAGENET_MEAN) - mean) / std
        self.register_buffer("input_scale", scale.view(1, 3, 1, 1), persistent = False)
        self.register_buffer("input_shift", shift.view(1, 3, 1, 1), persistent = False)

        # 3. Đầu phân loại
        features = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        self.classifier = nn.Linear(features, num_classes)

        # 4. Nhóm LR backbone (training/optimizer.py); đầu phân loại là nhóm lớp mới
        self.PRETRAINED_MODULES = ("backbone",)

        # 5. Khởi tạo từ best_model.pt của chính mô hình này
        if init_from is not None:
            self.load_state_dict(load_torch(init_from)["model_state_dict"], strict = True)

    # Tên tham số không weight decay theo quy ước timm của backbone (bảng bias vị trí, mã hóa vị trí...)
    def no_weight_decay(self):
        names = set(self.backbone.no_weight_decay()) if hasattr(self.backbone, "no_weight_decay") else set()
        keywords = set(self.backbone.no_weight_decay_keywords()) if hasattr(self.backbone, "no_weight_decay_keywords") else set()
        result = {f"backbone.{name}" for name in names}
        for name, _ in self.backbone.named_parameters():
            if any(keyword in name for keyword in keywords):
                result.add(f"backbone.{name}")
        return result

    def forward(self, x):
        return self.classifier(self.backbone(x * self.input_scale + self.input_shift))
