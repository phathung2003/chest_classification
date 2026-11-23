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
# ConvNeXt-CoAtNet CXR (ccaa): đối chứng họ attention của ccmm (prereg/analysis_plan.md mục 7, dòng 2026-11-23 15:42, khối K1)
# Mục tiêu: Cùng câu hỏi với ccoo nhưng cho họ attention: giữ nguyên thân CNN, lớp nối và cách ghép của ccmm, chỉ thay stage 3-4 VMamba-T bằng
# stage 3-4 của CoAtNet-0 (Dai et al., NeurIPS 2021; bản timm coatnet_0_rw_224.sw_in1k): khối Transformer attention toàn cục, cùng phạm vi trộn
# với SSM ở stage 3-4 và cùng bề rộng 384 / 768. ccmm ≈ ccaa > ccoo --> chỉ cần trộn toàn cục; ccmm > ccaa --> SSM có vai trò riêng
#
# Kiến trúc (512 px):
#   1. Stem + stage 1-2 của ConvNeXt-T --> (b, 192, 64, 64)
#   2. Lớp nối 1 x 1 c --> a (bình phương tối thiểu, analysis/fit_stitch_attention.py); CoAtNet làm việc ở NCHW nên không đổi trục
#   3. Stage 3-4 của CoAtNet-0, tạo ở image_size (mặc định IMAGE_SIZE): 7 khối Transformer (384 kênh, 1.024 token), 2 khối (768 kênh, 256 token).
#      Bảng bias vị trí tương đối theo lưới của stage nên timm nội suy từ lưới 224 px (14 x 14, 7 x 7) lên 32 x 32, 16 x 16 khi nạp trọng số
#   4. LayerNorm2d tiền huấn luyện --> GAP --> Linear 768 --> 14 lớp
#   Khoảng 26,6 triệu tham số (ccmm 29,6 triệu, ccoo khoảng 24 triệu): ghi kèm khi báo cáo
#   ** CoAtNet-0 tiền huấn luyện với mean / std 0,5 nhưng ở đây nhận đặc trưng của ConvNeXt-T qua lớp nối, nên ảnh vẫn chuẩn hóa ImageNet như ccmm
#
# pinned_sha256 (models/run_hybrid.py tự điền): SHA-256 tệp lớp nối; trọng số ImageNet do timm quản lý như ConvNeXt-T

MODEL_NAME = "ConvNeXt-CoAtNet CXR"
LAYOUT = "ccaa"
COATNET_WEIGHTS = "coatnet_0_rw_224.sw_in1k"
CHANNELS = (96, 192, 384, 768)                  # Số kênh sau stage 1-4 của CoAtNet-0; trùng ConvNeXt-T nên ghép được sau stage 2
BOUNDARY = 1                                    # Ranh giới c --> a sau stage 2 (chỉ số stage 0-3)
FEATURES = 768


# ============================================================
# Tên mô hình theo độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả)
def model_name(size = None):
    return f"{MODEL_NAME} {LAYOUT} {size or config.IMAGE_SIZE}px"


# Tệp lớp nối c --> a sau stage 2 (pretrained/stitch/stitch_c2a_stage2.pt)
# Trả về: Path
def stitch_path():
    return stx.stitch_path(LAYOUT[BOUNDARY], LAYOUT[BOUNDARY + 1], BOUNDARY)


# ============================================================
# Mô hình đầy đủ
class StitchAttentionCXR(nn.Module):
    def __init__(self, num_classes, stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, pretrained = True, init_from = None, drop_path_rate = 0.0, image_size = None):
        super().__init__()

        # Kiểm tra cách khởi tạo lớp nối
        if stitch_init not in stx.STITCH_INITS:
            raise ValueError(f"stitch_init '{stitch_init}' không hợp lệ: {list(stx.STITCH_INITS)}")
        pinned_sha256 = dict(pinned_sha256 or {})
        self.grad_checkpoint = bool(grad_checkpoint)
        load_imagenet = bool(pretrained) and init_from is None

        # 1. ConvNeXt-T chỉ giữ stem + stage 1-2; CoAtNet-0 chỉ giữ stage 3-4, LayerNorm2d cuối và GAP (num_classes = 0: bỏ fc ImageNet)
        self.cnn = timm.create_model("convnext_tiny.fb_in1k", pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate)
        for stage in range(BOUNDARY + 1, len(CHANNELS)):
            self.cnn.stages[stage] = nn.Identity()
        self.cnn.head = nn.Identity()
        self.coatnet = timm.create_model(COATNET_WEIGHTS, pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate, img_size = int(image_size or config.IMAGE_SIZE))
        self.coatnet.stem = nn.Identity()
        for stage in range(BOUNDARY + 1):
            self.coatnet.stages[stage] = nn.Identity()

        # 2. Lớp nối c --> a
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
        self.PRETRAINED_MODULES = ("cnn", "coatnet", "stitches")

        # 5. Khởi tạo từ best_model.pt của chính mô hình này
        if init_from is not None:
            self.load_state_dict(load_torch(init_from)["model_state_dict"], strict = True)

    # Nạp nghiệm bình phương tối thiểu của lớp nối; pinned rỗng thì không kiểm tra SHA-256 (dùng tay / kiểm thử)
    def load_stitch(self, stitch, pinned):
        path = stitch_path()
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}: chạy analysis/fit_stitch_attention.py trước, hoặc dùng stitch_init = 'identity'")
        if pinned and sha256_file(path) != pinned.get(path.name):
            raise RuntimeError(f"{path}: SHA-256 khác bản đã ghim trong model_kwargs")
        saved = torch.load(path, map_location = "cpu", weights_only = True)
        with torch.no_grad():
            stitch.weight.copy_(saved["weight"].view_as(stitch.weight))
            stitch.bias.copy_(saved["bias"])

    # Tham số không weight decay (ngoài tham số 1 chiều): bảng bias vị trí tương đối, như timm khi tinh chỉnh CoAtNet
    def no_weight_decay(self):
        return {name for name, _ in self.named_parameters() if "relative_position_bias_table" in name}

    # Một stage của CoAtNet-0 (NCHW): khối đầu tiên giảm kích thước; gradient checkpointing từng khối khi huấn luyện
    def stage(self, index, x):
        for block in self.coatnet.stages[index].blocks:
            x = checkpoint(block, x, use_reentrant = False) if self.grad_checkpoint and self.training and torch.is_grad_enabled() else block(x)
        return x

    # Đặc trưng sau LayerNorm2d + GAP (b, 768)
    def features(self, x):
        x = self.cnn.stem(x)
        for stage in range(BOUNDARY + 1):
            x = self.cnn.stages[stage](x)
        x = self.stitches[str(BOUNDARY)](x)
        for stage in range(BOUNDARY + 1, len(CHANNELS)):
            x = self.stage(stage, x)
        return self.coatnet.forward_head(self.coatnet.norm(x), pre_logits = True)

    def forward(self, x):
        return self.classifier(self.features(x))
