# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import config
import models.stitch_cxr as stx
from models.vmamba_cxr import sha256_file

# ============================================================
# ConvNeXt-VMamba RD CXR: mô hình lai tách độ phân giải (resolution-decoupled; khám phá 2026-12-01, prereg/analysis_plan.md mục 7)
# Mục tiêu: Chia việc theo độ phân giải giữa hai họ khối. Stage 1-2 ConvNeXt (cục bộ, chi phí tỉ lệ số điểm ảnh) chạy ở độ phân giải gốc 1024 px của NIH;
# stage 3-4 VMamba (trộn token theo chuỗi) giữ đúng lưới token của ccmm ở 512 px (32 x 32 và 16 x 16), nên phạm vi vật lý của mỗi token và độ dài
# chuỗi quét không đổi so với lúc ccmm đạt 0,8621
# ** Căn cứ (Validation fold 1, mô tả): pilot ccmm 1024 px (cả 4 stage ở 1024, tinh chỉnh từ checkpoint 512) tăng nhãn khu trú (Nodule +0,0085,
#    Pneumothorax +0,0039) nhưng giảm nhãn lan tỏa / toàn cục (Consolidation -0,0069, Fibrosis -0,0067, Cardiomegaly -0,0048, Pneumonia -0,0150)
#    so với ccmm 512 px seed 42. Giả thuyết: chi tiết ở độ phân giải gốc có ích cho tổn thương nhỏ, còn stage sâu cần giữ phạm vi vật lý của token
# ** Wollek et al. (2023, arXiv 2306.06051): ChestX-ray14 1024 px > 256 px; Sabottke & Spieler (Radiology: AI 2020): Nodule, Emphysema hưởng lợi từ độ phân giải
#
# Kiến trúc (ảnh vào 1024 x 1024; layout "ccmm" đề xuất, "cccc" đối chứng cùng cách tách độ phân giải nhưng stage 3-4 là ConvNeXt):
#   1. Stem + stage 1-2 ConvNeXt-T trên ảnh 1024: (b, 3, 1024, 1024) --> (b, 192, 128, 128); gradient checkpointing từng khối (cnn_checkpoint) vì bản đồ lớn
#   2. Giảm mẫu 2 x 2 trung bình: --> (b, 192, 64, 64), đúng lưới stage 2 của ccmm ở 512 px (mỗi token phủ 16 x 16 điểm ảnh gốc như ccmm)
#   3. Lớp nối RD conv 1 x 1 (192 --> 192): nghiệm bình phương tối thiểu từ đặc trưng bước 2 sang đặc trưng stage 2 của họ đích tính trên ảnh 512 px
#      của cùng ảnh (analysis/fit_stitch_rd.py), nên stage 3 nhận đầu vào gần với đầu vào lúc tiền huấn luyện ở chế độ 512 px
#      (lớp nối đơn vị của ccmm cho 0,7384, lớp nối bình phương tối thiểu 0,8621: khởi tạo lớp nối quyết định)
#   4. Stage 3-4 và đầu phân loại như StitchCXR (models/stitch_cxr.py): VMamba-T (ccmm) hoặc ConvNeXt-T (cccc), GAP + Linear
#   Không thêm khối mới ngoài lớp nối RD (36.864 + 192 tham số); lớp nối 512 px của ccmm (stitch_c2m_stage2.pt) không dùng
#
# Nhóm LR: hai backbone và lớp nối RD dùng LR backbone như lớp nối của ccmm; đầu phân loại là nhóm lớp mới
# pinned_sha256 (models/run_detail.py tự điền): models/stitch_cxr.py (lớp cha), models/vmamba_cxr.py và tệp lớp nối RD

VARIANT = "rd"
STITCH_SOURCE = Path(stx.__file__).resolve()    # Mã của lớp cha StitchCXR
LAYOUTS = ("ccmm", "cccc")
REDUCE_AFTER = 1                                # Chỉ số stage (0-3) có bước giảm mẫu thêm: sau stage 2
FACTOR = 2                                      # Ảnh vào lớn gấp FACTOR lần ảnh 512 px của ccmm


# ============================================================
# Tên mô hình theo layout và độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả), ví dụ "ConvNeXt-VMamba CXR ccmm rd 1024px"
def model_name(layout = "ccmm", size = None):
    return f"{stx.MODEL_NAME} {layout} {VARIANT} {size or config.IMAGE_SIZE}px"


# Tệp nghiệm bình phương tối thiểu của lớp nối RD cho layout (họ đích là họ của stage 3)
# Trả về: Path
def stitch_path(layout):
    return stx.STITCH_DIRECTORY / f"stitch_rd_c2{layout[REDUCE_AFTER + 1]}_stage{REDUCE_AFTER + 1}.pt"


# ============================================================
# Mô hình đầy đủ
class ResolutionDecoupledCXR(stx.StitchCXR):
    def __init__(self, num_classes, layout = "ccmm", stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, cnn_checkpoint = True,
                 pretrained = True, drop_path_rate = 0.0):

        # Kiểm tra layout, cách khởi tạo lớp nối và mã lớp cha đã ghim
        if layout not in LAYOUTS:
            raise ValueError(f"layout '{layout}' không hợp lệ cho mô hình tách độ phân giải: {list(LAYOUTS)}")
        if stitch_init not in stx.STITCH_INITS:
            raise ValueError(f"stitch_init '{stitch_init}' không hợp lệ: {list(stx.STITCH_INITS)}")
        pinned_sha256 = dict(pinned_sha256 or {})
        if STITCH_SOURCE.name in pinned_sha256 and sha256_file(STITCH_SOURCE) != pinned_sha256[STITCH_SOURCE.name]:
            raise RuntimeError(f"{STITCH_SOURCE}: SHA-256 khác bản đã ghim trong model_kwargs")

        # 1. Hai nửa tiền huấn luyện như StitchCXR; lớp nối 512 px của lớp cha bỏ đi (lớp nối RD thay thế)
        super().__init__(num_classes, layout = layout, stitch_init = "identity", pinned_sha256 = pinned_sha256, grad_checkpoint = grad_checkpoint,
                         pretrained = pretrained, drop_path_rate = drop_path_rate)
        self.stitches = nn.ModuleDict()
        self.cnn_checkpoint = bool(cnn_checkpoint)

        # 2. Lớp nối RD sau bước giảm mẫu: ma trận đơn vị, rồi nghiệm bình phương tối thiểu nếu có trọng số ImageNet
        channels = stx.CHANNELS[REDUCE_AFTER]
        self.rd_stitch = nn.Conv2d(channels, channels, kernel_size = 1)
        with torch.no_grad():
            self.rd_stitch.weight.copy_(torch.eye(channels).view(channels, channels, 1, 1))
            self.rd_stitch.bias.zero_()
        if stitch_init == "lstsq" and pretrained:
            self.load_rd_stitch(pinned_sha256)

        # 3. Nhóm LR backbone: hai backbone và lớp nối RD
        self.PRETRAINED_MODULES = ("cnn", "mamba", "rd_stitch")

    # Nạp nghiệm bình phương tối thiểu của lớp nối RD; pinned rỗng thì không kiểm tra (dùng tay / kiểm thử)
    def load_rd_stitch(self, pinned):
        path = stitch_path(self.layout)
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}: chạy analysis/fit_stitch_rd.py --layout {self.layout} trước, hoặc dùng stitch_init = 'identity'")
        if pinned and sha256_file(path) != pinned.get(path.name):
            raise RuntimeError(f"{path}: SHA-256 khác bản đã ghim trong model_kwargs")
        saved = torch.load(path, map_location = "cpu", weights_only = True)
        with torch.no_grad():
            self.rd_stitch.weight.copy_(saved["weight"].view_as(self.rd_stitch.weight))
            self.rd_stitch.bias.copy_(saved["bias"])

    # Bước giảm mẫu thêm: trung bình 2 x 2 (b, c, h, w) --> (b, c, h / 2, w / 2)
    @staticmethod
    def reduce(x):
        return F.avg_pool2d(x, FACTOR)

    # Đơn vị stage i; stage 1-2 ConvNeXt: gradient checkpointing từng khối khi huấn luyện (cùng phép tính, giảm VRAM ở bản đồ 256 x 256 / 128 x 128)
    def stage(self, index, x):
        if index > REDUCE_AFTER or not (self.cnn_checkpoint and self.training and torch.is_grad_enabled()):
            return super().stage(index, x)
        unit = self.cnn.stages[index]
        x = unit.downsample(self.cnn.stem(x) if index == 0 else x)
        for block in unit.blocks:
            x = checkpoint(block, x, use_reentrant = False)
        return x

    # Đặc trưng sau stage `last` (0-3); sau stage 2: giảm mẫu rồi lớp nối RD (stitched = False: dừng trước lớp nối, vẫn giảm mẫu)
    def stage_features(self, x, last, stitched = True):
        for index in range(last + 1):
            x = self.stage(index, x)
            if index == REDUCE_AFTER:
                x = self.reduce(x)
                if index < last or stitched:
                    x = self.rd_stitch(x)
        return x

    # FLOPs của phần quét selective scan: stage 3-4 chạy trên lưới của ảnh nhỏ hơn FACTOR lần
    def uncounted_flops(self, height, width):
        return super().uncounted_flops(height // FACTOR, width // FACTOR)
