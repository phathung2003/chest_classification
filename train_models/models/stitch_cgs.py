# Khai báo utilities
import sys
import os
from pathlib import Path
from functools import partial
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import models.clis_mamba as clis
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from models.vmamba_cxr import sha256_file

# ============================================================
# ConvNeXt-VMamba CGS CXR: ccmm với phép chọn lọc của SSM do CNN dẫn hướng (CNN-guided selection; khám phá 2026-12-01, prereg/analysis_plan.md mục 7)
# Mục tiêu: Trong Mamba, Δ (ghi / quên), B (ghi) và C (đọc) của mỗi token được chiếu từ chính token đó (x_proj sau conv 3 x 3), tức từ đặc trưng đã giảm mẫu
# của stage 3-4 (mỗi token 16 x 16 hoặc 32 x 32 điểm ảnh ở 512 px). Ở ccmm, CNN stage 2 có bản đồ mịn hơn 2-4 lần nhưng chỉ đi vào SSM qua
# conv giảm mẫu. CGS cho bằng chứng độ phân giải cao của CNN điều khiển trực tiếp phép chọn lọc: token nào được ghi vào trạng thái, giữ trạng thái bao lâu
# ** Giả thuyết (chưa kiểm chứng): tổn thương nhỏ chiếm một phần nhỏ của token stage 3-4; gộp max của bản đồ CNN mịn giữ được tín hiệu đó, nên dẫn Δ / B / C
#    bằng nó giúp nhãn khu trú (Nodule, Mass) mà không làm hỏng nhãn lan tỏa. Chưa tìm thấy công trình tính Δ / B / C của SSM từ một nhánh CNN riêng
#    (rà soát lit-scout 01/12; HC-Mamba 2024, EfficientVMamba 2024 chỉ đặt conv trước / cạnh SSM)
#
# Kiến trúc (layout ccmm, ảnh 512 px):
#   1. ccmm như models/stitch_cxr.py (cùng lớp nối bình phương tối thiểu, cùng đầu GAP + Linear)
#   2. Bản đồ dẫn hướng g = đặc trưng CNN sau stage 2 (trước lớp nối), (b, 192, 64, 64); ở stage s (lưới nhỏ hơn f = 2 hoặc 4 lần): [trung bình f x f; max f x f] --> (b, 384, h, w)
#   3. Mỗi khối SS2D ở stage 3-4 một conv 1 x 1: 384 --> k·(R + 2N) (k = 4 tuyến, R = dt_rank, N = d_state = 1), khởi tạo 0, cộng vào x_proj(x) của token
#      theo đúng thứ tự quét của từng tuyến: Δ, B, C = x_proj(x_t) + G(g_t). Bước 0 trùng ccmm
#   Thêm 474.320 tham số (1,6% của ccmm), không đổi phép quét, không đổi đường đi của giá trị (u của SSM vẫn là token của stage)
#
# Nhóm LR: hai backbone, lớp nối và các conv dẫn hướng dùng LR backbone (nằm giữa mạng như lớp nối); đầu phân loại là nhóm lớp mới
# Không hỗ trợ gradient checkpointing khối VSS (tensor dẫn hướng gắn trên op chỉ sống trong lượt forward); ở 512 px ccmm không cần (3,4 GB)
# pinned_sha256 (models/run_detail.py tự điền): models/stitch_cxr.py (lớp cha), models/vmamba_cxr.py và tệp lớp nối c --> m của ccmm

VARIANT = "cgs"
LAYOUT = "ccmm"
STITCH_SOURCE = Path(stx.__file__).resolve()    # Mã của lớp cha StitchCXR
GUIDE_STAGE = 1                                 # Chỉ số stage (0-3) của bản đồ dẫn hướng: CNN stage 2
GUIDED_STAGES = (2, 3)                          # Stage VMamba được dẫn hướng: stage 3-4


# ============================================================
# Tên mô hình theo độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả), ví dụ "ConvNeXt-VMamba CXR ccmm cgs 512px"
def model_name(size = None):
    return f"{stx.MODEL_NAME} {LAYOUT} {VARIANT} {size or config.IMAGE_SIZE}px"


# Phần lõi SS2D của vmx.route_outputs (4 tuyến gốc của VMamba, không tuyến thêm, không đổi dấu) với số hạng dẫn hướng cộng vào x_proj
# x: (b, d, h, w) đầu vào phép quét; guide: (b, k·(R + 2N), h, w) theo thứ tự raster hoặc None
# Trả về: (b, k, d, h·w) đầu ra từng tuyến theo thứ tự raster, trước khi cộng
def guided_route_outputs(op, x, guide):
    b, d, h, w = x.shape
    k, n, r, length = op.k_group, op.d_state, op.dt_rank, h * w
    order, inverse, _, _ = vmx.route_orders(op, h, w, x.device)

    # Chuỗi theo từng tuyến --> chiếu ra dt, B, C theo nhóm tuyến; số hạng dẫn hướng hoán vị về cùng thứ tự quét của tuyến
    xs = clis.RoutePermute.apply(x.flatten(2)[:, None].expand(b, k, d, length), order, inverse)        # (b, k, d, l)
    x_dbl = op.x_proj(xs.reshape(b, -1, length))
    if guide is not None:
        guide = clis.RoutePermute.apply(guide.flatten(2).view(b, k, r + 2 * n, length), order, inverse)
        x_dbl = x_dbl + guide.reshape(b, -1, length).to(x_dbl.dtype)
    dts, Bs, Cs = torch.split(x_dbl.view(b, k, -1, length), [r, n, n], dim = 2)
    dts = op.dt_projs(dts.contiguous().view(b, -1, length))

    # Selective scan một lần cho mọi tuyến (kernel mamba-ssm trên GPU; bản PyTorch của VMamba trên CPU), như vmx.route_outputs
    ys = vmx.vm.selective_scan_fn(xs.reshape(b, -1, length), dts.contiguous().view(b, -1, length), -op.A_logs.to(torch.float).exp(),
                                  Bs.contiguous(), Cs.contiguous(), op.Ds.to(torch.float), op.dt_projs_bias.view(-1).to(torch.float),
                                  True, True, backend = None if x.is_cuda else "torch")
    return clis.RoutePermute.apply(ys.view(b, k, d, length), inverse, order)


# Cộng các tuyến --> LayerNorm đầu ra như vmx.route_forward_core; số hạng dẫn hướng lấy từ op.guide_term (đặt bởi GuidedStitchCXR.stage_features)
def guided_forward_core(op, x):
    b, d, h, w = x.shape
    y = guided_route_outputs(op, x, op.guide_term).sum(1).view(b, d, h, w)
    return op.out_norm(y).to(x.dtype)


# ============================================================
# Mô hình đầy đủ
class GuidedStitchCXR(stx.StitchCXR):
    def __init__(self, num_classes, stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, pretrained = True, drop_path_rate = 0.0):

        # Kiểm tra checkpointing và mã lớp cha đã ghim
        if grad_checkpoint:
            raise ValueError("GuidedStitchCXR không hỗ trợ gradient checkpointing khối VSS")
        pinned_sha256 = dict(pinned_sha256 or {})
        if STITCH_SOURCE.name in pinned_sha256 and sha256_file(STITCH_SOURCE) != pinned_sha256[STITCH_SOURCE.name]:
            raise RuntimeError(f"{STITCH_SOURCE}: SHA-256 khác bản đã ghim trong model_kwargs")

        # 1. ccmm như models/run_stitch.py
        super().__init__(num_classes, layout = LAYOUT, stitch_init = stitch_init, pinned_sha256 = pinned_sha256, grad_checkpoint = False,
                         pretrained = pretrained, drop_path_rate = drop_path_rate)

        # 2. Một conv 1 x 1 dẫn hướng cho mỗi khối SS2D ở stage 3-4 (khởi tạo 0); phần lõi SS2D thay bằng bản có số hạng dẫn hướng
        guide_channels = 2 * stx.CHANNELS[GUIDE_STAGE]
        self.guides = nn.ModuleList()
        for stage in GUIDED_STAGES:
            for block in self.mamba.layers[stage].blocks:
                op = block.op
                projection = nn.Conv2d(guide_channels, op.k_group * (op.dt_rank + 2 * op.d_state), kernel_size = 1)
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
                self.guides.append(projection)
                op.guide_term = None
                op.forward_core = partial(guided_forward_core, op)

        # 3. Nhóm LR backbone: hai backbone, lớp nối và các conv dẫn hướng
        self.PRETRAINED_MODULES = ("cnn", "mamba", "stitches", "guides")

    # Bản đồ dẫn hướng ở lưới nhỏ hơn `factor` lần: [trung bình; max] theo ô factor x factor
    # Trả về: (b, 2·c, h / factor, w / factor)
    @staticmethod
    def pooled_guide(guide, factor):
        return torch.cat([F.avg_pool2d(guide, factor), F.max_pool2d(guide, factor)], dim = 1)

    # Đặt / xóa số hạng dẫn hướng của các khối SS2D ở stage `index`
    def set_guides(self, index, pooled):
        offset = sum(len(self.mamba.layers[stage].blocks) for stage in GUIDED_STAGES if stage < index)
        for position, block in enumerate(self.mamba.layers[index].blocks):
            block.op.guide_term = None if pooled is None else self.guides[offset + position](pooled)

    # Đặc trưng sau stage `last` (0-3); trước mỗi stage được dẫn hướng: đặt số hạng dẫn hướng từ CNN stage 2, xóa sau stage (không giữ tensor trên op)
    def stage_features(self, x, last, stitched = True):
        guide = None
        for index in range(last + 1):
            if index in GUIDED_STAGES:
                self.set_guides(index, self.pooled_guide(guide, 2 ** (index - GUIDE_STAGE)))
            try:
                x = self.stage(index, x)
            finally:
                if index in GUIDED_STAGES:
                    self.set_guides(index, None)
            if index == GUIDE_STAGE:
                guide = x
            if str(index) in self.stitches and (index < last or stitched):
                x = self.stitches[str(index)](x)
        return x
