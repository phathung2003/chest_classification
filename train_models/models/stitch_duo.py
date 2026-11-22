# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import weakref

import timm
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import config
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from utilities.file import load_torch

# ============================================================
# ConvNeXt-VMamba Duo CXR: mô hình lai song song hai nhánh trên thân CNN chung (prereg/analysis_plan.md mục 7, dòng 2026-11-21 21:20, phương án B1)
# Mục tiêu: Kiểm tra lai song song (CNN và Mamba cùng học trên một thân, gộp ở đầu ra) có hơn lai tuần tự ccmm không
# ** Căn cứ: Validation fold 1 (21/11): CNN và Mamba bổ trợ theo nhãn (ConvNeXt-T thêm cho Atelectasis, Mass, Pneumothorax; VMamba-T cho Nodule,
#    Pleural_Thickening, Emphysema), ensemble là đòn bẩy duy nhất có tác dụng. Mọi khối đều tiền huấn luyện vì khối mới khởi tạo ngẫu nhiên
#    không được dùng (khối chèn v2, tuyến CLIS); chỉ hai đầu phân loại là lớp mới. Mốc phải vượt: ensemble ccmm seed 42 + ConvNeXt-T seed 42
#    huấn luyện riêng (cùng số tham số), 0,8644
#
# Kiến trúc (512 px):
#   1. Thân chung: stem + stage 1-2 của ConvNeXt-T --> (b, 192, 64, 64)
#   2. Nhánh CNN  : stage 3-4 của ConvNeXt-T --> GAP --> LayerNorm --> classifier_cnn                                  = đường đi của ConvNeXt-T
#   3. Nhánh Mamba: lớp nối 1 x 1 (lstsq của ccmm) --> stage 3-4 của VMamba-T (1.024 / 256 token) --> LayerNorm --> GAP --> classifier = đường đi của ccmm
#   4. Đầu ra z = (z_cnn + z_mamba) / 2. Thuộc tính output chọn "fused" (mặc định) / "cnn" / "mamba" để đo riêng từng nhánh (analysis/duo_branches.py)
#   Tên tham số trùng ccmm (cnn, mamba, stitches, classifier) và ConvNeXt-T (cnn): state_dict của ccmm là tập con của mô hình này
#
# Hàm loss DuoLoss (models/run_hybrid.py gắn quanh hàm loss gốc): w_fused BCE(z) + w_cnn BCE(z_cnn) + w_mamba BCE(z_mamba), trọng số (1/2, 1/4, 1/4).
# Tỉ lệ 2 : 1 : 1 như đề xuất, tổng 1 nên loss cùng thang với mô hình đơn (GRAD_CLIP_NORM 1.0 giữ nguyên ý nghĩa). Validation và Test chấm z với hàm loss gốc

MODEL_NAME = "ConvNeXt-VMamba Duo CXR"
LAYOUT = "ccmm"                                 # Đường đi của nhánh Mamba (lớp nối và các khối như ccmm)
BOUNDARY = 1                                    # Thân chung kết thúc sau stage 2 (chỉ số stage 0-3)
FEATURES = stx.CHANNELS[-1]
LOSS_WEIGHTS = (0.5, 0.25, 0.25)                # (z, z_cnn, z_mamba)
OUTPUTS = ("fused", "cnn", "mamba")
_INSTANCES = []                                 # weakref các mô hình đã dựng: training/train.py dựng mô hình trước build_loss nên DuoLoss lấy được mô hình đang huấn luyện mà không sửa training/


# ============================================================
# Tên mô hình theo độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả)
def model_name(size = None):
    return f"{MODEL_NAME} {size or config.IMAGE_SIZE}px"


# Mô hình Duo dựng gần nhất trong tiến trình (còn tồn tại)
# Trả về: StitchDuoCXR
def latest_model():
    alive = [model for model in (reference() for reference in _INSTANCES) if model is not None]
    if not alive:
        raise RuntimeError("Chưa dựng StitchDuoCXR nào trong tiến trình")
    return alive[-1]


# ============================================================
# Mô hình đầy đủ
class StitchDuoCXR(nn.Module):
    def __init__(self, num_classes, stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, pretrained = True, init_from = None, drop_path_rate = 0.0, loss_weights = LOSS_WEIGHTS):
        super().__init__()

        # Kiểm tra cách khởi tạo lớp nối, trọng số loss và mã VMamba CXR đã ghim
        if stitch_init not in stx.STITCH_INITS:
            raise ValueError(f"stitch_init '{stitch_init}' không hợp lệ: {list(stx.STITCH_INITS)}")
        loss_weights = tuple(float(weight) for weight in loss_weights)
        if len(loss_weights) != len(OUTPUTS) or min(loss_weights) < 0 or abs(sum(loss_weights) - 1) > 1e-9:
            raise ValueError(f"loss_weights phải gồm {len(OUTPUTS)} số không âm, tổng bằng 1. Nhận được: {loss_weights}")
        pinned_sha256 = dict(pinned_sha256 or {})
        if stx.VMAMBA_SOURCE.name in pinned_sha256 and vmx.sha256_file(stx.VMAMBA_SOURCE) != pinned_sha256[stx.VMAMBA_SOURCE.name]:
            raise RuntimeError(f"{stx.VMAMBA_SOURCE}: SHA-256 khác bản đã ghim trong model_kwargs")
        self.loss_weights = loss_weights
        self.grad_checkpoint = bool(grad_checkpoint)
        self.output = "fused"
        self.branch_logits = None                                                   # (z_cnn, z_mamba) của lượt forward huấn luyện gần nhất; DuoLoss đọc
        load_imagenet = bool(pretrained) and init_from is None

        # 1. Hai backbone ImageNet: ConvNeXt-T đầy đủ (thân chung + nhánh CNN); VMamba-T chỉ giữ stage 3-4, bỏ đúng các khối như ccmm
        self.cnn = timm.create_model("convnext_tiny.fb_in1k", pretrained = load_imagenet, num_classes = 0, drop_path_rate = drop_path_rate)
        self.mamba = vmx.VMambaCXR(num_classes, mixer = "vm_ras", pretrained = load_imagenet, drop_path_rate = drop_path_rate).backbone
        self.mamba.patch_embed = nn.Identity()
        for stage in range(BOUNDARY + 1):
            self.mamba.layers[stage].blocks = nn.Identity()
        for stage in range(BOUNDARY):
            self.mamba.layers[stage].downsample = nn.Identity()                     # Downsample dẫn vào stage thuộc thân CNN

        # 2. Lớp nối ở đầu nhánh Mamba: cùng tệp bình phương tối thiểu với ccmm (analysis/fit_stitch.py --layout ccmm)
        channels = stx.CHANNELS[BOUNDARY]
        stitch = nn.Conv2d(channels, channels, kernel_size = 1)
        with torch.no_grad():
            stitch.weight.copy_(torch.eye(channels).view(channels, channels, 1, 1))
            stitch.bias.zero_()
        if stitch_init == "lstsq" and load_imagenet:
            self.load_stitch(stitch, pinned_sha256)
        self.stitches = nn.ModuleDict({str(BOUNDARY): stitch})

        # 3. Hai đầu phân loại: classifier của nhánh Mamba (tên như ccmm), classifier_cnn của nhánh CNN
        self.classifier = nn.Linear(FEATURES, num_classes)
        self.classifier_cnn = nn.Linear(FEATURES, num_classes)

        # 4. Nhóm LR backbone (training/optimizer.py): hai backbone và lớp nối; hai đầu phân loại là nhóm lớp mới
        self.PRETRAINED_MODULES = ("cnn", "mamba", "stitches")

        # 5. Khởi tạo từ best_model.pt của chính mô hình này
        if init_from is not None:
            self.load_state_dict(load_torch(init_from)["model_state_dict"], strict = True)

        _INSTANCES.append(weakref.ref(self))

    # Nạp nghiệm bình phương tối thiểu của lớp nối c --> m sau stage 2; pinned rỗng thì không kiểm tra SHA-256 (dùng tay / kiểm thử)
    def load_stitch(self, stitch, pinned):
        path = stx.stitch_path(LAYOUT[BOUNDARY], LAYOUT[BOUNDARY + 1], BOUNDARY)
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}: chạy analysis/fit_stitch.py --layout {LAYOUT} trước, hoặc dùng stitch_init = 'identity'")
        if pinned and vmx.sha256_file(path) != pinned.get(path.name):
            raise RuntimeError(f"{path}: SHA-256 khác bản đã ghim trong model_kwargs")
        saved = torch.load(path, map_location = "cpu", weights_only = True)
        with torch.no_grad():
            stitch.weight.copy_(saved["weight"].view_as(stitch.weight))
            stitch.bias.copy_(saved["bias"])

    # Tham số không weight decay (ngoài tham số 1 chiều): A_logs, Ds, dt_projs_bias của SSM, như ccmm
    def no_weight_decay(self):
        return {name for name, _ in self.named_parameters() if name.rsplit(".", 1)[-1] in ("A_logs", "Ds", "dt_projs_bias")}

    # Thân chung: stem + stage 1-2 của ConvNeXt-T --> (b, 192, h / 8, w / 8)
    def trunk(self, x):
        x = self.cnn.stem(x)
        for stage in range(BOUNDARY + 1):
            x = self.cnn.stages[stage](x)
        return x

    # Nhánh CNN: stage 3-4 của ConvNeXt-T --> GAP --> LayerNorm (đầu timm, fc ImageNet đã bỏ) --> logit
    def branch_cnn(self, x):
        for stage in range(BOUNDARY + 1, len(stx.CHANNELS)):
            x = self.cnn.stages[stage](x)
        return self.classifier_cnn(self.cnn.head(self.cnn.norm_pre(x)))

    # Nhánh Mamba: lớp nối --> (downsample + khối VSS) stage 3-4 của VMamba-T --> LayerNorm --> GAP --> logit. Gradient checkpointing từng khối VSS khi huấn luyện
    def branch_mamba(self, x):
        x = self.stitches[str(BOUNDARY)](x)
        layers = self.mamba.layers
        for stage in range(BOUNDARY + 1, len(stx.CHANNELS)):
            x = layers[stage - 1].downsample(x)
            for block in layers[stage].blocks:
                x = checkpoint(block, x, use_reentrant = False) if self.grad_checkpoint and self.training and torch.is_grad_enabled() else block(x)
        return self.classifier(self.mamba.classifier(x))

    # Logit của hai nhánh
    # Trả về: (z_cnn, z_mamba)
    def forward_branches(self, x):
        features = self.trunk(x)
        return self.branch_cnn(features), self.branch_mamba(features)

    def forward(self, x):
        z_cnn, z_mamba = self.forward_branches(x)
        self.branch_logits = (z_cnn, z_mamba) if self.training else None
        if self.output == "cnn":
            return z_cnn
        if self.output == "mamba":
            return z_mamba
        return (z_cnn + z_mamba) / 2

    # FLOPs của phần quét selective scan ở stage 3-4 cho một ảnh (utilities/tracking.py cộng vào tổng FLOPs), quy ước 9·L·K·D·N như ccmm
    def uncounted_flops(self, height, width):
        total = 0
        for stage in range(BOUNDARY + 1, len(stx.CHANNELS)):
            tokens = (height // (4 * 2 ** stage)) * (width // (4 * 2 ** stage))
            total += sum(9 * tokens * block.op.k_group * block.op.d_inner * block.op.d_state for block in self.mamba.layers[stage].blocks)
        return total


# ============================================================
# Hàm loss của mô hình Duo: trung bình có trọng số của hàm loss gốc trên z, z_cnn, z_mamba khi huấn luyện; chỉ z khi chấm (Validation, Test)
class DuoLoss(nn.Module):
    def __init__(self, base, model):
        super().__init__()
        self.base = base
        self.weights = tuple(model.loss_weights)
        self.model = weakref.ref(model)                                             # weakref: mô hình không thành module con của hàm loss (không vào optimizer, state_dict)

    def forward(self, logits, targets):
        model = self.model()
        branches = None if model is None else model.branch_logits
        if model is not None:
            model.branch_logits = None                                              # Dùng một lần: Validation chạy trên mô hình EMA (bản sao), không được lấy nhánh cũ của batch huấn luyện cuối
        if not self.training or branches is None:
            return self.base(logits, targets)
        fused, cnn, mamba = self.weights
        return fused * self.base(logits, targets) + cnn * self.base(branches[0].float(), targets) + mamba * self.base(branches[1].float(), targets)
