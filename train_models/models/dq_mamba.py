# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

import config
import models.stitch_cxr as stx
from models.vmamba_cxr import sha256_file

# ============================================================
# ConvNeXt-VMamba DQ / XA CXR: ccmm + đầu đọc theo truy vấn bệnh (hướng B; prereg/analysis_plan.md mục 7, dòng 2026-11-23 15:42, sai lệch so với dòng 14/11 tối)
# Mục tiêu: Thử giả thuyết "nút thắt nằm ở bước đọc GAP": GAP coi 256 vị trí của stage 4 như nhau nên bằng chứng của tổn thương nhỏ (vài token) bị pha loãng.
# Giữ nguyên ccmm (models/stitch_cxr.py, layout ccmm, cùng lớp nối, cùng đầu GAP + Linear), cộng thêm logit của một đầu đọc theo 14 truy vấn bệnh:
#   logit = logit GAP của ccmm + α · logit truy vấn, α khởi tạo 0 nên bước 0 trùng ccmm
#
# readout "dq" (DQ-Mamba, đề xuất): 14 token bệnh học được nối sau 256 token ảnh; quét chọn lọc Mamba-1 hai chiều (selective_scan_fn của mamba-ssm, kernel
#   MambaVision đã dùng trong môi trường này): chiều thuận [ảnh theo hàng; 14 token bệnh], chiều nghịch [ảnh đảo ngược; 14 token bệnh]; mỗi chiều một bộ x_proj, Δ, A, D;
#   d_state 64, d_inner 512, không conv1d. Đầu ra ở 14 vị trí token bệnh cộng hai chiều, nhân cổng SiLU, chiếu 512 --> 256, mỗi bệnh một vector trọng số --> logit
#   ** Cơ chế: token ảnh ghi vào trạng thái theo B, Δ phụ thuộc nội dung ảnh; token bệnh đọc trạng thái cuối của ảnh bằng C của nó, nên trọng số gom trên
#      256 vị trí khác nhau theo bệnh (tương đương attention tuyến tính có suy giảm theo vị trí). Δ = 0 ở token bệnh (không ghi, không suy giảm), nên thứ tự
#      14 token bệnh không ảnh hưởng (sửa 25/11 trước lượt GPU đầu tiên, prereg mục 7 dòng 2026-11-25 17:15; bản 23/11 cho token bệnh Δ riêng nên bệnh
#      đứng sau đọc trạng thái đã suy giảm qua các token bệnh đứng trước)
# readout "xa" (đối chứng cùng cỡ): 14 truy vấn học được, cross-attention softmax 8 đầu lên 256 token ảnh (cộng mã vị trí học được), rồi FFN 256 --> 576 --> 256
# Hai đầu nhận cùng đặc trưng: token stage 4 sau LayerNorm2d của VMamba (đúng đặc trưng mà GAP của ccmm lấy trung bình), cùng phép chiếu 768 --> 256,
# cùng khoảng 0,83 triệu tham số (tests/test_dq_mamba.py in số cụ thể)
#
# pinned_sha256 (models/run_hybrid.py tự điền): models/vmamba_cxr.py, models/stitch_cxr.py (chữ ký thí nghiệm chỉ hash tệp này) và tệp lớp nối c --> m của ccmm

MODEL_NAMES = {"dq": "ConvNeXt-VMamba DQ CXR", "xa": "ConvNeXt-VMamba XA CXR"}
STITCH_SOURCE = Path(stx.__file__).resolve()    # Mã StitchCXR mà mô hình dùng lại
LAYOUT = "ccmm"
DIM = 256                                       # Bề rộng của đầu đọc
D_STATE = 64
EXPAND = 2
DT_RANK = 16
HEADS = 8
HIDDEN = 576                                    # FFN của đối chứng XA, chọn để số tham số hai đầu gần nhau


# ============================================================
# Tên mô hình theo đầu đọc và độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả)
def model_name(readout, size = None):
    return f"{MODEL_NAMES[readout]} {LAYOUT} {size or config.IMAGE_SIZE}px"


# ============================================================
# DQ-Mamba: (b, L, in_features) token ảnh --> (b, số bệnh) logit
class DiseaseQueryScan(nn.Module):
    def __init__(self, num_classes, in_features, dim = DIM, d_state = D_STATE, expand = EXPAND, dt_rank = DT_RANK):
        super().__init__()
        inner = expand * dim
        self.inner, self.d_state, self.dt_rank = inner, d_state, dt_rank
        self.proj = nn.Linear(in_features, dim)
        self.queries = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.in_proj = nn.Linear(dim, 2 * inner)                                                    # Nhánh x và cổng z

        # Tham số SSM theo chiều quét (chiều 0 thuận, 1 nghịch), khởi tạo như Mamba: Δ ban đầu trong [1e-3, 0,1], A = -(1..N), D = 1
        self.x_projs = nn.Parameter(torch.empty(2, dt_rank + 2 * d_state, inner).uniform_(-inner ** -0.5, inner ** -0.5))
        self.dt_projs = nn.Parameter(torch.empty(2, inner, dt_rank).uniform_(-dt_rank ** -0.5, dt_rank ** -0.5))
        dt = torch.exp(torch.rand(2 * inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min = 1e-4)
        self.dt_projs_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))                         # Softplus nghịch của Δ ban đầu
        self.A_logs = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype = torch.float32)).repeat(2 * inner, 1))
        self.Ds = nn.Parameter(torch.ones(2 * inner))

        self.out_proj = nn.Linear(inner, dim)
        self.class_weight = nn.Parameter(torch.randn(num_classes, dim) * dim ** -0.5)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, tokens):
        batch, length, _ = tokens.shape

        # step 1. Chiếu token ảnh, nối 14 token bệnh, tách nhánh x / cổng z
        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        x, z = self.in_proj(torch.cat([self.proj(tokens), queries], dim = 1)).chunk(2, dim = -1)
        x = F.silu(x)

        # step 2. Hai chuỗi: [ảnh; bệnh] và [ảnh đảo ngược; bệnh]; Δ, B, C theo bộ tham số của từng chiều
        image, query = x[:, :length], x[:, length:]
        sequence = torch.stack([torch.cat([image, query], dim = 1), torch.cat([image.flip(1), query], dim = 1)], dim = 1)     # (b, 2, L + K, inner)
        parts = torch.einsum("bgli,goi->bglo", sequence, self.x_projs)
        dt, B, C = parts.split([self.dt_rank, self.d_state, self.d_state], dim = -1)
        dt = torch.einsum("bglr,gir->bgil", dt[:, :, :length], self.dt_projs)                    # (b, 2, inner, L): chỉ token ảnh

        # step 3. Δ = softplus(dt + bias) ở token ảnh (fp32, ngưỡng 20 như kernel); Δ = 0 ở token bệnh: không ghi, không suy giảm trạng thái,
        #         nên mọi bệnh đọc cùng trạng thái cuối của ảnh và thứ tự 14 token bệnh không ảnh hưởng (prereg mục 7, dòng 2026-11-25 17:15)
        total = sequence.size(2)
        delta = F.pad(F.softplus(dt.float() + self.dt_projs_bias.float().view(2, self.inner, 1)), (0, total - length))

        # step 4. Quét chọn lọc (fp32): kênh [0, inner) dùng B, C của chiều 0, kênh [inner, 2 · inner) dùng của chiều 1
        scan = selective_scan_fn if tokens.is_cuda else selective_scan_ref                         # CPU (kiểm thử): bản PyTorch tham chiếu của mamba-ssm
        y = scan(sequence.transpose(2, 3).reshape(batch, 2 * self.inner, total).float().contiguous(),
                 delta.reshape(batch, 2 * self.inner, total).contiguous(),
                 -torch.exp(self.A_logs.float()),
                 B.transpose(2, 3).float().contiguous(), C.transpose(2, 3).float().contiguous(),
                 D = self.Ds.float())

        # step 5. Đầu ra ở vị trí token bệnh, cộng hai chiều, cổng SiLU, chiếu về dim, logit theo vector của từng bệnh
        y = y.view(batch, 2, self.inner, total)[..., length:].sum(dim = 1).transpose(1, 2)         # (b, K, inner)
        out = self.out_proj((y * F.silu(z[:, length:].float())).to(z.dtype))
        return (out * self.class_weight).sum(dim = -1) + self.class_bias


# ============================================================
# Đối chứng XA: (b, L, in_features) token ảnh --> (b, số bệnh) logit; L phải bằng `tokens` (mã vị trí học được theo lưới của stage 4)
class DiseaseQueryAttention(nn.Module):
    def __init__(self, num_classes, in_features, tokens, dim = DIM, heads = HEADS, hidden = HIDDEN):
        super().__init__()
        self.proj = nn.Linear(in_features, dim)
        self.position = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.queries = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.norm_tokens = nn.LayerNorm(dim)
        self.norm_queries = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first = True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.class_weight = nn.Parameter(torch.randn(num_classes, dim) * dim ** -0.5)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, tokens):

        # Kiểm tra số token khớp mã vị trí
        if tokens.size(1) != self.position.size(1):
            raise ValueError(f"Cần {self.position.size(1)} token (lưới stage 4 lúc dựng mô hình), nhận {tokens.size(1)}")
        keys = self.norm_tokens(self.proj(tokens) + self.position)
        queries = self.queries.unsqueeze(0).expand(tokens.size(0), -1, -1)
        out = queries + self.attention(self.norm_queries(queries), keys, keys, need_weights = False)[0]
        out = out + self.mlp(self.norm_mlp(out))
        return (out * self.class_weight).sum(dim = -1) + self.class_bias


# ============================================================
# Mô hình đầy đủ: ccmm (StitchCXR) + đầu đọc theo truy vấn bệnh
class DiseaseQueryCXR(stx.StitchCXR):
    def __init__(self, num_classes, readout = "dq", stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False, pretrained = True, drop_path_rate = 0.0, image_size = None):

        # Kiểm tra đầu đọc và mã StitchCXR đã ghim
        if readout not in MODEL_NAMES:
            raise ValueError(f"readout '{readout}' không hợp lệ: {list(MODEL_NAMES)}")
        pinned_sha256 = dict(pinned_sha256 or {})
        if STITCH_SOURCE.name in pinned_sha256 and sha256_file(STITCH_SOURCE) != pinned_sha256[STITCH_SOURCE.name]:
            raise RuntimeError(f"{STITCH_SOURCE}: SHA-256 khác bản đã ghim trong model_kwargs")

        # 1. ccmm như models/run_stitch.py: lớp nối bình phương tối thiểu, đầu GAP + Linear 768 --> số lớp
        super().__init__(num_classes, layout = LAYOUT, stitch_init = stitch_init, pinned_sha256 = pinned_sha256, grad_checkpoint = grad_checkpoint,
                         pretrained = pretrained, drop_path_rate = drop_path_rate)

        # 2. Đầu đọc và α (khởi tạo 0): lớp mới (LR đầu phân loại); PRETRAINED_MODULES giữ như ccmm
        self.readout_name = readout
        tokens = (int(image_size or config.IMAGE_SIZE) // 32) ** 2
        self.readout = DiseaseQueryScan(num_classes, stx.FEATURES) if readout == "dq" else DiseaseQueryAttention(num_classes, stx.FEATURES, tokens)
        self.alpha = nn.Parameter(torch.zeros(()))

    # Tham số không weight decay: như ccmm (A_logs, Ds, dt_projs_bias, cả của DQ) cộng token bệnh và mã vị trí (quy ước timm cho cls token / pos embed)
    def no_weight_decay(self):
        return super().no_weight_decay() | {name for name, _ in self.named_parameters() if name.rsplit(".", 1)[-1] in ("queries", "position")}

    def forward(self, x):
        x = self.stage_features(x, len(self.layout) - 1)                                           # (b, 768, h / 32, w / 32)
        head = self.mamba.classifier                                                               # LayerNorm2d --> GAP --> flatten của VMamba (head = Identity)
        normed = head.permute(head.norm(x))
        pooled = head.flatten(head.avgpool(normed))                                                # Đúng đặc trưng mà ccmm đưa vào đầu phân loại
        tokens = normed.flatten(2).transpose(1, 2)                                                 # (b, h · w, 768) theo hàng
        return self.classifier(pooled) + self.alpha * self.readout(tokens)

    # FLOPs selective scan (quy ước 9·L·K·D·N như vm_ras): các stage VMamba cộng phép quét của DQ
    def uncounted_flops(self, height, width):
        total = super().uncounted_flops(height, width)
        if self.readout_name == "dq":
            total += 9 * ((height // 32) * (width // 32) + self.readout.queries.size(0)) * self.readout.A_logs.numel()
        return total
