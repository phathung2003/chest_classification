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

import config
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx
from models.vmamba_cxr import sha256_file

# ============================================================
# ConvNeXt-VMamba TSR CXR: ccmm với định tuyến token do CNN dẫn hướng ở stage 3 (token-selective routing; khám phá 2026-12-01, prereg/analysis_plan.md mục 7)
# Mục tiêu: Nhánh hiệu quả (Efficiency) của mô hình lai ở ảnh vào cố định 512 px. Ở ccmm, 8 khối VSS của stage 3 (lưới 32 x 32 = 1.024 token) chiếm khoảng
# một nửa MACs, và phần quét 4 tuyến cùng các phép hoán vị token làm ccmm chậm gần gấp đôi ConvNeXt-T dù MACs chỉ hơn khoảng 9% (số đo lúc khởi động lượt chạy).
# TSR để CNN quyết định token nào đi qua các khối Mamba của stage 3; token còn lại giữ nguyên đặc trưng vào stage (đi qua nhánh tắt), không bị xóa
# ** Giả thuyết (chưa kiểm chứng): dấu hiệu trên X-quang ngực thưa về không gian, và macro AUROC của ccmm bị giới hạn bởi nhiễu nhãn hơn là sức chứa
#    (hơn 20 biến thể cấu trúc nằm trong ±0,002 quanh ccmm), nên xử lý Mamba trên một phần token do CNN chọn giữ được AUROC với chi phí thấp hơn
# ** Gần với Mixture-of-Depths (Raposo et al., 2024: top-k token mỗi khối, nhân đầu ra với trọng số router) và tỉa token cho Vision Mamba
#    (Zhan et al., NeurIPS 2024). Khác ở chỗ router là CNN stage 2, chọn một lần cho cả stage, không xóa token, và phép quét 4 tuyến chạy trên tập con
#    theo đúng thứ tự của từng tuyến. Chưa rà soát tài liệu đầy đủ: không tuyên bố tính mới
#
# Kiến trúc (layout ccmm, ảnh 512 px; stage 3 lưới h x w = 32 x 32, L = 1.024 token, giữ K = round(ρ·L) token):
#   1. ccmm như models/stitch_cxr.py tới đầu vào stage 3: X (b, 384, h, w) sau downsample của VMamba
#   2. Chọn token (một lần cho cả stage) theo `selection`:
#      "routed": điểm s = p + r. p = tiên nghiệm trung tâm (-4 x bình phương khoảng cách chuẩn hóa tới tâm ảnh; ảnh đã căn đường giữa cơ thể).
#                r = conv 1 x 1 trên [trung bình 2 x 2; max 2 x 2] của CNN stage 2 (trước lớp nối, như CGS), khởi tạo 0 nên bước 0 chọn đúng tập của "prior".
#                Cổng g = 1 + tanh(r) nhân phần cập nhật của stage ở token được chọn (cách của Mixture-of-Depths để router nhận gradient; g = 1 ở bước 0)
#      "prior" : chỉ tiên nghiệm trung tâm, tập cố định cho mọi ảnh (đối chứng: router học được có cần không)
#      "grid"  : bàn cờ (i + j chẵn), phủ đều ảnh, chỉ ρ = 0,5 (đối chứng: chọn vùng có cần không)
#   3. Mỗi khối VSS của stage 3 chỉ cập nhật K token đã chọn (thứ tự raster); token khác giữ nguyên:
#      LayerNorm, in_proj, conv 3 x 3 theo kênh, SiLU trên lưới đầy đủ (ngữ cảnh cục bộ đúng như ccmm) --> lấy K token -->
#      quét 4 tuyến chỉ trên K token, theo đúng thứ tự của từng tuyến (hàng / cột, xuôi / ngược) --> LayerNorm --> out_proj --> cộng dư;
#      MLP + cộng dư trên K token
#   4. Đặt K token trở lại lưới (routed: X + g·(cập nhật)) --> stage 4 VMamba đầy đủ --> GAP + Linear như ccmm
#   ρ = 1 thì trùng ccmm (kiểm thử). Thêm 385 tham số (routed) hoặc 0 (prior, grid)
#
# Nhóm LR: hai backbone, lớp nối và router dùng LR backbone (router nằm giữa mạng như lớp nối); đầu phân loại là nhóm lớp mới
# Không hỗ trợ gradient checkpointing khối VSS (ở 512 px ccmm không cần, 3,4 GB)
# pinned_sha256 (models/run_detail.py tự điền): models/stitch_cxr.py (lớp cha), models/vmamba_cxr.py, models/clis_mamba.py và tệp lớp nối c --> m của ccmm

LAYOUT = "ccmm"
STITCH_SOURCE = Path(stx.__file__).resolve()    # Mã của lớp cha StitchCXR
GUIDE_STAGE = 1                                 # Chỉ số stage (0-3) của bản đồ CNN dùng để chọn token: CNN stage 2
SPARSE_STAGE = 2                                # Stage VMamba xử lý tập con token: stage 3
SELECTIONS = ("routed", "prior", "grid")
VARIANTS = {                                    # Tên dòng lệnh --> (tỉ lệ giữ ρ, cách chọn)
    "tsr50"  : (0.5, "routed"),
    "tsr25"  : (0.25, "routed"),
    "prior50": (0.5, "prior"),
    "grid50" : (0.5, "grid"),
}


# ============================================================
# Tên mô hình theo biến thể và độ phân giải (mặc định IMAGE_SIZE; dùng làm tên thư mục kết quả), ví dụ "ConvNeXt-VMamba CXR ccmm tsr50 512px"
def model_name(variant, size = None):
    return f"{stx.MODEL_NAME} {LAYOUT} {variant} {size or config.IMAGE_SIZE}px"


# ============================================================
# Lấy / đặt lại / hoán vị token trên chiều cuối theo chỉ số riêng của từng ảnh. Backward chỉ dùng gather: backward mặc định của gather là scatter_add,
# ở chế độ tất định torch dùng thuật toán có sắp xếp, chậm khoảng 2 lần (xem models/clis_mamba.py, permute_routes)
# index (b, [k,] n) mở rộng theo các chiều giữa của tensor đích `shape` (b, [k,] c, ...)
def expand_index(index, shape):
    return index.unsqueeze(-2).expand(*shape[:-1], index.size(-1))


# Tập chọn của một stage: index (b, K) tăng dần, slot (b, L) = vị trí của token trong index (token không chọn: giá trị bất kỳ trong [0, K)), kept (b, 1, L)
# Lấy K token: x (b, ..., L) --> (b, ..., K)
class TakeTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, slot, kept):
        ctx.save_for_backward(slot, kept)
        return torch.gather(x, -1, expand_index(index, x.shape))

    @staticmethod
    def backward(ctx, grad):
        slot, kept = ctx.saved_tensors
        return torch.gather(grad, -1, expand_index(slot, grad.shape[:-1] + slot.shape[-1:])).masked_fill(~kept, 0), None, None, None   # Token không chọn: gradient 0


# Đặt K token trở lại: base (b, c, L), source (b, c, K) cùng kiểu --> base với K vị trí index thay bằng source
class PutTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, source, index, slot, kept):
        ctx.save_for_backward(index, kept)
        return torch.where(kept, torch.gather(source, -1, expand_index(slot, base.shape)), base)

    @staticmethod
    def backward(ctx, grad):
        index, kept = ctx.saved_tensors
        return grad.masked_fill(kept, 0), torch.gather(grad, -1, expand_index(index, grad.shape)), None, None, None


# Hoán vị K token theo từng tuyến: x (b, k, d, K), order / inverse (b, k, K) là hoán vị và hoán vị ngược
class PermuteTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inverse):
        ctx.save_for_backward(inverse)
        return torch.gather(x, -1, expand_index(order, x.shape))

    @staticmethod
    def backward(ctx, grad):
        inverse, = ctx.saved_tensors
        return torch.gather(grad, -1, expand_index(inverse, grad.shape)), None, None


# ============================================================
# Phần lõi SS2D (như vmx.route_outputs với 4 tuyến của VMamba) trên K token đã chọn: u (b, d, K) theo thứ tự raster của tập chọn;
# order (b, k, K): tập chọn sắp theo thứ tự quét của tuyến j (order[:, j, t] = chỉ số trong tập chọn của token thứ t trên tuyến j), inverse là hoán vị ngược
# Trả về: (b, k, d, K) đầu ra từng tuyến theo thứ tự raster của tập chọn, trước khi cộng
def sparse_route_outputs(op, u, order, inverse):
    b, d, keep = u.shape
    k, n, r = op.k_group, op.d_state, op.dt_rank

    # Chuỗi K token theo từng tuyến --> chiếu ra dt, B, C theo nhóm tuyến
    us = PermuteTokens.apply(u[:, None].expand(b, k, d, keep), order, inverse)                # (b, k, d, K)
    x_dbl = op.x_proj(us.reshape(b, -1, keep))
    dts, Bs, Cs = torch.split(x_dbl.view(b, k, -1, keep), [r, n, n], dim = 2)
    dts = op.dt_projs(dts.contiguous().view(b, -1, keep))

    # Selective scan một lần cho mọi tuyến (kernel mamba-ssm trên GPU; bản PyTorch của VMamba trên CPU), như vmx.route_outputs
    ys = vmx.vm.selective_scan_fn(us.reshape(b, -1, keep), dts.contiguous().view(b, -1, keep), -op.A_logs.to(torch.float).exp(),
                                  Bs.contiguous(), Cs.contiguous(), op.Ds.to(torch.float), op.dt_projs_bias.view(-1).to(torch.float),
                                  True, True, backend = None if u.is_cuda else "torch")

    # Về thứ tự raster của tập chọn
    return PermuteTokens.apply(ys.view(b, k, d, keep), inverse, order)


# Một khối VSS chỉ cập nhật K token đã chọn: tokens (b, c, K); base (b, c, L) đặc trưng vào stage (token không chọn giữ nguyên); chosen = (index, slot, kept)
# Trả về: (b, c, K)
def sparse_block(block, tokens, base, chosen, order, order_inverse, shape):
    b, c, h, w = shape
    op = block.op

    # 1. Nhánh SS2D: LayerNorm, in_proj, conv 3 x 3, SiLU trên lưới đầy đủ (như forwardv2 của VMamba, v05_noz: không có nhánh z);
    #    quét 4 tuyến trên K token; LayerNorm đầu ra --> out_proj
    full = PutTokens.apply(base, tokens.to(base.dtype), *chosen).view(b, c, h, w)
    u = TakeTokens.apply(op.act(op.conv2d(op.in_proj(block.norm(full)))).flatten(2), *chosen)            # (b, d, K)
    y = op.out_norm(sparse_route_outputs(op, u, order, order_inverse).sum(1).unsqueeze(-1)).to(u.dtype)   # (b, d, K, 1)
    tokens = tokens + block.drop_path(op.dropout(op.out_proj(op.out_act(y))).squeeze(-1))

    # 2. Nhánh MLP trên K token
    return tokens + block.drop_path(block.mlp(block.norm2(tokens.unsqueeze(-1))).squeeze(-1))


# ============================================================
# Mô hình đầy đủ
class SelectiveStitchCXR(stx.StitchCXR):
    def __init__(self, num_classes, keep_ratio = 0.5, selection = "routed", stitch_init = "lstsq", pinned_sha256 = None, grad_checkpoint = False,
                 pretrained = True, drop_path_rate = 0.0):

        # Kiểm tra tỉ lệ giữ, cách chọn, checkpointing và mã lớp cha đã ghim
        if not 0 < float(keep_ratio) <= 1:
            raise ValueError(f"keep_ratio {keep_ratio} phải trong (0, 1]")
        if selection not in SELECTIONS:
            raise ValueError(f"selection '{selection}' không hợp lệ: {list(SELECTIONS)}")
        if selection == "grid" and float(keep_ratio) != 0.5:
            raise ValueError("selection 'grid' (bàn cờ) chỉ có keep_ratio = 0.5")
        if grad_checkpoint:
            raise ValueError("SelectiveStitchCXR không hỗ trợ gradient checkpointing khối VSS")
        pinned_sha256 = dict(pinned_sha256 or {})
        if STITCH_SOURCE.name in pinned_sha256 and sha256_file(STITCH_SOURCE) != pinned_sha256[STITCH_SOURCE.name]:
            raise RuntimeError(f"{STITCH_SOURCE}: SHA-256 khác bản đã ghim trong model_kwargs")

        # 1. ccmm như models/run_stitch.py
        super().__init__(num_classes, layout = LAYOUT, stitch_init = stitch_init, pinned_sha256 = pinned_sha256, grad_checkpoint = False,
                         pretrained = pretrained, drop_path_rate = drop_path_rate)
        self.keep_ratio, self.selection = float(keep_ratio), selection
        self.index_cache = {}                                                   # Tiên nghiệm / bàn cờ theo (h, w, thiết bị)

        # 2. Router (chỉ "routed"): conv 1 x 1 trên [trung bình; max] của CNN stage 2 về lưới stage 3, khởi tạo 0
        if selection == "routed":
            self.router = nn.Conv2d(2 * stx.CHANNELS[GUIDE_STAGE], 1, kernel_size = 1)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)
            self.PRETRAINED_MODULES = ("cnn", "mamba", "stitches", "router")

    # Số token giữ trên lưới L token
    def keep_tokens(self, length):
        return length // 2 if self.selection == "grid" else max(1, min(length, round(self.keep_ratio * length)))

    # Tiên nghiệm trung tâm theo thứ tự raster: -4 x bình phương khoảng cách chuẩn hóa từ tâm ô tới tâm ảnh, trừ 1e-6 x chỉ số raster để phá thế hòa
    # (chênh lệch nhỏ nhất giữa hai khoảng cách khác nhau trên lưới 32 x 32 là 8 / 1024, lớn hơn nhiều so với 1e-6 x 1023)
    # Trả về: (L,) float32
    def prior(self, h, w, device):
        key = ("prior", h, w, str(device))
        if key not in self.index_cache:
            rows = (torch.arange(h, device = device, dtype = torch.float32) + 0.5) / h - 0.5
            cols = (torch.arange(w, device = device, dtype = torch.float32) + 0.5) / w - 0.5
            distance = rows[:, None] ** 2 + cols[None, :] ** 2
            self.index_cache[key] = -4 * distance.flatten() - 1e-6 * torch.arange(h * w, device = device, dtype = torch.float32)
        return self.index_cache[key]

    # Chọn token cho cả stage: x (b, c, h, w) đầu vào stage 3; guide (b, 192, 2h, 2w) đặc trưng CNN stage 2 trước lớp nối
    # Trả về: (index (b, K) tăng dần, slot (b, L) vị trí trong index (token không chọn: vị trí chèn, kẹp về K - 1), kept (b, 1, L), logit cổng (b, L) float32 hoặc None)
    def select(self, x, guide):
        b, _, h, w = x.shape
        length, keep = h * w, self.keep_tokens(h * w)
        logit = None

        # Bàn cờ: ô (i, j) có i + j chẵn
        if self.selection == "grid":
            key = ("grid", h, w, str(x.device))
            if key not in self.index_cache:
                cells = torch.arange(length, device = x.device)
                self.index_cache[key] = cells[(cells // w + cells % w) % 2 == 0]
            index = self.index_cache[key][None].expand(b, -1).contiguous()

        # Tiên nghiệm trung tâm (+ router học được): K token điểm cao nhất, sắp lại theo thứ tự raster
        else:
            score = self.prior(h, w, x.device)[None].expand(b, -1)
            if self.selection == "routed":
                factor = guide.size(-1) // w
                pooled = torch.cat([F.avg_pool2d(guide, factor), F.max_pool2d(guide, factor)], dim = 1)
                logit = self.router(pooled).flatten(1).float()
                score = score + logit.detach()
            index = score.topk(keep, dim = 1).indices.sort(dim = 1).values

        # Vị trí của từng token trong tập chọn, tính một lần cho cả stage bằng tìm kiếm nhị phân trên index đã sắp
        cells = torch.arange(length, device = x.device)[None].expand(b, -1).contiguous()
        slot = torch.searchsorted(index, cells).clamp(max = keep - 1)
        kept = (torch.gather(index, 1, slot) == cells).unsqueeze(1)
        return index, slot, kept, logit

    # Stage 3 trên tập con token: x (b, 384, h, w) sau downsample của VMamba --> (b, 384, h, w)
    def sparse_stage(self, x, guide):
        b, c, h, w = x.shape
        index, slot, kept, logit = self.select(x, guide)
        chosen = (index, slot, kept)

        # Thứ tự của tập chọn trên từng tuyến quét (mọi khối của stage dùng cùng bảng tuyến của VMamba)
        _, route_inverse, _, _ = vmx.route_orders(self.mamba.layers[SPARSE_STAGE].blocks[0].op, h, w, x.device)
        order = route_inverse[:, index].permute(1, 0, 2).argsort(dim = -1)       # (b, k, K)
        order_inverse = order.argsort(dim = -1)

        # Các khối VSS chỉ cập nhật K token đã chọn
        base = x.flatten(2)
        start = TakeTokens.apply(base, *chosen)
        tokens = start
        for block in self.mamba.layers[SPARSE_STAGE].blocks:
            tokens = sparse_block(block, tokens, base, chosen, order, order_inverse, x.shape)

        # Cổng của router nhân phần cập nhật (g = 1 + tanh(r)); đặt K token trở lại lưới
        if logit is not None:
            gate = 1 + torch.tanh(TakeTokens.apply(logit.unsqueeze(1), *chosen))                # (b, 1, K)
            tokens = start + gate.to(tokens.dtype) * (tokens - start)
        return PutTokens.apply(base, tokens.to(base.dtype), *chosen).view(b, c, h, w)

    # Đặc trưng sau stage `last` (0-3): như StitchCXR, riêng stage 3 chạy trên tập con token chọn từ CNN stage 2 (trước lớp nối)
    def stage_features(self, x, last, stitched = True):
        guide = None
        for index in range(last + 1):
            if index == SPARSE_STAGE:
                x = self.sparse_stage(self.mamba.layers[index - 1].downsample(x), guide)
            else:
                x = self.stage(index, x)
            if index == GUIDE_STAGE:
                guide = x
            if str(index) in self.stitches and (index < last or stitched):
                x = self.stitches[str(index)](x)
        return x

    # FLOPs của phần quét selective scan cho một ảnh (utilities/tracking.py cộng vào tổng FLOPs), quy ước 9·L·K·D·N như vm_ras; stage 3 quét K token
    def uncounted_flops(self, height, width):
        total = 0
        for stage, family in enumerate(self.layout):
            if family == "m":
                tokens = (height // (4 * 2 ** stage)) * (width // (4 * 2 ** stage))
                tokens = self.keep_tokens(tokens) if stage == SPARSE_STAGE else tokens
                total += sum(9 * tokens * block.op.k_group * block.op.d_inner * block.op.d_state for block in self.mamba.layers[stage].blocks)
        return total
