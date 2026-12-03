"""Mục tiêu: Đo độ phức tạp tính toán và hiệu năng thực tế ở ảnh vào 512 x 512, cùng một giao thức cho mọi mô hình (prereg/analysis_plan.md mục 7, dòng "2026-12-01 09:00")

static  : tham số (tổng, huấn luyện được); MACs của conv / matmul (đo bằng công thức của torch.utils.flop_counter, cùng bộ đếm với utilities/tracking.py);
          FLOPs của phép toán theo phần tử (ước tính: số phần tử x trọng số theo loại phép toán, bảng ELEMENTWISE_FLOPS);
          FLOPs của selective scan (phân tích: kernel CUDA không lộ ra cho bộ đếm; 9·L·K·D·N mỗi SS2D như uncounted_flops() của các mô hình);
          byte ghi ra của các phép di chuyển dữ liệu (gather / scatter / cat / copy / ép kiểu: 0 FLOP nhưng tốn băng thông bộ nhớ);
          theo thành phần (stage, nhánh SS2D / MLP, lớp nối, router, đầu phân loại). Batch 1, eval, không gradient, autocast BF16 như lúc chạy thật.
          Không đo thời gian nên chạy được cả khi GPU đang huấn luyện (khoảng 1 GB VRAM)
runtime : chỉ khi GPU rảnh (không có tiến trình khác, bộ nhớ dùng <= 2000 MiB; --force để bỏ kiểm tra khi chạy thử). Độ trễ batch 1 (chỉ mô hình, ảnh
          tổng hợp đã nằm trên GPU), thông lượng suy luận batch 8 và 32, VRAM đỉnh suy luận, một lần cập nhật huấn luyện như công thức thật (micro-batch 8
          x tích lũy 4, BF16, AdamW fused, chế độ tất định như config.py), VRAM đỉnh huấn luyện, thời gian từng stage (họ StitchCXR); trung vị, tứ phân vị.
          Thêm số kernel CUDA mỗi lượt (suy luận b1, micro-bước huấn luyện b8) và độ trễ / thông lượng khi chạy lại bằng CUDA Graph (cùng phép tính, không
          có chi phí khởi chạy kernel từ CPU): tách phần "nhiều phép toán nhỏ" khỏi phần tính toán thật của GPU (nhóm đo riêng, không phải cấu hình triển khai)
Quy ước: MAC = một phép nhân + một phép cộng; FLOPs của conv / matmul = 2 x MACs. FLOPs tổng = 2 x MACs + FLOPs theo phần tử + FLOPs quét (không có quy
ước "FLOPs = 2 x MACs" cho cả mô hình). Không đo: độ trễ đầu-cuối (đọc ảnh, tiền xử lý), EMA, bộ nạp dữ liệu.

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/profile_complexity.py static
    python analysis/profile_complexity.py runtime --models ccmm tsr50
"""
# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"                         # cuBLAS tất định (DETERMINISTIC_ALGORITHMS)
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"                                # mamba-ssm >= 2.3 ở chế độ tất định: lưu autotune kernel Triton

# Khai báo thư viện
import argparse
import gc
import json
import re
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import FlopCounterMode, flop_registry
from torch.utils.module_tracker import ModuleTracker

import config
import models.mambavision_cxr as mvx
import models.stitch_cgs as cgs
import models.stitch_cxr as stx
import models.stitch_tsr as tsr
import models.vmamba_cxr as vmx
from models.convnext_tiny import ConvNeXtTinyBaseline
from models.densenet121 import DenseNetBaseline
from models.stitch_attention import StitchAttentionCXR
from models.stitch_duo import StitchDuoCXR
from models.stitch_mambaout import StitchMambaOutCXR

SIZE = 512                                                                  # Ảnh vào cố định của nghiên cứu
CLASSES = 14
TRAIN_IMAGES, VALIDATION_IMAGES = 69_235, 17_289                            # Fold 1
OUTPUT = ROOT_DIR / "training_results" / "explore" / "arch512" / "complexity"

# Mô hình (không tải trọng số ImageNet, lớp nối đơn vị: độ phức tạp và tốc độ không phụ thuộc trọng số; DenseNet-121 luôn tải trọng số torchvision)
MODELS = {
    "densenet121"  : lambda: DenseNetBaseline(CLASSES),
    "convnext_t"   : lambda: ConvNeXtTinyBaseline(CLASSES, pretrained = False),
    "vmamba_t"     : lambda: vmx.VMambaCXR(CLASSES, mixer = "vm_ras", pretrained = False),
    "mambavision_t": lambda: mvx.MambaVisionCXR(CLASSES, pretrained = False),
    "ccoo"         : lambda: StitchMambaOutCXR(CLASSES, stitch_init = "identity", pretrained = False),
    "ccaa"         : lambda: StitchAttentionCXR(CLASSES, stitch_init = "identity", pretrained = False, image_size = SIZE),
    "duo"          : lambda: StitchDuoCXR(CLASSES, stitch_init = "identity", pretrained = False),
    **{layout: (lambda layout = layout: stx.StitchCXR(CLASSES, layout = layout, stitch_init = "identity", pretrained = False)) for layout in ("ccmm", "cccm", "ccmc", "cmmm")},
    "cgs"          : lambda: cgs.GuidedStitchCXR(CLASSES, stitch_init = "identity", pretrained = False),
    **{name: (lambda ratio = ratio, selection = selection: tsr.SelectiveStitchCXR(CLASSES, keep_ratio = ratio, selection = selection, stitch_init = "identity",
                                                                                    pretrained = False)) for name, (ratio, selection) in tsr.VARIANTS.items()},
}

# FLOPs theo phần tử: tên phép toán aten --> (FLOPs mỗi phần tử, cơ sở đếm: "out" = phần tử đầu ra, "in" = phần tử đầu vào, "kernel" = phần tử đầu ra x diện tích cửa sổ)
# Mỗi hàm siêu việt (exp, log, erf, tanh, sqrt) tính 1 FLOP. sigmoid = neg + exp + add + div; SiLU = sigmoid + mul; GELU (erf) = mul + erf + add + 2 mul;
# softplus = exp + add + log; LayerNorm = trung bình + trừ + bình phương + cộng dồn phương sai + chuẩn hóa + nhân + cộng; BatchNorm (eval) = trừ, nhân, nhân, cộng
ELEMENTWISE_FLOPS = {
    **{name: (1, "out") for name in ("add", "sub", "mul", "div", "rsub", "neg", "abs", "where", "masked_fill", "clamp", "clamp_min", "clamp_max", "maximum",
                                      "minimum", "relu", "threshold", "hardtanh", "exp", "log", "log1p", "sqrt", "rsqrt", "erf", "tanh", "pow", "reciprocal",
                                      "eq", "ne", "lt", "le", "gt", "ge", "bitwise_not", "logical_and", "logical_or", "remainder", "floor_divide")},
    **{name: (2, "out") for name in ("addcmul", "addcdiv", "lerp")},
    "sigmoid": (4, "out"), "silu": (5, "out"), "gelu": (5, "out"), "softplus": (3, "out"),
    "native_layer_norm": (7, "out"), "_native_batch_norm_legit_no_training": (4, "out"), "native_batch_norm": (4, "out"), "cudnn_batch_norm": (4, "out"),
    "_softmax": (5, "out"), "mean": (1, "in"), "sum": (1, "in"), "_adaptive_avg_pool2d": (1, "in"),
    "avg_pool2d": (1, "kernel"), "max_pool2d_with_indices": (1, "kernel"),
}
# Phép di chuyển dữ liệu (0 FLOP, đếm byte ghi ra) và phép chỉ đổi cách nhìn tensor (không đếm)
DATA_MOVEMENT = {"gather", "scatter", "scatter_add", "index_select", "index", "index_put", "cat", "stack", "copy_", "clone", "_to_copy", "flip", "roll",
                 "repeat", "constant_pad_nd", "new_zeros", "zeros", "zeros_like", "full", "full_like", "fill_", "empty_like", "topk", "sort", "argsort",
                 "searchsorted", "arange", "masked_select", "nonzero", "expand_copy", "_unsafe_index"}
VIEWS = {"view", "_unsafe_view", "reshape", "permute", "transpose", "t", "expand", "unsqueeze", "squeeze", "flatten", "slice", "select", "split", "split_with_sizes",
         "chunk", "unbind", "as_strided", "alias", "detach", "_reshape_alias", "unflatten", "narrow", "lift_fresh", "empty", "empty_strided", "contiguous",
         "lift_fresh_copy", "_local_scalar_dense", "item", "is_same_size", "dropout", "native_dropout", "squeeze_", "unsqueeze_", "t_", "as_strided_",
         "new_empty", "new_empty_strided"}


# ============================================================
# Bộ đếm: mỗi phép toán aten tính cho module sâu nhất đang chạy (không đếm trùng giữa module cha và con)
class ComplexityCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.tracker = ModuleTracker()
        self.macs = defaultdict(float)                                         # fqn --> MACs (conv / matmul)
        self.flops = defaultdict(float)                                        # fqn --> FLOPs theo phần tử
        self.bytes = defaultdict(float)                                        # fqn --> byte ghi ra của phép di chuyển dữ liệu
        self.unknown = defaultdict(int)                                        # Phép toán không có trong bảng (báo cáo, không đếm)

    def __enter__(self):
        self.tracker.__enter__()
        return super().__enter__()

    def __exit__(self, *args):
        super().__exit__(*args)
        self.tracker.__exit__(*args)

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        packet, name = func._overloadpacket, func._overloadpacket.__name__
        if name not in ELEMENTWISE_FLOPS and name not in DATA_MOVEMENT and name.endswith("_") and name[:-1] in ELEMENTWISE_FLOPS:
            name = name[:-1]                                                    # Bản tại chỗ (relu_, add_, ...) đếm như bản thường
        owner = max(self.tracker.parents, key = len)

        # 1. Conv / matmul: cùng công thức với FlopCounterMode (FLOPs = 2 x MACs)
        if packet in flop_registry:
            self.macs[owner] += flop_registry[packet](*args, **kwargs, out_val = out) / 2
            return out

        # 2. Phép toán theo phần tử
        outputs = [value for value in tree_leaves(out) if isinstance(value, torch.Tensor)]
        if name in ELEMENTWISE_FLOPS and outputs:
            weight, basis = ELEMENTWISE_FLOPS[name]
            count = outputs[0].numel()
            if basis == "in":
                count = next(value for value in tree_leaves(args) if isinstance(value, torch.Tensor)).numel()
            elif basis == "kernel":
                kernel = list(args[1]) if isinstance(args[1], (list, tuple)) else [args[1]]
                count *= int(kernel[0]) ** 2 if len(kernel) == 1 else int(np.prod(kernel))           # Cửa sổ vuông cho dạng một số
            self.flops[owner] += weight * count

        # 3. Di chuyển dữ liệu
        elif name in DATA_MOVEMENT:
            self.bytes[owner] += sum(value.numel() * value.element_size() for value in outputs)
        elif name not in VIEWS:
            self.unknown[name] += 1
        return out


# Thành phần của một fqn (tương đối với mô hình gốc). Họ StitchCXR (ccmm, cgs, tsr, ...) chia theo stage và nhánh; mô hình khác theo 3 cấp tên đầu
def component(name):
    rules = (
        (r"^cnn\.(stem|stages\.0)(\.|$)", "CNN stage 1 (gồm stem)"),
        (r"^cnn\.stages\.(\d)(\.|$)", lambda m: f"CNN stage {int(m.group(1)) + 1}"),
        (r"^stitches(\.|$)", "Lớp nối"),
        (r"^mamba\.patch_embed(\.|$)", "VMamba patch embed"),
        (r"^mamba\.layers\.(\d)\.downsample(\.|$)", lambda m: f"Giảm mẫu vào stage {int(m.group(1)) + 2} (VMamba)"),
        (r"^mamba\.layers\.(\d)\.blocks\.\d+\.(norm|op)(\.|$)", lambda m: f"VMamba stage {int(m.group(1)) + 1}: nhánh SS2D"),
        (r"^mamba\.layers\.(\d)\.blocks\.\d+\.(norm2|mlp)(\.|$)", lambda m: f"VMamba stage {int(m.group(1)) + 1}: MLP"),
        (r"^mamba\.layers\.(\d)(\.blocks(\.\d+)?)?$", lambda m: f"VMamba stage {int(m.group(1)) + 1}: cộng dư"),
        (r"^(mamba\.classifier|classifier|cnn\.head|cnn\.norm_pre)(\.|$)", "Chuẩn hóa cuối + pooling + đầu phân loại"),
        (r"^router(\.|$)", "Router (TSR)"),
        (r"^guides(\.|$)", "Conv dẫn hướng (CGS)"),
        (r"^$", "Mã ngoài module (chọn / đặt token, hoán vị)"),
    )
    for pattern, label in rules:
        match = re.match(pattern, name)
        if match:
            return label(match) if callable(label) else label
    return ".".join(name.split(".")[:3])


# FLOPs quét theo stage (họ StitchCXR, quy ước 9·L·K·D·N của uncounted_flops; TSR: stage 3 quét K token); mô hình khác: tổng từ uncounted_flops()
# Trả về: dict thành phần --> FLOPs
def scan_flops(model):
    if not hasattr(model, "uncounted_flops"):
        return {}
    if not isinstance(model, stx.StitchCXR):
        return {"Selective scan (tổng, phân tích)": float(model.uncounted_flops(SIZE, SIZE))}
    result = {}
    for stage, family in enumerate(model.layout):
        if family == "m":
            tokens = (SIZE // (4 * 2 ** stage)) ** 2
            if isinstance(model, tsr.SelectiveStitchCXR) and stage == tsr.SPARSE_STAGE:
                tokens = model.keep_tokens(tokens)
            result[f"VMamba stage {stage + 1}: nhánh SS2D"] = float(sum(9 * tokens * b.op.k_group * b.op.d_inner * b.op.d_state for b in model.mamba.layers[stage].blocks))
    assert abs(sum(result.values()) - model.uncounted_flops(SIZE, SIZE)) < 1, "FLOPs quét theo stage khác uncounted_flops()"
    return result


# ============================================================
# Đo tĩnh một mô hình: batch 1, eval, không gradient, autocast BF16
# Trả về: dict
@torch.no_grad()
def measure_static(name, device):
    model = MODELS[name]().to(device).eval()
    x = torch.randn(1, 3, SIZE, SIZE, device = device)
    root = type(model).__name__
    with torch.autocast(device_type = device.type, dtype = torch.bfloat16, enabled = device.type == "cuda"):
        counter = ComplexityCounter()
        with counter:
            model(x)
        reference = FlopCounterMode(display = False)                           # Đối chiếu tổng MACs với bộ đếm của utilities/tracking.py
        with reference:
            model(x)

    # Gộp theo thành phần (fqn tương đối với mô hình gốc)
    parts = defaultdict(lambda: {"macs": 0.0, "elementwise_flops": 0.0, "scan_flops": 0.0, "data_movement_bytes": 0.0})
    for key, table in (("macs", counter.macs), ("elementwise_flops", counter.flops), ("data_movement_bytes", counter.bytes)):
        for fqn, value in table.items():
            relative = "" if fqn in ("Global", root) else fqn[len(root) + 1:] if fqn.startswith(root + ".") else fqn
            parts[component(relative)][key] += value
    for part, value in scan_flops(model).items():
        parts[part]["scan_flops"] += value
    for part in parts.values():
        part["flops"] = 2 * part["macs"] + part["elementwise_flops"] + part["scan_flops"]

    # Tổng
    total = {key: sum(part[key] for part in parts.values()) for key in ("macs", "elementwise_flops", "scan_flops", "data_movement_bytes", "flops")}
    assert abs(2 * total["macs"] - reference.get_total_flops()) <= 1e-6 * reference.get_total_flops() + 1, f"{name}: MACs khác FlopCounterMode"
    result = {
        "model": name, "class": root, "image_size": SIZE, "batch_size": 1, "precision": "bf16 autocast" if device.type == "cuda" else "fp32",
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        **total, "flops_mac_part": 2 * total["macs"],
        "components": {part: dict(values) for part, values in sorted(parts.items(), key = lambda item: -item[1]["flops"])},
        "unknown_ops": dict(counter.unknown),
    }
    if isinstance(model, tsr.SelectiveStitchCXR):
        result["stage3_tokens_kept"] = model.keep_tokens((SIZE // 16) ** 2)
    del model, x
    return result


# ============================================================
# Thời gian trung vị / tứ phân vị (giây) của fn, đồng bộ GPU trước và sau mỗi lần
def timings(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append(time.perf_counter() - started)
    return float(np.median(values)), float(np.percentile(values, 25)), float(np.percentile(values, 75))


# Số kernel CUDA của một lần gọi fn (torch.profiler; gồm cả memcpy / memset)
def count_kernels(fn):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]) as profiler:
        fn()
        torch.cuda.synchronize()
    return int(sum(event.count for event in profiler.key_averages() if event.device_type == torch.autograd.DeviceType.CUDA))


# Độ trễ suy luận khi chạy lại bằng CUDA Graph (cùng phép tính, không có chi phí khởi chạy kernel từ CPU; autocast không cache như yêu cầu của CUDA Graph)
# Trả về: dict thời gian (ms) hoặc chuỗi lỗi nếu mô hình có phép toán không ghi được vào graph
def graph_timing(model, x, warmup, repeats):
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.bfloat16, cache_enabled = False):
            for _ in range(3):
                model(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.bfloat16, cache_enabled = False):
            model(x)
        median, low, high = timings(graph.replay, warmup, repeats)
        return {"ms_median": median * 1000, "ms_q25": low * 1000, "ms_q75": high * 1000, "images_per_second": x.size(0) / median}
    except Exception as error:                                              # Ghi lại, không dừng cả bảng
        return f"lỗi: {type(error).__name__}: {error}"[:300]


# Nhiệt độ / xung nhịp SM hiện tại của GPU (nvidia-smi)
def gpu_state():
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output = True, text = True, timeout = 10).stdout.strip().splitlines()[0]
        temperature, clock, memory, utilization = (float(value) for value in text.split(","))
        return {"temperature_c": temperature, "sm_clock_mhz": clock, "memory_used_mib": memory, "utilization_percent": utilization}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}


# GPU rảnh: bộ nhớ dùng <= 2000 MiB như các launcher (nvidia-smi trong WSL không liệt kê tiến trình của GPU)
def gpu_idle():
    return gpu_state().get("memory_used_mib", 1e9) <= 2000


# Đo thời gian chạy một mô hình (GPU rảnh): suy luận theo `batches` (giao thức: 1, 8, 32), một lần cập nhật huấn luyện như công thức thật
# (micro-batch `train_batch` x tích lũy 4; giao thức: 8), thời gian từng stage. batches / train_batch nhỏ hơn chỉ để chạy thử khi GPU đang bận
# Trả về: dict ("oom" ở mục nào hết bộ nhớ)
def measure_runtime(name, warmup, repeats, batches = (1, 8, 32), train_batch = 8):
    device = torch.device("cuda")
    result = {"model": name, "image_size": SIZE, "precision": "bf16 autocast", "train_micro_batch": train_batch, "gpu_before": gpu_state()}
    model = MODELS[name]().to(device)

    # 1. Suy luận (eval, không gradient): độ trễ batch 1, thông lượng batch 8 / 32, VRAM đỉnh
    model.eval()
    for batch in batches:
        x = torch.randn(batch, 3, SIZE, SIZE, device = device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
                median, low, high = timings(lambda: model(x), warmup, repeats if batch == 1 else max(10, repeats // 4))
            result[f"inference_b{batch}"] = {"ms_median": median * 1000, "ms_q25": low * 1000, "ms_q75": high * 1000, "images_per_second": batch / median,
                                             "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}
        except torch.cuda.OutOfMemoryError:
            result[f"inference_b{batch}"] = "oom"
        del x

    # 2. Số kernel CUDA của một lượt suy luận batch 1; độ trễ batch 1 và thông lượng batch 8 khi chạy bằng CUDA Graph (tách chi phí khởi chạy kernel
    #    từ CPU khỏi thời gian tính của GPU)
    x = torch.randn(1, 3, SIZE, SIZE, device = device)
    with torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
        result["kernels_inference_b1"] = count_kernels(lambda: model(x))
    result["inference_b1_graph"] = graph_timing(model, x, warmup, repeats)
    graph_batch = 8 if 8 in batches else max(batches)
    result[f"inference_b{graph_batch}_graph"] = graph_timing(model, torch.randn(graph_batch, 3, SIZE, SIZE, device = device), warmup, max(10, repeats // 4))
    del x
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Thời gian từng stage ở batch 1 (họ StitchCXR): t(stage <= i) - t(stage <= i - 1)
    if isinstance(model, stx.StitchCXR):
        x = torch.randn(1, 3, SIZE, SIZE, device = device)
        cumulative = []
        with torch.no_grad(), torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
            for last in range(len(model.layout)):
                cumulative.append(timings(lambda: model.stage_features(x, last), warmup, repeats)[0] * 1000)
        result["stage_ms_b1"] = [round(value - (cumulative[i - 1] if i else 0.0), 3) for i, value in enumerate(cumulative)]
        del x

    # 4. Một lần cập nhật huấn luyện: micro-batch train_batch x tích lũy 4, BF16, AdamW fused, chế độ tất định như config.py; số kernel của một micro-bước
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-4, fused = True)
    x = torch.randn(train_batch, 3, SIZE, SIZE, device = device)
    y = (torch.rand(train_batch, CLASSES, device = device) > 0.9).float()

    def micro_step():
        with torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
        loss.backward()
        optimizer.zero_grad(set_to_none = True)

    def update():
        optimizer.zero_grad(set_to_none = True)
        for _ in range(4):
            with torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), y) / 4
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        result[f"kernels_training_microstep_b{train_batch}"] = count_kernels(micro_step)
        median, low, high = timings(update, 2, max(5, repeats // 10))
        rate = 4 * train_batch / median
        evaluation = result.get("inference_b8")
        result["training_update"] = {
            "seconds_median": median, "seconds_q25": low, "seconds_q75": high, "images_per_second": rate,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3, "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
            "estimated_hours_per_epoch": (TRAIN_IMAGES / rate + (VALIDATION_IMAGES / evaluation["images_per_second"] if isinstance(evaluation, dict) else 0)) / 3600,
        }
    except torch.cuda.OutOfMemoryError:
        result["training_update"] = "oom"
    except RuntimeError as error:                                           # Ví dụ phép toán không có bản tất định: ghi lại, không dừng cả bảng
        result["training_update"] = f"lỗi: {error}"[:300]
    finally:
        torch.use_deterministic_algorithms(False)
    result["gpu_after"] = gpu_state()
    del model, optimizer, x, y
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ============================================================
# Bảng đọc được (tiếng Việt) cho phần static
def static_table(results):
    lines = [f"Độ phức tạp ở ảnh {SIZE} x {SIZE}, batch 1, eval (MACs: đo; FLOPs theo phần tử: ước tính theo bảng; FLOPs quét: phân tích 9·L·K·D·N)",
             f"{'Mô hình':<14} {'Tham số (M)':>11} {'MACs (G)':>9} {'2xMACs (G)':>10} {'Phần tử (G)':>11} {'Quét (G)':>8} {'FLOPs (G)':>9} {'Di chuyển (MB)':>14}"]
    for r in results:
        lines.append(f"{r['model']:<14} {r['parameters'] / 1e6:>11.2f} {r['macs'] / 1e9:>9.2f} {r['flops_mac_part'] / 1e9:>10.2f} {r['elementwise_flops'] / 1e9:>11.2f} "
                     f"{r['scan_flops'] / 1e9:>8.3f} {r['flops'] / 1e9:>9.2f} {r['data_movement_bytes'] / 1e6:>14.1f}")
    for r in results:
        lines.append(f"\n{r['model']} theo thành phần (MACs G | FLOPs G | % FLOPs | di chuyển MB)")
        for part, values in r["components"].items():
            lines.append(f"  {part:<48} {values['macs'] / 1e9:>7.3f} | {values['flops'] / 1e9:>7.3f} | {100 * values['flops'] / r['flops']:>5.1f}% | {values['data_movement_bytes'] / 1e6:>8.1f}")
        if r["unknown_ops"]:
            lines.append(f"  Phép toán không có trong bảng (không đếm): {r['unknown_ops']}")
    return "\n".join(lines)


# Bảng đọc được cho phần runtime
def runtime_table(results):
    def cell(entry, key, scale = 1.0, digits = 1):
        if isinstance(entry, dict):
            return f"{entry[key] * scale:.{digits}f}"
        return "-" if entry is None else ("OOM" if entry == "oom" else "lỗi")
    lines = [f"Hiệu năng thực tế ở ảnh {SIZE} x {SIZE}, BF16 (độ trễ: trung vị [tứ phân vị], chỉ mô hình; huấn luyện: micro-batch 8 x 4 + AdamW, chế độ tất định;",
             "graph = chạy lại bằng CUDA Graph, bỏ chi phí khởi chạy kernel từ CPU; kernel = số kernel CUDA của một lượt suy luận b1 / một micro-bước huấn luyện b8)",
             f"{'Mô hình':<14} {'Trễ b1 (ms)':>20} {'Graph b1':>8} {'Ảnh/s b8':>9} {'Graph b8':>9} {'Ảnh/s b32':>10} {'VRAM b32':>8} {'HL ảnh/s':>9} {'VRAM HL':>7} "
             f"{'Giờ/epoch':>9} {'Kernel':>12}  Stage (ms, b1)"]
    for r in results:
        b1 = r.get("inference_b1")
        latency = f"{b1['ms_median']:.2f} [{b1['ms_q25']:.2f}; {b1['ms_q75']:.2f}]" if isinstance(b1, dict) else cell(b1, None)
        train = r.get("training_update")
        kernels = f"{r.get('kernels_inference_b1', '-')} / {r.get('kernels_training_microstep_b8', '-')}"
        label = r["model"] if r.get("rounds", 1) == 1 else f"{r['model']} #{r['round']}"
        lines.append(f"{label:<14} {latency:>20} {cell(r.get('inference_b1_graph'), 'ms_median', digits = 2):>8} {cell(r.get('inference_b8'), 'images_per_second'):>9} "
                     f"{cell(r.get('inference_b8_graph'), 'images_per_second'):>9} {cell(r.get('inference_b32'), 'images_per_second'):>10} "
                     f"{cell(r.get('inference_b32'), 'peak_allocated_gb', digits = 2):>8} {cell(train, 'images_per_second'):>9} {cell(train, 'peak_allocated_gb', digits = 2):>7} "
                     f"{cell(train, 'estimated_hours_per_epoch', digits = 2):>9} {kernels:>12}  {r.get('stage_ms_b1', '-')}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description = "Độ phức tạp tính toán (static) và hiệu năng thực tế (runtime) ở ảnh vào 512 x 512")
    parser.add_argument("mode", choices = ("static", "runtime"))
    parser.add_argument("--models", nargs = "+", default = list(MODELS), choices = list(MODELS))
    parser.add_argument("--warmup", type = int, default = 20)
    parser.add_argument("--repeats", type = int, default = 100)
    parser.add_argument("--rounds", type = int, default = 1, help = "runtime: số vòng đo, mỗi vòng đo lần lượt mọi mô hình (xen kẽ, giảm ảnh hưởng của nhiệt / xung nhịp)")
    parser.add_argument("--tag", default = "", help = "Hậu tố tên tệp kết quả, ví dụ all / e0")
    parser.add_argument("--batches", nargs = "+", type = int, default = [1, 8, 32], help = "runtime: batch suy luận (giao thức 1 8 32; nhỏ hơn chỉ để chạy thử)")
    parser.add_argument("--train-batch", type = int, default = 8, help = "runtime: micro-batch huấn luyện (giao thức 8; nhỏ hơn chỉ để chạy thử)")
    parser.add_argument("--force", action = "store_true", help = "runtime: bỏ kiểm tra GPU rảnh (chỉ để chạy thử, số đo không dùng được)")
    parser.add_argument("--output", type = Path, default = OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents = True, exist_ok = True)
    stamp = f"{args.tag + '_' if args.tag else ''}{time.strftime('%Y%m%d_%H%M%S')}"
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = torch.cuda.is_available()
    environment = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    # Kiểm tra GPU (static cần CUDA: kernel quét CUDA không lộ ra cho bộ đếm, bản PyTorch trên CPU thì bị đếm thêm; runtime cần GPU rảnh)
    if not torch.cuda.is_available():
        raise SystemExit("Cần CUDA: trên CPU selective scan chạy bản PyTorch và bị bộ đếm tính thêm vào MACs / FLOPs theo phần tử")
    if args.mode == "runtime" and not args.force and not gpu_idle():
        raise SystemExit(f"GPU đang bận ({gpu_state()}): không đo thời gian (số đo sai và có thể làm lượt kia hết bộ nhớ)")

    results = []
    rounds = 1 if args.mode == "static" else max(1, args.rounds)
    for number in range(1, rounds + 1):
        for name in args.models:
            torch.manual_seed(0)
            print(f"[{time.strftime('%H:%M:%S')}] {args.mode} {name} (vòng {number}/{rounds})", flush = True)
            if args.mode == "static":
                results.append(measure_static(name, torch.device("cuda")))
            else:
                results.append({**measure_runtime(name, args.warmup, args.repeats, tuple(args.batches), args.train_batch), "round": number, "rounds": rounds})
            gc.collect()
            torch.cuda.empty_cache()

    # Ghi kết quả
    text = static_table(results) if args.mode == "static" else runtime_table(results)
    if args.mode == "runtime" and (args.force or args.batches != [1, 8, 32] or args.train_batch != 8):
        text = "CHẠY THỬ (--force hoặc batch khác giao thức): số đo không dùng được\n" + text
    (args.output / f"{args.mode}_{stamp}.json").write_text(json.dumps({"environment": environment, "results": results}, ensure_ascii = False, indent = 1), encoding = "utf-8")
    (args.output / f"{args.mode}_{stamp}.txt").write_text(text + "\n", encoding = "utf-8")
    print(text)


if __name__ == "__main__":
    main()
