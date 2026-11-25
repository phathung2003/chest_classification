# Kiểm thử ConvNeXt-VMamba DQ / XA CXR (models/dq_mamba.py, hướng B): α = 0 trùng ccmm, DQ khớp phép quét viết tay bằng vòng lặp, đổi thứ tự token bệnh chỉ
# hoán vị logit, số tham số hai đầu gần nhau, gradient, tham số không weight decay, ghim SHA-256 của models/stitch_cxr.py, tên mô hình.
# Không cần GPU. WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_dq_mamba.py
# Có GPU thì chạy thêm test_gpu_*: kernel selective_scan_fn khớp bản tham chiếu, một bước huấn luyện BF16 ở chế độ tất định

# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import traceback

import torch
import torch.nn.functional as F

import models.dq_mamba as dq
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx

vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU
SIZE = 64                                                                   # Ảnh 64 px: stage 4 là 2 x 2 = 4 token


def make(readout, seed = 0, **kwargs):
    torch.manual_seed(seed)
    return dq.DiseaseQueryCXR(3, readout = readout, pretrained = False, stitch_init = "identity", image_size = SIZE, **kwargs)


# Phép quét viết tay (vòng lặp theo thời gian, từng chiều) cho DiseaseQueryScan: kiểm tra cách xếp kênh theo chiều, đảo chuỗi và vị trí token bệnh
def loop_reference(module, tokens):
    batch, length, _ = tokens.shape
    inner, n, r = module.inner, module.d_state, module.dt_rank
    queries = module.queries.unsqueeze(0).expand(batch, -1, -1)
    x, z = module.in_proj(torch.cat([module.proj(tokens), queries], 1)).chunk(2, -1)
    x = F.silu(x)
    total = 0
    for g, sequence in enumerate([x, torch.cat([x[:, :length].flip(1), x[:, length:]], 1)]):
        parts = sequence @ module.x_projs[g].T
        dt, B, C = parts.split([r, n, n], -1)
        delta = F.softplus(dt @ module.dt_projs[g].T + module.dt_projs_bias[g * inner:(g + 1) * inner])
        delta[:, length:] = 0                                               # Δ = 0 ở token bệnh
        A = -torch.exp(module.A_logs[g * inner:(g + 1) * inner])
        D = module.Ds[g * inner:(g + 1) * inner]
        state, outputs = torch.zeros(batch, inner, n), []
        for t in range(sequence.size(1)):
            state = torch.exp(delta[:, t, :, None] * A) * state + delta[:, t, :, None] * B[:, t, None, :] * sequence[:, t, :, None]
            outputs.append((state * C[:, t, None, :]).sum(-1) + D * sequence[:, t])
        total = total + torch.stack(outputs, 1)[:, length:]
    out = module.out_proj(total * F.silu(z[:, length:]))
    return (out * module.class_weight).sum(-1) + module.class_bias


# DQ khớp phép quét viết tay (CPU: selective_scan_ref của mamba-ssm)
def test_scan_matches_loop():
    torch.manual_seed(0)
    module = dq.DiseaseQueryScan(3, 5, dim = 8, d_state = 4, expand = 2, dt_rank = 2).double()
    tokens = torch.randn(2, 6, 5, dtype = torch.float64)
    with torch.no_grad():
        expected = loop_reference(module, tokens)
        got = module(tokens)
    assert got.shape == (2, 3)
    assert torch.allclose(got.double(), expected, atol = 1e-5), (got, expected)


# Đổi thứ tự token bệnh (cùng vector trọng số và bias của từng bệnh) chỉ hoán vị logit: mọi bệnh đọc cùng trạng thái cuối của ảnh (prereg mục 7, dòng 2026-11-25 17:15)
def test_query_order_invariant():
    torch.manual_seed(5)
    module = dq.DiseaseQueryScan(4, 5, dim = 8, d_state = 4, expand = 2, dt_rank = 2).double()
    tokens = torch.randn(2, 6, 5, dtype = torch.float64)
    order = torch.tensor([3, 1, 0, 2])
    with torch.no_grad():
        module.queries.normal_()                                            # Token bệnh cỡ 1 (khởi tạo thật 0,02) để thứ tự, nếu còn ảnh hưởng, lộ rõ
        expected = module(tokens)[:, order]
        for name in ("queries", "class_weight", "class_bias"):
            getattr(module, name).copy_(getattr(module, name)[order])
        got = module(tokens)
    assert torch.allclose(got, expected, atol = 1e-10), (got - expected).abs().max()


# α = 0: logit trùng ccmm có cùng trọng số; đặc trưng GAP đúng đường classifier của VMamba
def test_alpha_zero_matches_ccmm():
    for readout in dq.MODEL_NAMES:
        model = make(readout).eval()
        reference = stx.StitchCXR(3, layout = "ccmm", pretrained = False, stitch_init = "identity").eval()
        state = {key: value for key, value in model.state_dict().items() if not key.startswith(("readout.", "alpha"))}
        reference.load_state_dict(state, strict = True)
        x = torch.randn(2, 3, SIZE, SIZE)
        with torch.no_grad():
            assert torch.allclose(model(x), reference(x), atol = 1e-6), readout
            model.alpha.fill_(0.7)
            out = model(x)
        assert out.shape == (2, 3) and torch.isfinite(out).all() and not torch.allclose(out, reference(x)), readout


# Số tham số hai đầu đọc ở cấu hình thật (14 bệnh, 768 kênh, 256 token): lệch nhau không quá 5%
def test_parameter_counts():
    count = lambda module: sum(p.numel() for p in module.parameters())
    scan, attention = count(dq.DiseaseQueryScan(14, 768)), count(dq.DiseaseQueryAttention(14, 768, 256))
    print(f"    tham số đầu đọc: DQ {scan:,} | XA {attention:,}")
    assert abs(scan - attention) / scan < 0.05


# Gradient: α = 0 thì đầu đọc chưa nhận gradient nhưng α có; α ≠ 0 thì mọi tham số đều nhận
def test_gradients():
    for readout in dq.MODEL_NAMES:
        model = make(readout, seed = 1).train()
        model(torch.randn(2, 3, SIZE, SIZE)).sum().backward()
        assert model.alpha.grad is not None and model.alpha.grad.abs() > 0, readout
        model.zero_grad()
        with torch.no_grad():
            model.alpha.fill_(0.5)
        model(torch.randn(2, 3, SIZE, SIZE)).sum().backward()
        missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
        assert not missing, f"{readout}: tham số không nhận gradient: {missing[:5]}"


# Nhóm LR và weight decay: đầu đọc, α là lớp mới; A_logs / Ds / dt_projs_bias / token bệnh / mã vị trí không weight decay
def test_parameter_groups():
    from training.optimizer import parameter_groups
    for readout, expected in (("dq", {"readout.A_logs", "readout.Ds", "readout.dt_projs_bias", "readout.queries"}), ("xa", {"readout.queries", "readout.position"})):
        model = make(readout, seed = 2)
        assert model.PRETRAINED_MODULES == ("cnn", "mamba", "stitches")
        assert expected <= model.no_weight_decay(), readout
        groups = parameter_groups(model, torch.nn.Identity(), 1e-4, 40.0, True)
        new_ids = {id(p) for group in groups if group["lr"] == 1e-4 * 40.0 for p in group["params"]}
        assert {id(p) for p in model.readout.parameters()} | {id(model.alpha)} <= new_ids, readout
        no_decay = {id(p) for group in groups if group.get("weight_decay") == 0.0 for p in group["params"]}
        assert id(model.alpha) in no_decay and id(model.readout.queries) in no_decay, readout


# Ghim SHA-256 models/stitch_cxr.py; tên mô hình; FLOPs phép quét của DQ được cộng
def test_pin_names_flops():
    try:
        make("dq", pinned_sha256 = {dq.STITCH_SOURCE.name: "0" * 64})
    except RuntimeError:
        pass
    else:
        raise AssertionError("Phải từ chối models/stitch_cxr.py khác bản đã ghim")
    make("dq", pinned_sha256 = {dq.STITCH_SOURCE.name: vmx.sha256_file(dq.STITCH_SOURCE)})
    assert dq.model_name("dq", 512) == "ConvNeXt-VMamba DQ CXR ccmm 512px" and dq.model_name("xa", 512) == "ConvNeXt-VMamba XA CXR ccmm 512px"
    scan, attention = make("dq"), make("xa")
    assert scan.uncounted_flops(512, 512) - attention.uncounted_flops(512, 512) == 9 * (256 + 3) * scan.readout.A_logs.numel()


# GPU: kernel selective_scan_fn (B, C theo nhóm, d_state 64) khớp bản tham chiếu; một bước huấn luyện BF16 ở chế độ tất định; bỏ qua khi không có CUDA
def test_gpu_kernel_and_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    torch.manual_seed(3)
    module = dq.DiseaseQueryScan(14, 768).cuda()
    tokens = torch.randn(2, 256, 768, device = "cuda")
    with torch.no_grad():
        fast = module(tokens)
        dq.selective_scan_fn, saved = dq.selective_scan_ref, dq.selective_scan_fn
        try:
            reference = module(tokens)
        finally:
            dq.selective_scan_fn = saved
    assert torch.allclose(fast, reference, atol = 1e-4), (fast - reference).abs().max()
    torch.use_deterministic_algorithms(True)
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = True
    try:
        for readout in dq.MODEL_NAMES:
            torch.manual_seed(4)
            model = dq.DiseaseQueryCXR(3, readout = readout, pretrained = False, stitch_init = "identity", image_size = 128).cuda().train()
            with torch.no_grad():
                model.alpha.fill_(0.5)
            x = torch.randn(2, 3, 128, 128, device = "cuda")
            with torch.autocast("cuda", dtype = torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), torch.ones(2, 3, device = "cuda"))
            loss.backward()
            assert torch.isfinite(loss), readout
            bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
            assert not bad, f"{readout}: gradient thiếu hoặc không hữu hạn: {bad[:5]}"
    finally:
        torch.use_deterministic_algorithms(False)
        vmx.vm.WITH_SELECTIVESCAN_MAMBA = False
        torch.cuda.empty_cache()


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_")]
    failed = []
    for name, test in tests:
        try:
            test()
            print(f"[ĐẠT] {name}", flush = True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[LỖI] {name}", flush = True)
    print(f"\n{len(failed)} lỗi trên {len(tests)} kiểm thử" + (f": {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
