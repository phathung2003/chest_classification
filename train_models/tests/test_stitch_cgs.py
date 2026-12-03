# Kiểm thử ConvNeXt-VMamba CGS CXR (models/stitch_cgs.py): bước 0 trùng ccmm, số hạng dẫn hướng đi đúng tuyến quét và đúng thứ tự quét, gradient, nhóm LR,
# sao chép sâu (EMA) sau forward, số tham số, từ chối gradient checkpointing và mã khác bản đã ghim.
# Không cần GPU (selective scan bản PyTorch của VMamba). WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_cgs.py
# Có GPU thì chạy thêm test_gpu_*: một bước huấn luyện BF16 ở chế độ tất định (launcher chạy bước này trước khi huấn luyện)

# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"

# Khai báo thư viện
import copy
import traceback

import torch

import models.clis_mamba as clis
import models.stitch_cgs as cgs
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx

SIZE = 128                                                                  # Ảnh 128 px: CNN stage 2 16 x 16; stage 3 8 x 8; stage 4 4 x 4
vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU


def make(seed = 0, **kwargs):
    torch.manual_seed(seed)
    return cgs.GuidedStitchCXR(3, pretrained = False, **kwargs)


def make_base(seed = 0):
    torch.manual_seed(seed)
    return stx.StitchCXR(3, layout = "ccmm", pretrained = False)


# Conv dẫn hướng ngẫu nhiên (khác 0) để số hạng dẫn hướng có tác dụng
def randomize_guides(model, scale = 0.02, seed = 7):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for projection in model.guides:
            projection.weight.copy_(torch.randn(projection.weight.shape, generator = generator) * scale)
            projection.bias.copy_(torch.randn(projection.bias.shape, generator = generator) * scale)


# Số tham số = ccmm + 474.320 (8 khối stage 3: 384 x 104 + 104; 2 khối stage 4: 384 x 200 + 200); conv dẫn hướng khởi tạo 0; tên mô hình
def test_parameters_and_init():
    assert clis.count_parameters(make()) == clis.count_parameters(make_base()) + 8 * (384 * 104 + 104) + 2 * (384 * 200 + 200)
    assert len(make().guides) == 10
    assert all(float(p.detach().abs().sum()) == 0 for p in make().guides.parameters())
    assert cgs.model_name(512) == "ConvNeXt-VMamba CXR ccmm cgs 512px"


# Bước 0 trùng ccmm cùng trọng số (conv dẫn hướng bằng 0); dẫn hướng khác 0 thì đầu ra đổi
def test_matches_ccmm_at_init():
    x = torch.randn(2, 3, SIZE, SIZE)
    model, base = make(seed = 1).eval(), make_base(seed = 2).eval()
    base.load_state_dict({name: value for name, value in model.state_dict().items() if not name.startswith("guides.")}, strict = True)
    with torch.no_grad():
        out = model(x)
        assert out.shape == (2, 3)
        assert torch.allclose(out, base(x), atol = 1e-5)
        randomize_guides(model)
        assert (model(x) - out).abs().max() > 1e-4


# Số hạng dẫn hướng của tuyến j chỉ đổi đầu ra của tuyến j (bố cục kênh theo tuyến khớp x_proj); vị trí đầu tiên theo thứ tự quét của tuyến
# (trạng thái rỗng) chỉ phụ thuộc số hạng tại đúng token đó
def test_guide_reaches_right_route():
    model = make(seed = 1).eval()
    op = model.mamba.layers[2].blocks[0].op
    k, r, n = op.k_group, op.dt_rank, op.d_state
    x = torch.randn(1, op.d_inner, 4, 4)
    with torch.no_grad():
        plain = cgs.guided_route_outputs(op, x, None)
        assert torch.allclose(plain, vmx.route_outputs(op, x), atol = 1e-6)                    # Không dẫn hướng: trùng lõi gốc
        order, _, _, _ = vmx.route_orders(op, 4, 4, x.device)
        for route in range(k):
            guide = torch.zeros(1, k * (r + 2 * n), 4, 4)
            guide[:, route * (r + 2 * n) + r + n] = 0.5                                        # Hàng C của tuyến `route`: đọc trạng thái mạnh hơn ở mọi token
            changed = (cgs.guided_route_outputs(op, x, guide) - plain).abs().amax(dim = (0, 2))    # (k, l)
            assert changed[route].max() > 1e-4 and all(changed[j].max() == 0 for j in range(k) if j != route), route
        guide = torch.zeros(1, k * (r + 2 * n), 4, 4)
        first = int(order[0, 0])                                                               # Token raster đứng đầu tuyến 0
        guide.view(1, k * (r + 2 * n), 16)[:, : r, first] = 1.0                                 # dt của tuyến 0 chỉ tại token đó
        changed = (cgs.guided_route_outputs(op, x, guide) - plain).abs().amax(dim = 2)[0, 0]  # (l,) theo thứ tự raster
        assert changed[first] > 0 and changed.count_nonzero() >= 1


# Mọi tham số nhận gradient; nhóm LR; sao chép sâu sau forward / backward (EMA); từ chối checkpointing và mã khác bản đã ghim
def test_gradients_groups_and_checks():
    x = torch.randn(2, 3, SIZE, SIZE)
    model = make().train()
    randomize_guides(model)
    model(x).sum().backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
    assert not missing, f"tham số không nhận gradient: {missing[:5]}"
    assert all(block.op.guide_term is None for stage in cgs.GUIDED_STAGES for block in model.mamba.layers[stage].blocks)
    copy.deepcopy(model)
    backbone = {id(p) for name in model.PRETRAINED_MODULES for p in getattr(model, name).parameters()}
    assert all(id(p) in backbone for p in model.guides.parameters())
    assert {id(p) for p in model.parameters()} - backbone == {id(p) for p in model.classifier.parameters()}
    for kwargs, error in (({"grad_checkpoint": True}, ValueError), ({"pinned_sha256": {cgs.STITCH_SOURCE.name: "0" * 64}}, RuntimeError)):
        try:
            make(**kwargs)
        except error:
            continue
        raise AssertionError(f"Phải từ chối {kwargs}")


# GPU: một bước huấn luyện BF16 ở chế độ tất định (kernel selective scan của mamba-ssm); bỏ qua khi không có CUDA
def test_gpu_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = True
    torch.use_deterministic_algorithms(True)
    try:
        model = make().cuda().train()
        randomize_guides(model)
        x = torch.randn(2, 3, 256, 256, device = "cuda")
        with torch.autocast("cuda", dtype = torch.bfloat16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).float(), torch.ones(2, 3, device = "cuda"))
        loss.backward()
        assert torch.isfinite(loss)
        bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
        assert not bad, f"gradient thiếu hoặc không hữu hạn: {bad[:5]}"
    finally:
        torch.use_deterministic_algorithms(False)
        vmx.vm.WITH_SELECTIVESCAN_MAMBA = False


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
