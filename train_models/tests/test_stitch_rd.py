# Kiểm thử ConvNeXt-VMamba RD CXR (models/stitch_rd.py): cùng số tham số với ccmm, đường đi (CNN ở ảnh lớn --> giảm mẫu 2 x 2 --> lớp nối RD --> stage 3-4
# trên lưới của ảnh nhỏ hơn 2 lần), trùng phép tính ghép tay từ StitchCXR, gradient, gradient checkpointing nửa CNN, nhóm LR, nạp / ghim tệp lớp nối, FLOPs.
# Không cần GPU (selective scan bản PyTorch của VMamba). WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_rd.py
# Có GPU thì chạy thêm test_gpu_*: một bước huấn luyện BF16 ở chế độ tất định (launcher chạy bước này và đo VRAM ở 1024 px trước khi huấn luyện)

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
import tempfile
import traceback

import torch
import torch.nn.functional as F

import models.clis_mamba as clis
import models.stitch_cxr as stx
import models.stitch_rd as rd
import models.vmamba_cxr as vmx

SIZE = 128                                                                  # Ảnh 128 px: stage 2 của CNN 32 x 32 --> giảm mẫu 16 x 16; stage 3 8 x 8; stage 4 4 x 4
vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU


def make(layout = "ccmm", seed = 0, **kwargs):
    torch.manual_seed(seed)
    return rd.ResolutionDecoupledCXR(3, layout = layout, pretrained = False, **kwargs)


def make_base(layout = "ccmm", seed = 0, **kwargs):
    torch.manual_seed(seed)
    return stx.StitchCXR(3, layout = layout, pretrained = False, **kwargs)


# Lớp nối RD ngẫu nhiên (khác ma trận đơn vị) để phép so sánh có nghĩa
def randomize_stitch(model, seed = 5):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.rd_stitch.weight.copy_(torch.randn(model.rd_stitch.weight.shape, generator = generator) * 0.05 + torch.eye(192).view(192, 192, 1, 1))
        model.rd_stitch.bias.copy_(torch.randn(192, generator = generator) * 0.1)


# ccmm ghép tay: CNN stage 1-2 của `base` --> trung bình 2 x 2 --> lớp nối (trọng số của RD) --> stage 3-4 và đầu của `base`
def manual_forward(base, model, x):
    y = base.stage(1, base.stage(0, x))
    y = model.rd_stitch(F.avg_pool2d(y, 2))
    y = base.stage(3, base.stage(2, y))
    features = base.cnn.head(base.cnn.norm_pre(y)) if base.layout[-1] == "c" else base.mamba.classifier(y)
    return base.classifier(features)


# Cùng số tham số với ccmm (lớp nối RD 192 --> 192 thay đúng chỗ lớp nối 512 px của ccmm); cccc thêm đúng một lớp nối so với ConvNeXt-T
def test_same_parameters_as_ccmm():
    assert clis.count_parameters(make()) == clis.count_parameters(make_base())
    assert clis.count_parameters(rd.ResolutionDecoupledCXR(14, pretrained = False)) == 29_562_542                    # Số tham số ccmm 14 nhãn (prereg dòng 23/11 15:42)
    assert clis.count_parameters(make("cccc")) == clis.count_parameters(make_base("cccc")) + 192 * 192 + 192
    assert len(make().stitches) == 0
    assert rd.model_name("ccmm", 1024) == "ConvNeXt-VMamba CXR ccmm rd 1024px"
    assert rd.stitch_path("ccmm").name == "stitch_rd_c2m_stage2.pt" and rd.stitch_path("cccc").name == "stitch_rd_c2c_stage2.pt"


# Đầu ra trùng ccmm / ConvNeXt-T ghép tay với bước giảm mẫu chèn sau stage 2 (cùng trọng số); kích thước lưới từng stage
def test_matches_manual_composition():
    x = torch.randn(2, 3, SIZE, SIZE)
    for layout in rd.LAYOUTS:
        model, base = make(layout, seed = 1).eval(), make_base(layout, seed = 2).eval()
        randomize_stitch(model)
        base.load_state_dict({name: value for name, value in model.state_dict().items() if not name.startswith("rd_stitch")}, strict = layout == "cccc")
        with torch.no_grad():
            assert model.stage_features(x, 1, stitched = False).shape == (2, 192, SIZE // 16, SIZE // 16)
            assert model.stage_features(x, 2).shape == (2, 384, SIZE // 32, SIZE // 32)
            assert model.stage_features(x, 3).shape == (2, 768, SIZE // 64, SIZE // 64)
            out = model(x)
            assert out.shape == (2, 3)
            assert torch.allclose(out, manual_forward(base, model, x), atol = 1e-5), layout


# Mọi tham số nhận gradient; từ chối layout ngoài (ccmm, cccc) và mã khác bản đã ghim
def test_gradients_and_checks():
    x = torch.randn(2, 3, SIZE, SIZE)
    model = make().train()
    model(x).sum().backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
    assert not missing, f"tham số không nhận gradient: {missing[:5]}"
    for layout in ("mmmm", "cmmm", "mmcc", "ccm"):
        try:
            make(layout)
        except ValueError:
            continue
        raise AssertionError(f"Phải từ chối layout {layout}")
    make(pinned_sha256 = {rd.STITCH_SOURCE.name: vmx.sha256_file(rd.STITCH_SOURCE), stx.VMAMBA_SOURCE.name: vmx.sha256_file(stx.VMAMBA_SOURCE)})
    for pinned in ({rd.STITCH_SOURCE.name: "0" * 64}, {stx.VMAMBA_SOURCE.name: "0" * 64}):
        try:
            make(pinned_sha256 = pinned)
        except RuntimeError:
            continue
        raise AssertionError(f"Phải từ chối mã khác bản đã ghim: {list(pinned)}")


# Gradient checkpointing nửa CNN (và khối VSS) không đổi đầu ra và gradient
def test_checkpointing_equivalence():
    x = torch.randn(2, 3, SIZE, SIZE)
    plain, saving = make(seed = 3, cnn_checkpoint = False).train(), make(seed = 3, cnn_checkpoint = True, grad_checkpoint = True).train()
    out_plain, out_saving = plain(x), saving(x)
    assert torch.allclose(out_plain, out_saving, atol = 1e-6)
    out_plain.sum().backward()
    out_saving.sum().backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), saving.named_parameters()):
        assert torch.allclose(a.grad, b.grad, atol = 1e-5), name


# Nhóm LR: lớp nối RD thuộc nhóm backbone như lớp nối của ccmm, đầu phân loại thuộc nhóm lớp mới
def test_parameter_groups():
    model = make()
    backbone = {id(p) for name in model.PRETRAINED_MODULES for p in getattr(model, name).parameters()}
    assert all(id(p) in backbone for p in model.rd_stitch.parameters())
    assert all(id(p) not in backbone for p in model.classifier.parameters())
    assert {id(p) for p in model.parameters()} - backbone == {id(p) for p in model.classifier.parameters()}


# Nạp tệp lớp nối RD (đúng trọng số), từ chối tệp khác SHA-256 đã ghim, báo thiếu tệp
def test_stitch_file_loading():
    original = stx.STITCH_DIRECTORY
    try:
        with tempfile.TemporaryDirectory() as directory:
            stx.STITCH_DIRECTORY = Path(directory)
            model = make()
            try:
                model.load_rd_stitch({})
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("Phải báo thiếu tệp lớp nối RD")
            weight, bias = torch.randn(192, 192), torch.randn(192)
            path = rd.stitch_path("ccmm")
            torch.save({"weight": weight, "bias": bias}, path)
            model.load_rd_stitch({path.name: vmx.sha256_file(path)})
            assert torch.equal(model.rd_stitch.weight.view(192, 192), weight) and torch.equal(model.rd_stitch.bias, bias)
            try:
                model.load_rd_stitch({path.name: "0" * 64})
            except RuntimeError:
                pass
            else:
                raise AssertionError("Phải từ chối tệp lớp nối khác bản đã ghim")
    finally:
        stx.STITCH_DIRECTORY = original


# FLOPs phần quét: stage 3-4 của RD ở ảnh 1024 px bằng của ccmm ở 512 px
def test_flops():
    assert make().uncounted_flops(1024, 1024) == make_base().uncounted_flops(512, 512) > 0
    assert make("cccc").uncounted_flops(1024, 1024) == 0


# GPU: một bước huấn luyện BF16 ở chế độ tất định (kernel selective scan của mamba-ssm); bỏ qua khi không có CUDA
def test_gpu_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = True
    torch.use_deterministic_algorithms(True)
    try:
        for layout in rd.LAYOUTS:
            model = make(layout).cuda().train()
            x = torch.randn(2, 3, 256, 256, device = "cuda")
            with torch.autocast("cuda", dtype = torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), torch.ones(2, 3, device = "cuda"))
            loss.backward()
            assert torch.isfinite(loss)
            bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
            assert not bad, f"{layout}: gradient thiếu hoặc không hữu hạn: {bad[:5]}"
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
