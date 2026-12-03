# Kiểm thử đối chứng toàn backbone (models/timm_baselines.py): hình dạng đầu ra, nhóm LR backbone / lớp mới, đổi chuẩn hóa đầu vào,
# weight decay của bảng bias vị trí, khởi tạo từ checkpoint, gradient checkpointing
# Không cần GPU. WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_timm_baselines.py
# Thêm --pretrained để kiểm tra nạp trọng số ImageNet ở 512 px (cần mạng lần đầu)

# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import tempfile
import traceback

import torch

import models.timm_baselines as tb

SIZE = 256                                                                  # Ảnh nhỏ cho CPU; Swin cửa sổ 8 cần cạnh chia hết cho 32 x 8 / 4 --> 256 hợp lệ


def make(arch, seed = 0, **kwargs):
    torch.manual_seed(seed)
    return tb.TimmBaselineCXR(14, arch, pretrained = False, image_size = SIZE, **kwargs)


# Đầu ra (b, 14), hữu hạn, có gradient tới backbone
def test_shapes_and_gradient():
    for arch in tb.ARCHITECTURES:
        model = make(arch).train()
        out = model(torch.randn(2, 3, SIZE, SIZE))
        assert out.shape == (2, 14) and torch.isfinite(out).all(), arch
        out.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters()), arch


# Nhóm LR: backbone và lớp mới đều có tham số, đầu phân loại thuộc nhóm lớp mới
def test_parameter_groups():
    for arch in tb.ARCHITECTURES:
        model = make(arch)
        backbone = {id(p) for p in model.backbone.parameters()}
        head = {id(p) for p in model.classifier.parameters()}
        assert backbone and head and not (backbone & head), arch
        assert model.PRETRAINED_MODULES == ("backbone",)


# Đổi chuẩn hóa: CoAtNet-0 tiền huấn luyện với mean / std 0,5 --> ảnh chuẩn hóa ImageNet được đổi đúng; hai mô hình còn lại giữ nguyên
def test_input_renormalization():
    raw = torch.rand(1, 3, 8, 8)
    imagenet = (raw - torch.tensor(tb.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(tb.IMAGENET_STD).view(1, 3, 1, 1)
    coatnet = make("coatnet0")
    assert torch.allclose(imagenet * coatnet.input_scale + coatnet.input_shift, (raw - 0.5) / 0.5, atol = 1e-5)
    for arch in ("mambaout_t", "swin_t"):
        model = make(arch)
        assert torch.allclose(model.input_scale, torch.ones(1)) and torch.allclose(model.input_shift, torch.zeros(1), atol = 1e-6), arch


# Bảng bias vị trí của Swin-T không bị weight decay (quy ước timm)
def test_no_weight_decay_swin():
    model = make("swin_t")
    names = model.no_weight_decay()
    assert any("relative_position_bias_table" in name for name in names)
    known = {name for name, _ in model.named_parameters()}
    assert all(name in known for name in names if "relative_position_bias_table" in name)


# Khởi tạo từ best_model.pt cho cùng đầu ra; gradient checkpointing không đổi đầu ra
def test_init_from_and_checkpointing():
    for arch in tb.ARCHITECTURES:
        model = make(arch).eval()
        x = torch.randn(1, 3, SIZE, SIZE)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best_model.pt"
            torch.save({"model_state_dict": model.state_dict()}, path)
            loaded = tb.TimmBaselineCXR(14, arch, pretrained = False, image_size = SIZE, init_from = path).eval()
        with torch.no_grad():
            assert torch.allclose(model(x), loaded(x), atol = 1e-5), arch
        torch.manual_seed(0)
        checkpointed = tb.TimmBaselineCXR(14, arch, pretrained = False, image_size = SIZE, grad_checkpoint = True)
        checkpointed.load_state_dict(model.state_dict())
        checkpointed.eval()
        with torch.no_grad():
            assert torch.allclose(model(x), checkpointed(x), atol = 1e-5), arch


# Nạp trọng số ImageNet ở 512 px (chỉ khi truyền --pretrained)
def test_pretrained_512():
    for arch in tb.ARCHITECTURES:
        model = tb.TimmBaselineCXR(14, arch, pretrained = True, image_size = 512).eval()
        with torch.no_grad():
            out = model(torch.randn(1, 3, 512, 512))
        assert out.shape == (1, 14) and torch.isfinite(out).all(), arch


if __name__ == "__main__":
    tests = [test_shapes_and_gradient, test_parameter_groups, test_input_renormalization, test_no_weight_decay_swin, test_init_from_and_checkpointing]
    if "--pretrained" in sys.argv:
        tests.append(test_pretrained_512)
    failed = 0
    for test in tests:
        try:
            test()
            print(f"[ĐẠT] {test.__name__}")
        except Exception:
            failed += 1
            print(f"[LỖI] {test.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} đạt")
    sys.exit(1 if failed else 0)
