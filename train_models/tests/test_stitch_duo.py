# Kiểm thử ConvNeXt-VMamba Duo CXR (models/stitch_duo.py): nhánh Mamba trùng ccmm, nhánh CNN trùng ConvNeXt-T khi cùng trọng số, đầu ra gộp,
# DuoLoss (trọng số, chỉ dùng khi huấn luyện, không giữ tham số mô hình), gradient, kiểm tra đầu vào, khởi tạo từ checkpoint, gradient checkpointing,
# evaluate_locked dựng được mô hình. Không cần GPU (selective scan bản PyTorch của VMamba).
# WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_duo.py
# Có GPU thì chạy thêm test_gpu_*: một bước huấn luyện BF16 tất định ở 512 px batch 8 kèm EMA và AdamW, VRAM giữ chỗ đỉnh phải dưới 7,0 GB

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
import tempfile
import traceback

import torch

import models.stitch_cxr as stx
import models.stitch_duo as duo
import models.vmamba_cxr as vmx

SIZE = 64                                                                   # Ảnh 64 px: thân 8 x 8, stage 3 là 4 x 4, stage 4 là 2 x 2
MAX_RESERVED_GB = 7.0                                                       # Ngưỡng VRAM giữ chỗ ở 512 px batch 8 (card 8 GB, chừa phần cho Windows / WSL)
vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU


def make(seed = 0, **kwargs):
    torch.manual_seed(seed)
    return duo.StitchDuoCXR(3, pretrained = False, **kwargs)


# Hai mô hình đơn mang đúng trọng số tương ứng của mô hình Duo: ccmm (thân + nhánh Mamba) và ConvNeXt-T (thân + nhánh CNN, classifier_cnn --> classifier)
def single_models(model):
    state = model.state_dict()
    ccmm = stx.StitchCXR(3, layout = "ccmm", pretrained = False)
    ccmm.load_state_dict({key: value for key, value in state.items() if key in ccmm.state_dict()}, strict = True)
    convnext = stx.StitchCXR(3, layout = "cccc", pretrained = False)
    convnext_state = {key: value for key, value in state.items() if key.startswith("cnn.")}
    convnext_state.update({key.replace("classifier_cnn.", "classifier."): value for key, value in state.items() if key.startswith("classifier_cnn.")})
    convnext.load_state_dict(convnext_state, strict = True)
    return ccmm.eval(), convnext.eval()


# Nhánh Mamba = ccmm, nhánh CNN = ConvNeXt-T (cùng trọng số); đầu ra gộp = trung bình logit; thuộc tính output chọn nhánh
def test_branches_match_single_models():
    model = make(seed = 1).eval()
    ccmm, convnext = single_models(model)
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        z_cnn, z_mamba = model.forward_branches(x)
        assert torch.allclose(z_mamba, ccmm(x), atol = 1e-6)
        assert torch.allclose(z_cnn, convnext(x), atol = 1e-6)
        assert torch.allclose(model(x), (z_cnn + z_mamba) / 2, atol = 1e-6)
        for output, expected in (("cnn", z_cnn), ("mamba", z_mamba)):
            model.output = output
            assert torch.allclose(model(x), expected, atol = 1e-6), output
    assert z_cnn.shape == (2, 3) and torch.isfinite(z_cnn).all() and torch.isfinite(z_mamba).all()


# Khóa thêm so với ccmm chỉ thuộc nhánh CNN; tên mô hình, nhóm LR backbone
def test_names_and_parameter_groups():
    model = make()
    extra = set(model.state_dict()) - set(stx.StitchCXR(3, layout = "ccmm", pretrained = False).state_dict())
    assert extra and all(key.startswith(("cnn.stages.2.", "cnn.stages.3.", "cnn.head.", "classifier_cnn.")) for key in extra), sorted(extra)[:5]
    assert duo.model_name(512) == "ConvNeXt-VMamba Duo CXR 512px"
    assert model.PRETRAINED_MODULES == ("cnn", "mamba", "stitches")
    assert not any(name.startswith(model.PRETRAINED_MODULES) for name in ("classifier.weight", "classifier_cnn.weight"))
    print(f"    tham số: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} triệu")


# DuoLoss: huấn luyện = 1/2 BCE(z) + 1/4 BCE(z_cnn) + 1/4 BCE(z_mamba), mọi tham số nhận gradient; chấm = BCE(z), không giữ logit nhánh; không chứa tham số mô hình
def test_duo_loss():
    model = make(seed = 2).train()
    assert duo.latest_model() is model
    base = torch.nn.BCEWithLogitsLoss()
    criterion = duo.DuoLoss(base, model).train()
    assert not list(criterion.parameters()) and criterion.weights == duo.LOSS_WEIGHTS
    x, y = torch.randn(2, 3, SIZE, SIZE), torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    z = model(x)
    z_cnn, z_mamba = model.branch_logits
    loss = criterion(z.float(), y)
    assert torch.allclose(loss, 0.5 * base(z, y) + 0.25 * base(z_cnn, y) + 0.25 * base(z_mamba, y))
    loss.backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
    assert not missing, f"tham số không nhận gradient: {missing[:5]}"
    model.eval()
    criterion.eval()
    with torch.no_grad():
        z = model(x)
        assert model.branch_logits is None
        assert torch.allclose(criterion(z, y), base(z, y))

    # Kiểm tra như vòng huấn luyện thật (lỗi 22/11): criterion vẫn ở chế độ train, Validation chạy trên bản EMA, batch huấn luyện cuối có 3 ảnh
    model.train()
    ema = copy.deepcopy(model).eval()
    criterion.train()
    criterion(model(torch.randn(3, 3, SIZE, SIZE)).float(), torch.ones(3, 3))
    assert model.branch_logits is None
    with torch.no_grad():
        z = ema(x)
        assert torch.allclose(criterion(z, y), base(z, y))


# Trọng số loss sai, mã VMamba khác bản đã ghim: báo lỗi; đúng bản đã ghim: dựng được
def test_checks():
    for weights in ((0.5, 0.5), (0.6, 0.3, 0.3), (-0.5, 1.0, 0.5)):
        try:
            make(loss_weights = weights)
        except ValueError:
            continue
        raise AssertionError(f"Phải từ chối loss_weights {weights}")
    make(pinned_sha256 = {stx.VMAMBA_SOURCE.name: vmx.sha256_file(stx.VMAMBA_SOURCE)})
    try:
        make(pinned_sha256 = {stx.VMAMBA_SOURCE.name: "0" * 64})
    except RuntimeError:
        return
    raise AssertionError("Phải từ chối mã VMamba khác bản đã ghim")


# Khởi tạo từ checkpoint cho cùng đầu ra; gradient checkpointing không đổi đầu ra và gradient; FLOPs phần quét như ccmm; evaluate_locked dựng đúng lớp
def test_init_from_checkpointing_and_evaluate_locked():
    from analysis.evaluate_locked import build_model
    x = torch.randn(2, 3, SIZE, SIZE)
    source = make(seed = 3).eval()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "best_model.pt"
        torch.save({"model_state_dict": source.state_dict()}, path)
        loaded = make(seed = 4, init_from = str(path)).eval()
        with torch.no_grad():
            assert torch.equal(loaded(x), source(x))
    plain, saving = make(seed = 5).train(), make(seed = 5, grad_checkpoint = True).train()
    out_plain, out_saving = plain(x), saving(x)
    assert torch.allclose(out_plain, out_saving, atol = 1e-6)
    out_plain.sum().backward()
    out_saving.sum().backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), saving.named_parameters()):
        assert torch.allclose(a.grad, b.grad, atol = 1e-5), name
    assert make().uncounted_flops(512, 512) == stx.StitchCXR(3, layout = "ccmm", pretrained = False).uncounted_flops(512, 512)
    settings = {"model_name": duo.model_name(512), "model_kwargs": {"stitch_init": "lstsq", "grad_checkpoint": True, "pinned_sha256": {"x": "0" * 64}, "loss_weights": [0.5, 0.25, 0.25]}}
    built = build_model(settings, 3)
    assert type(built) is duo.StitchDuoCXR and built.loss_weights == duo.LOSS_WEIGHTS and not built.grad_checkpoint


# GPU: một bước huấn luyện BF16 tất định ở 512 px batch 8 kèm bản EMA và AdamW (như vòng huấn luyện); đo VRAM giữ chỗ đỉnh; bỏ qua khi không có CUDA
def test_gpu_training_step_512():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = True
    torch.use_deterministic_algorithms(True)
    try:
        torch.cuda.reset_peak_memory_stats()
        model = make().cuda().train()
        ema = copy.deepcopy(model).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-4, fused = True)
        criterion = duo.DuoLoss(torch.nn.BCEWithLogitsLoss(), model).train()
        x, y = torch.randn(8, 3, 512, 512, device = "cuda"), torch.ones(8, 3, device = "cuda")
        with torch.autocast("cuda", dtype = torch.bfloat16):
            logits = model(x)
        loss = criterion(logits.float(), y)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
        bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
        assert not bad, f"gradient thiếu hoặc không hữu hạn: {bad[:5]}"
        reserved = torch.cuda.max_memory_reserved() / 1024 ** 3
        print(f"    VRAM giữ chỗ đỉnh ở 512 px batch 8: {reserved:.2f} GB (ngưỡng {MAX_RESERVED_GB} GB)")
        assert reserved < MAX_RESERVED_GB, f"VRAM {reserved:.2f} GB: chạy với --set BLOCK_GRAD_CHECKPOINT=True"
        del model, ema, optimizer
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
