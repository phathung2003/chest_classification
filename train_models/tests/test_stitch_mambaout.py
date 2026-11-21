# Kiểm thử ConvNeXt-MambaOut CXR (models/stitch_mambaout.py, đối chứng ccoo): đường đi và hình dạng (NCHW --> NHWC), stage 3-4 + MlpHead trùng MambaOut-T
# của timm khi cùng trọng số, gradient, ghim SHA-256 tệp lớp nối, khởi tạo từ checkpoint, gradient checkpointing, evaluate_locked dựng được mô hình.
# Không cần GPU. WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_mambaout.py
# Có GPU thì chạy thêm test_gpu_*: một bước huấn luyện BF16 ở chế độ tất định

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

import timm
import torch

import models.stitch_mambaout as mo
from models.vmamba_cxr import sha256_file

SIZE = 64                                                                   # Ảnh 64 px: sau stage 2 là 8 x 8, stage 3 là 4 x 4, stage 4 là 2 x 2


def make(seed = 0, **kwargs):
    torch.manual_seed(seed)
    return mo.StitchMambaOutCXR(3, pretrained = False, **kwargs)


# Đường đi: ConvNeXt stage 1-2 (NCHW) --> lớp nối --> NHWC --> stage 3-4 của MambaOut --> MlpHead (2304) --> đầu phân loại
def test_path_and_shapes():
    model = make().eval()
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        features = model.cnn.stages[1](model.cnn.stages[0](model.cnn.stem(x)))
        assert features.shape == (2, 192, SIZE // 8, SIZE // 8)
        hidden = model.stage(2, model.stitches["1"](features).permute(0, 2, 3, 1))
        assert hidden.shape == (2, SIZE // 16, SIZE // 16, 384)
        hidden = model.stage(3, hidden)
        assert hidden.shape == (2, SIZE // 32, SIZE // 32, 576)
        assert model.features(x).shape == (2, mo.FEATURES)
        out = model(x)
        assert torch.equal(out, model.classifier(model.mambaout.head(hidden)))
    assert out.shape == (2, 3) and torch.isfinite(out).all()


# Stage 3-4 + MlpHead của mô hình trùng MambaOut-T của timm mang cùng trọng số, trên cùng đầu vào NHWC sau stage 2
def test_matches_timm_mambaout():
    model = make(seed = 1).eval()
    reference = timm.create_model(mo.MAMBAOUT_WEIGHTS, pretrained = False, num_classes = 0).eval()
    state = reference.state_dict()
    own = model.mambaout.state_dict()
    assert own and set(own) <= set(state)
    state.update(own)
    reference.load_state_dict(state, strict = True)
    hidden = torch.randn(2, SIZE // 8, SIZE // 8, 192)
    with torch.no_grad():
        expected = reference.forward_head(reference.stages[3](reference.stages[2](hidden)))
        assert torch.allclose(model.mambaout.head(model.stage(3, model.stage(2, hidden))), expected, atol = 1e-6)


# Mọi tham số nhận gradient; không còn khối thừa của hai backbone; tên mô hình, nhóm LR backbone
def test_gradients_and_names():
    model = make(seed = 2).train()
    model(torch.randn(2, 3, SIZE, SIZE)).sum().backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
    assert not missing, f"tham số không nhận gradient: {missing[:5]}"
    assert not any(key.startswith(("cnn.stages.2.", "cnn.stages.3.", "cnn.head.", "mambaout.stem.", "mambaout.stages.0.", "mambaout.stages.1.")) for key in model.state_dict())
    assert mo.model_name(512) == "ConvNeXt-MambaOut CXR ccoo 512px"
    assert model.PRETRAINED_MODULES == ("cnn", "mambaout", "stitches")
    assert mo.stitch_path().name == "stitch_c2o_stage2.pt"
    print(f"    tham số: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} triệu")


# Tệp lớp nối (khi đã có): đúng SHA-256 thì nạp được, sai thì báo lỗi; khởi tạo từ checkpoint; gradient checkpointing; evaluate_locked dựng đúng lớp
def test_stitch_init_from_checkpointing_and_evaluate_locked():
    from analysis.evaluate_locked import build_model
    path = mo.stitch_path()
    if path.is_file():
        model = make()
        model.load_stitch(model.stitches["1"], {path.name: sha256_file(path)})
        try:
            model.load_stitch(model.stitches["1"], {path.name: "0" * 64})
        except RuntimeError:
            pass
        else:
            raise AssertionError("Phải từ chối tệp lớp nối khác bản đã ghim")
    else:
        print(f"    (bỏ qua phần lớp nối: chưa có {path.name})")
    x = torch.randn(2, 3, SIZE, SIZE)
    source = make(seed = 3).eval()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint_path = Path(directory) / "best_model.pt"
        torch.save({"model_state_dict": source.state_dict()}, checkpoint_path)
        loaded = make(seed = 4, init_from = str(checkpoint_path)).eval()
        with torch.no_grad():
            assert torch.equal(loaded(x), source(x))
    plain, saving = make(seed = 5).train(), make(seed = 5, grad_checkpoint = True).train()
    out_plain, out_saving = plain(x), saving(x)
    assert torch.allclose(out_plain, out_saving, atol = 1e-6)
    out_plain.sum().backward()
    out_saving.sum().backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), saving.named_parameters()):
        assert torch.allclose(a.grad, b.grad, atol = 1e-5), name
    settings = {"model_name": mo.model_name(512), "model_kwargs": {"stitch_init": "lstsq", "grad_checkpoint": True, "pinned_sha256": {path.name: "0" * 64}}}
    built = build_model(settings, 3)
    assert type(built) is mo.StitchMambaOutCXR and not built.grad_checkpoint


# GPU: một bước huấn luyện BF16 ở chế độ tất định; bỏ qua khi không có CUDA
def test_gpu_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    torch.use_deterministic_algorithms(True)
    try:
        model = make().cuda().train()
        x = torch.randn(2, 3, 128, 128, device = "cuda")
        with torch.autocast("cuda", dtype = torch.bfloat16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).float(), torch.ones(2, 3, device = "cuda"))
        loss.backward()
        assert torch.isfinite(loss)
        bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
        assert not bad, f"gradient thiếu hoặc không hữu hạn: {bad[:5]}"
    finally:
        torch.use_deterministic_algorithms(False)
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
