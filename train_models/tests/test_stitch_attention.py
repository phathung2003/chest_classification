# Kiểm thử ConvNeXt-CoAtNet CXR (models/stitch_attention.py, đối chứng họ attention ccaa): đường đi và hình dạng, stage 3-4 + LayerNorm2d + GAP trùng CoAtNet-0
# của timm khi cùng trọng số, gradient, tham số không weight decay, đổi chuẩn hóa của analysis/fit_stitch_attention.py, ghim SHA-256 tệp lớp nối,
# khởi tạo từ checkpoint, gradient checkpointing.
# Không cần GPU. WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_attention.py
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

import config
import models.stitch_attention as sa
from models.vmamba_cxr import sha256_file

SIZE = 64                                                                   # Ảnh 64 px: sau stage 2 là 8 x 8, stage 3 là 4 x 4, stage 4 là 2 x 2


def make(seed = 0, **kwargs):
    torch.manual_seed(seed)
    return sa.StitchAttentionCXR(3, pretrained = False, image_size = SIZE, **kwargs)


# Đường đi: ConvNeXt stage 1-2 --> lớp nối --> stage 3-4 của CoAtNet (NCHW) --> LayerNorm2d + GAP (768) --> đầu phân loại
def test_path_and_shapes():
    model = make().eval()
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        features = model.cnn.stages[1](model.cnn.stages[0](model.cnn.stem(x)))
        assert features.shape == (2, 192, SIZE // 8, SIZE // 8)
        hidden = model.stage(2, model.stitches["1"](features))
        assert hidden.shape == (2, 384, SIZE // 16, SIZE // 16)
        hidden = model.stage(3, hidden)
        assert hidden.shape == (2, 768, SIZE // 32, SIZE // 32)
        assert model.features(x).shape == (2, sa.FEATURES)
        out = model(x)
        assert torch.allclose(out, model.classifier(model.coatnet.norm(hidden).mean(dim = (2, 3))), atol = 1e-6)
    assert out.shape == (2, 3) and torch.isfinite(out).all()


# Stage 3-4 + LayerNorm2d + GAP của mô hình trùng CoAtNet-0 của timm mang cùng trọng số, trên cùng đầu vào sau stage 2
def test_matches_timm_coatnet():
    model = make(seed = 1).eval()
    reference = timm.create_model(sa.COATNET_WEIGHTS, pretrained = False, num_classes = 0, img_size = SIZE).eval()
    state = reference.state_dict()
    own = model.coatnet.state_dict()
    assert own and set(own) <= set(state)
    state.update(own)
    reference.load_state_dict(state, strict = True)
    hidden = torch.randn(2, 192, SIZE // 8, SIZE // 8)
    with torch.no_grad():
        expected = reference.forward_head(reference.norm(reference.stages[3](reference.stages[2](hidden))))
        assert torch.allclose(model.coatnet.forward_head(model.coatnet.norm(model.stage(3, model.stage(2, hidden))), pre_logits = True), expected, atol = 1e-5)


# Mọi tham số nhận gradient; không còn khối thừa; tên mô hình, nhóm LR backbone, bảng bias vị trí không weight decay
def test_gradients_and_names():
    model = make(seed = 2).train()
    model(torch.randn(2, 3, SIZE, SIZE)).sum().backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
    assert not missing, f"tham số không nhận gradient: {missing[:5]}"
    assert not any(key.startswith(("cnn.stages.2.", "cnn.stages.3.", "cnn.head.", "coatnet.stem.", "coatnet.stages.0.", "coatnet.stages.1.")) for key in model.state_dict())
    assert sa.model_name(512) == "ConvNeXt-CoAtNet CXR ccaa 512px"
    assert model.PRETRAINED_MODULES == ("cnn", "coatnet", "stitches")
    assert sa.stitch_path().name == "stitch_c2a_stage2.pt"
    tables = model.no_weight_decay()
    assert len(tables) == 9 and all(name.endswith("relative_position_bias_table") for name in tables)
    print(f"    tham số ở 512 px: {sum(p.numel() for p in sa.StitchAttentionCXR(14, pretrained = False, image_size = 512).parameters()) / 1e6:.2f} triệu")


# Đổi chuẩn hóa ImageNet --> chuẩn hóa của CoAtNet (mean / std 0,5) trong analysis/fit_stitch_attention.py
def test_fit_normalization():
    from analysis.fit_stitch_attention import CoAtNetStages
    stages = CoAtNetStages(pretrained = False, image_size = SIZE)
    raw = torch.rand(2, 3, 8, 8)
    mean, std = torch.tensor(config.TRANSFORM_NORMALIZE_MEAN).view(1, 3, 1, 1), torch.tensor(config.TRANSFORM_NORMALIZE_STD).view(1, 3, 1, 1)
    assert torch.allclose(stages.convert((raw - mean) / std), (raw - 0.5) / 0.5, atol = 1e-6)
    assert stages.stage_features(torch.randn(1, 3, SIZE, SIZE), sa.BOUNDARY).shape == (1, 192, SIZE // 8, SIZE // 8)


# Tệp lớp nối (khi đã có): đúng SHA-256 thì nạp được, sai thì báo lỗi; khởi tạo từ checkpoint; gradient checkpointing
def test_stitch_init_from_checkpointing():
    path = sa.stitch_path()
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


# GPU: một bước huấn luyện BF16 ở chế độ tất định (attention của CoAtNet qua scaled_dot_product_attention); bỏ qua khi không có CUDA
def test_gpu_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(6)
        model = sa.StitchAttentionCXR(3, pretrained = False, image_size = 128).cuda().train()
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
