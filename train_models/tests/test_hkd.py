# Kiểm thử chưng cất dị thể (models/run_hkd.py): kiểm tra thành phần teacher (cùng dữ liệu / độ phân giải / bộ ảnh / lớp), lớp học trò cùng kiến trúc và tham số
# với lớp gốc, nhãn mềm của DistillLoss dùng lại từ models/run_kd.py, evaluate_locked bỏ các khóa chưng cất khi dựng mô hình.
# Không cần GPU. WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_hkd.py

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
import traceback

import numpy as np
import torch

import models.convnext_tiny as convnext
import models.run_hkd as hkd
import models.run_kd as kd
import models.stitch_cxr as stx
import models.vmamba_cxr as vmx

vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU
DISTILL = {"teacher_sha256": "0" * 64, "distill_lambda": 0.5, "distill_code_sha256": "1" * 64}


# Teacher hợp lệ khi mọi lượt cùng độ phân giải, danh sách lớp, hash dữ liệu và bộ ảnh; khác kiến trúc / seed thì được
def test_teacher_errors():
    base = {"model_name": "A", "seed": 42, "image_size": 512, "classes": ["a", "b"], "train_df_hash": "x", "test_df_hash": "y", "config": {"IMAGE_VARIANT": "aligned"}}
    assert hkd.teacher_errors([base, {**base, "model_name": "B", "seed": 43}, dict(base)]) == []
    for change in ({"image_size": 1024}, {"classes": ["a"]}, {"train_df_hash": "z"}, {"test_df_hash": "z"}, {"config": {"IMAGE_VARIANT": None}}):
        assert hkd.teacher_errors([base, {**base, **change}]), change
    assert hkd.teacher_path("het", 1).name == "teacher_het_fold1.csv" and hkd.RUN_TAG == "hkd" and hkd.DISTILL_LAMBDA == 0.5


# Lớp học trò nhận thêm khóa chưng cất nhưng cùng tham số và cùng đầu ra với lớp gốc
def test_students_equal_base_classes():
    x = torch.randn(2, 3, 64, 64)
    torch.manual_seed(0)
    base = stx.StitchCXR(3, layout = "ccmm", pretrained = False).eval()
    student = hkd.StitchCXRHKD(3, layout = "ccmm", pretrained = False, **DISTILL).eval()
    student.load_state_dict(base.state_dict(), strict = True)
    with torch.no_grad():
        assert torch.equal(student(x), base(x))
    torch.manual_seed(0)
    plain = convnext.ConvNeXtTinyBaseline(3, pretrained = False).eval()
    student = hkd.ConvNeXtTinyHKD(3, pretrained = False, **DISTILL).eval()
    student.load_state_dict(plain.state_dict(), strict = True)
    with torch.no_grad():
        assert torch.equal(student(x), plain(x))
    assert hkd.STUDENTS == {stx.StitchCXR: hkd.StitchCXRHKD, convnext.ConvNeXtTinyBaseline: hkd.ConvNeXtTinyHKD}


# DistillLoss (dùng lại của run_kd.py): có chỉ số ảnh --> nhãn mềm (1 - λ) y + λ p_teacher; không có (Validation) --> nhãn cứng
def test_distill_loss_soft_labels():
    teacher = np.array([[0.2, 0.9], [0.6, 0.1], [0.5, 0.5]], dtype = np.float32)
    base = torch.nn.BCEWithLogitsLoss()
    loss = kd.DistillLoss(base, teacher, hkd.DISTILL_LAMBDA)
    logits, targets = torch.randn(2, 2), torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    indices = torch.tensor([2, 0])
    soft = (1 - hkd.DISTILL_LAMBDA) * targets + hkd.DISTILL_LAMBDA * torch.from_numpy(teacher)[indices]
    assert torch.allclose(loss(logits, targets, indices), base(logits, soft))
    assert torch.allclose(loss(logits, targets), base(logits, targets))


# evaluate_locked dựng lớp gốc cho lượt chưng cất (khóa chưng cất chỉ ghi chữ ký)
def test_evaluate_locked_strips_distill_keys():
    from analysis.evaluate_locked import build_model
    settings = {"model_name": "ConvNeXt-VMamba CXR ccmm 512px hkd",
                "model_kwargs": {"layout": "ccmm", "stitch_init": "lstsq", "grad_checkpoint": False, "pinned_sha256": {"x": "0" * 64}, **DISTILL}}
    assert type(build_model(settings, 3)) is stx.StitchCXR
    settings = {"model_name": f"{convnext.MODEL_NAME} CLIS 512px hkd", "model_kwargs": dict(DISTILL)}
    assert type(build_model(settings, 3)) is convnext.ConvNeXtTinyBaseline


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
