"""Huấn luyện các kiến trúc của vòng thử ngày 21/11 (prereg/analysis_plan.md mục 7, dòng 2026-11-21 21:20) và vòng K ngày 23/11 (dòng 2026-11-23 15:42):
  ccoo : ConvNeXt-MambaOut CXR (models/stitch_mambaout.py), đối chứng A3: thay SSM ở stage 3-4 của ccmm bằng khối Gated CNN tiền huấn luyện
  duo  : ConvNeXt-VMamba Duo CXR (models/stitch_duo.py), phương án B1: lai song song hai nhánh trên thân CNN chung, hàm loss DuoLoss
  ccaa : ConvNeXt-CoAtNet CXR (models/stitch_attention.py), khối K1: thay SSM ở stage 3-4 của ccmm bằng attention toàn cục tiền huấn luyện (CoAtNet-0)
  dq   : ConvNeXt-VMamba DQ CXR (models/dq_mamba.py), hướng B: ccmm + đầu đọc DQ-Mamba (14 token bệnh, quét chọn lọc hai chiều)
  xa   : ConvNeXt-VMamba XA CXR (models/dq_mamba.py), đối chứng cùng cỡ của dq: ccmm + đầu đọc cross-attention

Giao thức như ConvNeXt-T, VMamba-T và ccmm (config.CLIS_CONFIG + config.CLIS_PROTOCOL): LR backbone 1e-4, đầu phân loại x m* của ConvNeXt-T (40),
EMA 0,9995, BCE, tối đa 20 epoch, dừng sớm sau 4 epoch. Một (mô hình, seed, fold) chạy trong chính tiến trình này như models/run_kd.py;
launcher lo việc chạy lại khi lỗi (lượt dở chạy tiếp từ last_checkpoint.pt, lượt đã xong được bỏ qua theo chữ ký).
Vì sao file riêng: models/run_arch.py đang được hàng đợi run_folds_base gọi; mọi phép tính mới nằm trong tệp mô hình mới nên chữ ký lượt cũ không đổi.

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/fit_stitch_mambaout.py                     --> lớp nối c --> o của ccoo (một lần)
    python models/run_hybrid.py ccoo --seed 42
    python models/run_hybrid.py duo --seed 42
    python models/run_hybrid.py duo --seed 42 --set BLOCK_GRAD_CHECKPOINT=True      --> khi VRAM không đủ
    python analysis/fit_stitch_attention.py                    --> lớp nối c --> a của ccaa (một lần)
    python models/run_hybrid.py ccaa --seed 42
    python models/run_hybrid.py dq --seed 42                   --> dq, xa dùng lại lớp nối của ccmm (analysis/fit_stitch.py --layout ccmm)
"""
# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"                                 # cuBLAS tất định (DETERMINISTIC_ALGORITHMS)
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"                                        # mamba-ssm >= 2.3 ở chế độ tất định: lưu autotune kernel Triton thay vì cảnh báo

# Khai báo thư viện
import argparse
import ast
import copy

import config
import models.dq_mamba as dq
import models.stitch_attention as sa
import models.stitch_cxr as stx
import models.stitch_duo as duo
import models.stitch_mambaout as mo
import training.train as train_module
from models.run_stitch import stitch_hashes
from models.vmamba_cxr import sha256_file
from training.experiment import start_train
from utilities.dataset import NIHChestXrayDataset
from utilities.setting import apply_config

DEFAULT_HEAD_LR = float(config.CLIS_LR_MULTIPLIER["convnext_t"])                  # Hệ số LR đầu phân loại: m* đã tinh chỉnh của ConvNeXt-T, như ccmm
ARCHITECTURES = {                                                                  # Tên dòng lệnh --> (lớp mô hình, hàm tên mô hình theo độ phân giải)
    "ccoo"  : (mo.StitchMambaOutCXR, mo.model_name),
    "duo"   : (duo.StitchDuoCXR, duo.model_name),
    "ccaa"  : (sa.StitchAttentionCXR, sa.model_name),
    "dq"    : (dq.DiseaseQueryCXR, lambda size = None: dq.model_name("dq", size)),
    "xa"    : (dq.DiseaseQueryCXR, lambda size = None: dq.model_name("xa", size)),
}
NAMES = tuple(ARCHITECTURES)


# ============================================================
# Tham số mô hình: lớp nối bình phương tối thiểu và SHA-256 các tệp mà phép tính phụ thuộc, checkpointing theo BLOCK_GRAD_CHECKPOINT, drop path chỉ ghi khi > 0;
# duo thêm SHA-256 của models/vmamba_cxr.py và trọng số DuoLoss
# Trả về: dict
def base_kwargs(name):
    kwargs = {"stitch_init": "lstsq", "grad_checkpoint": bool(config.BLOCK_GRAD_CHECKPOINT)}
    if name == "ccoo":
        path = mo.stitch_path()
        if not path.is_file():
            raise SystemExit(f"Thiếu tệp lớp nối {path}: chạy python analysis/fit_stitch_mambaout.py")
        kwargs["pinned_sha256"] = {path.name: sha256_file(path)}
    elif name == "ccaa":
        path = sa.stitch_path()
        if not path.is_file():
            raise SystemExit(f"Thiếu tệp lớp nối {path}: chạy python analysis/fit_stitch_attention.py")
        kwargs["pinned_sha256"] = {path.name: sha256_file(path)}
    elif name in ("dq", "xa"):
        kwargs["readout"] = name
        kwargs["pinned_sha256"] = {stx.VMAMBA_SOURCE.name: sha256_file(stx.VMAMBA_SOURCE), dq.STITCH_SOURCE.name: sha256_file(dq.STITCH_SOURCE), **stitch_hashes(dq.LAYOUT, "lstsq")}
    else:
        kwargs["pinned_sha256"] = {stx.VMAMBA_SOURCE.name: sha256_file(stx.VMAMBA_SOURCE), **stitch_hashes(duo.LAYOUT, "lstsq")}
        kwargs["loss_weights"] = list(duo.LOSS_WEIGHTS)
    if float(config.DROP_PATH_RATE) > 0:
        kwargs["drop_path_rate"] = float(config.DROP_PATH_RATE)
    return kwargs


# Thay build_loss của training/train.py: hàm loss gốc của lượt (BCE) bọc trong DuoLoss của mô hình Duo vừa dựng (train.py dựng mô hình trước build_loss)
def duo_build_loss(original):

    def build(loss_config, train_df, classes, device):
        criterion, metadata = original(loss_config, train_df, classes, device)
        model = duo.latest_model()
        return duo.DuoLoss(criterion, model).to(device), {**metadata, "branch_loss_weights": list(model.loss_weights)}

    return build


# ============================================================
# Một (mô hình, seed, fold)
def run_child(name, seed, fold, overrides):

    # Cấu hình chung của nghiên cứu + ghi đè, một fold
    apply_config({**config.CLIS_CONFIG, **overrides, "SEED": int(seed), "TRAIN_ALL_FOLD": False, "SELECTED_FOLD": [int(fold)]})

    # Tối ưu giống ConvNeXt-T, VMamba-T và ccmm: LR backbone 1e-4, đầu phân loại x 40
    protocol = copy.deepcopy(config.CLIS_PROTOCOL)
    protocol["optimizer_config"]["new_module_lr_multiplier"] = DEFAULT_HEAD_LR

    # Duo: hàm loss có thêm hai nhánh
    if name == "duo":
        train_module.build_loss = duo_build_loss(train_module.build_loss)

    # Tên mô hình (lượt trên một phần bệnh nhân: hậu tố tune<phần trăm>; RUN_TAG: hậu tố riêng)
    model_name = ARCHITECTURES[name][1]()
    if float(config.TRAIN_PATIENT_FRACTION) < 1:
        model_name = f"{model_name} tune{round(float(config.TRAIN_PATIENT_FRACTION) * 100)}"
    if config.RUN_TAG:
        model_name = f"{model_name} {config.RUN_TAG}"
    return start_train(model_name = model_name, dataset_class = NIHChestXrayDataset, model_factory = ARCHITECTURES[name][0], model_kwargs = base_kwargs(name), **protocol)


def main():
    parser = argparse.ArgumentParser(description = "Kiến trúc vòng thử 21/11 (ccoo, duo) và vòng K 23/11 (ccaa, dq, xa)")
    parser.add_argument("name", choices = NAMES)
    parser.add_argument("--seed", type = int, required = True)
    parser.add_argument("--fold", type = int, default = 1, help = "Fold dùng làm Validation")
    parser.add_argument("--set", nargs = "+", default = [], metavar = "KEY=VALUE", help = "Ghi đè hằng số config (giá trị Python, ví dụ BLOCK_GRAD_CHECKPOINT=True)")
    args = parser.parse_args()

    # Ghi đè config: giá trị Python (số, tuple, None, True / False), còn lại là chuỗi
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    run_child(args.name, args.seed, args.fold, overrides)


if __name__ == "__main__":
    main()
