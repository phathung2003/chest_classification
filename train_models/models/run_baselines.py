"""Huấn luyện ba đối chứng toàn backbone ngày 30/11 (prereg/analysis_plan.md mục 7, dòng 2026-12-02 12:22), models/timm_baselines.py:
  coatnet0   : CoAtNet-0 nguyên bản (lai CNN-Transformer có sẵn)
  mambaout_t : MambaOut-Tiny (Gated CNN, không SSM)
  swin_t     : Swin-T (Transformer thuần, cửa sổ 8 ở 512 px)

Giao thức như ConvNeXt-T, VMamba-T và ccmm (config.CLIS_CONFIG + config.CLIS_PROTOCOL): LR backbone 1e-4, EMA 0,9995, BCE, tối đa 20 epoch,
dừng sớm sau 4 epoch. Hệ số LR đầu phân loại m truyền bằng --lr-multiplier: dò theo prereg/lr_tuning_protocol.md (30% bệnh nhân, lưới 2 / 5 / 10 / 20,
mở rộng 1 / 40 ở biên) như ConvNeXt-T và DenseNet-121, rồi chạy full-data ở m*. Một (mô hình, seed, fold) chạy trong chính tiến trình này;
launcher lo việc chạy lại khi lỗi (lượt dở chạy tiếp từ last_checkpoint.pt). Vì sao file riêng: không đổi chữ ký các lượt cũ.

Ví dụ (WSL2, conda activate mamba-t29):
    python models/run_baselines.py coatnet0 --seed 42 --lr-multiplier 10 --set TRAIN_PATIENT_FRACTION=0.3 PAUSE_AFTER_EPOCH=4
    python models/run_baselines.py coatnet0 --seed 42 --fold 1 --lr-multiplier 10
"""
# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"                                 # cuBLAS tất định (DETERMINISTIC_ALGORITHMS)

# Khai báo thư viện
import argparse
import ast
import copy

import config
import models.timm_baselines as tb
from training.experiment import start_train
from utilities.dataset import NIHChestXrayDataset
from utilities.setting import apply_config

DEFAULT_HEAD_LR = float(config.CLIS_LR_MULTIPLIER["convnext_t"])                  # Mặc định khi không truyền --lr-multiplier: m* của ConvNeXt-T (40)


# ============================================================
# Tham số mô hình: kiến trúc, checkpointing theo BLOCK_GRAD_CHECKPOINT, drop path chỉ ghi khi > 0
def base_kwargs(name):
    kwargs = {"arch": name, "grad_checkpoint": bool(config.BLOCK_GRAD_CHECKPOINT)}
    if float(config.DROP_PATH_RATE) > 0:
        kwargs["drop_path_rate"] = float(config.DROP_PATH_RATE)
    return kwargs


# ============================================================
# Một (mô hình, seed, fold)
def run_child(name, seed, fold, lr_multiplier, overrides):

    # Cấu hình chung của nghiên cứu + ghi đè, một fold
    apply_config({**config.CLIS_CONFIG, **overrides, "SEED": int(seed), "TRAIN_ALL_FOLD": False, "SELECTED_FOLD": [int(fold)]})

    # Tối ưu như ConvNeXt-T: LR backbone 1e-4, đầu phân loại x m
    protocol = copy.deepcopy(config.CLIS_PROTOCOL)
    protocol["optimizer_config"]["new_module_lr_multiplier"] = float(lr_multiplier)

    # Tên mô hình (lượt trên một phần bệnh nhân: hậu tố tune<phần trăm>; RUN_TAG: hậu tố riêng)
    model_name = tb.model_name(name)
    if float(config.TRAIN_PATIENT_FRACTION) < 1:
        model_name = f"{model_name} tune{round(float(config.TRAIN_PATIENT_FRACTION) * 100)}"
    if config.RUN_TAG:
        model_name = f"{model_name} {config.RUN_TAG}"
    return start_train(model_name = model_name, dataset_class = NIHChestXrayDataset, model_factory = tb.TimmBaselineCXR, model_kwargs = base_kwargs(name), **protocol)


def main():
    parser = argparse.ArgumentParser(description = "Đối chứng toàn backbone ngày 30/11 (CoAtNet-0, MambaOut-Tiny, Swin-T)")
    parser.add_argument("name", choices = tuple(tb.ARCHITECTURES))
    parser.add_argument("--seed", type = int, required = True)
    parser.add_argument("--fold", type = int, default = 1, help = "Fold dùng làm Validation")
    parser.add_argument("--lr-multiplier", type = float, default = DEFAULT_HEAD_LR, help = "Hệ số LR đầu phân loại so với LR backbone")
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
    run_child(args.name, args.seed, args.fold, args.lr_multiplier, overrides)


if __name__ == "__main__":
    main()
