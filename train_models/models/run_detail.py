"""Huấn luyện vòng kiến trúc ngày 01/12 (prereg/analysis_plan.md mục 7, dòng 07:50 và dòng 09:00): tương tác CNN --> Mamba ở ảnh vào 512 px
  cgs     : ccmm 512 px, Δ / B / C của SS2D stage 3-4 do bản đồ CNN stage 2 dẫn hướng (models/stitch_cgs.py, nhánh hiệu suất)
  tsr50   : ccmm 512 px, CNN stage 2 chọn 50% token đi qua các khối Mamba stage 3 (models/stitch_tsr.py, nhánh hiệu quả)
  tsr25   : như tsr50, giữ 25% token
  prior50 : 50% token gần tâm ảnh, cố định (đối chứng: router học được có cần không)
  grid50  : 50% token theo bàn cờ (đối chứng: chọn vùng có cần không)
  rd_ccmm, rd_cccc: ảnh vào 1024 px (models/stitch_rd.py). RÚT KHỎI vòng này theo dòng 09:00 (ảnh vào cố định 512 px); giữ mã để truy vết, không chạy

Giao thức như ccmm (config.CLIS_CONFIG + config.CLIS_PROTOCOL): LR backbone 1e-4 (lớp nối RD và conv dẫn hướng cùng LR backbone như lớp nối của ccmm),
đầu phân loại x m* của ConvNeXt-T (40) như ccmm, EMA 0,9995, BCE, tối đa 20 epoch, dừng sớm sau 4 epoch. rd_* chạy IMAGE_SIZE = 1024 (bộ ảnh
images_1024_aligned, cùng phép làm giàu tương đối), cgs và tsr / prior / grid chạy 512 px như ccmm (router TSR cùng LR backbone như lớp nối).
Một (mô hình, seed, fold) chạy trong chính tiến trình này như
models/run_hybrid.py; launcher lo việc chạy lại khi lỗi (lượt dở chạy tiếp từ last_checkpoint.pt). Tạm dừng có chủ đích (PAUSE_AFTER_EPOCH) thoát mã 0.
Vì sao file riêng: không đổi chữ ký các lượt cũ. Đối chứng ccmm 512 px và ccmm toàn mạng 1024 px chạy bằng models/run_stitch.py (không sửa).

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/fit_stitch_rd.py --layout ccmm                         --> lớp nối RD (một lần mỗi layout)
    python models/run_detail.py rd_ccmm --seed 42 --set TRAIN_PATIENT_FRACTION=0.3 PAUSE_AFTER_EPOCH=4
    python models/run_detail.py cgs --seed 42 --fold 1
    python models/run_detail.py tsr50 --seed 42 --fold 1
    python models/run_detail.py rd_ccmm --seed 42 --set BATCH_SIZE=4 GRAD_ACCUM_STEPS=8      --> khi VRAM không đủ (batch hiệu dụng vẫn 32)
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
import models.clis_mamba as clis
import models.stitch_cgs as cgs
import models.stitch_cxr as stx
import models.stitch_rd as rd
import models.stitch_tsr as tsr
from models.run_stitch import stitch_hashes
from models.vmamba_cxr import sha256_file
from training.experiment import start_train
from training.train import TrainingPaused
from utilities.dataset import NIHChestXrayDataset
from utilities.setting import apply_config

DEFAULT_HEAD_LR = float(config.CLIS_LR_MULTIPLIER["convnext_t"])                  # Hệ số LR đầu phân loại: m* của ConvNeXt-T, như ccmm
ARCHITECTURES = {                                                                  # Tên dòng lệnh --> (lớp mô hình, độ phân giải, hàm tên mô hình theo đúng độ phân giải đó)
    "rd_ccmm": (rd.ResolutionDecoupledCXR, 512 * rd.FACTOR, lambda: rd.model_name("ccmm", 512 * rd.FACTOR)),
    "rd_cccc": (rd.ResolutionDecoupledCXR, 512 * rd.FACTOR, lambda: rd.model_name("cccc", 512 * rd.FACTOR)),
    "cgs"    : (cgs.GuidedStitchCXR, 512, lambda: cgs.model_name(512)),
    **{name: (tsr.SelectiveStitchCXR, 512, lambda name = name: tsr.model_name(name, 512)) for name in tsr.VARIANTS},
}


# ============================================================
# Tham số mô hình: lớp nối bình phương tối thiểu và SHA-256 các tệp mà phép tính phụ thuộc (tệp mô hình chính đã vào chữ ký thí nghiệm),
# checkpointing (khối VSS theo BLOCK_GRAD_CHECKPOINT; nửa CNN 1024 px của rd_* luôn bật), drop path chỉ ghi khi > 0
# Trả về: dict
def base_kwargs(name):
    pinned = {rd.STITCH_SOURCE.name: sha256_file(rd.STITCH_SOURCE), stx.VMAMBA_SOURCE.name: sha256_file(stx.VMAMBA_SOURCE)}          # Lớp cha StitchCXR, mã VMamba
    if name.startswith("rd_"):
        layout = name.split("_")[1]
        path = rd.stitch_path(layout)
        if not path.is_file():
            raise SystemExit(f"Thiếu tệp lớp nối {path}: chạy python analysis/fit_stitch_rd.py --layout {layout}")
        kwargs = {"layout": layout, "stitch_init": "lstsq", "grad_checkpoint": bool(config.BLOCK_GRAD_CHECKPOINT), "cnn_checkpoint": True,
                  "pinned_sha256": {**pinned, path.name: sha256_file(path)}}
    else:
        clis_source = Path(clis.__file__).resolve()
        kwargs = {"stitch_init": "lstsq", "pinned_sha256": {**pinned, clis_source.name: sha256_file(clis_source), **stitch_hashes(cgs.LAYOUT, "lstsq")}}
        if name in tsr.VARIANTS:                                                   # Tỉ lệ giữ và cách chọn token vào chữ ký qua model_kwargs
            kwargs["keep_ratio"], kwargs["selection"] = tsr.VARIANTS[name]
    if float(config.DROP_PATH_RATE) > 0:
        kwargs["drop_path_rate"] = float(config.DROP_PATH_RATE)
    return kwargs


# ============================================================
# Một (mô hình, seed, fold)
def run_child(name, seed, fold, overrides):
    model_class, size, name_of = ARCHITECTURES[name]

    # Kiểm tra không ghi đè độ phân giải: mỗi mô hình định nghĩa theo đúng một kích thước ảnh
    if int(overrides.get("IMAGE_SIZE", size)) != size:
        raise SystemExit(f"{name} chạy ở {size} px, nhận IMAGE_SIZE = {overrides['IMAGE_SIZE']}")

    # Cấu hình chung của nghiên cứu + kích thước ảnh của mô hình + ghi đè, một fold
    apply_config({**config.CLIS_CONFIG, "IMAGE_SIZE": size, **overrides, "SEED": int(seed), "TRAIN_ALL_FOLD": False, "SELECTED_FOLD": [int(fold)]})

    # Tối ưu như ccmm: LR backbone 1e-4, đầu phân loại x 40
    protocol = copy.deepcopy(config.CLIS_PROTOCOL)
    protocol["optimizer_config"]["new_module_lr_multiplier"] = DEFAULT_HEAD_LR

    # Tên mô hình (lượt trên một phần bệnh nhân: hậu tố tune<phần trăm>; RUN_TAG: hậu tố riêng)
    model_name = name_of()
    if float(config.TRAIN_PATIENT_FRACTION) < 1:
        model_name = f"{model_name} tune{round(float(config.TRAIN_PATIENT_FRACTION) * 100)}"
    if config.RUN_TAG:
        model_name = f"{model_name} {config.RUN_TAG}"
    return start_train(model_name = model_name, dataset_class = NIHChestXrayDataset, model_factory = model_class, model_kwargs = base_kwargs(name), **protocol)


def main():
    parser = argparse.ArgumentParser(description = "Vòng kiến trúc 01/12 (512 px): chọn lọc SSM do CNN dẫn hướng (cgs), định tuyến token do CNN chọn (tsr50, tsr25; đối chứng prior50, grid50)")
    parser.add_argument("name", choices = tuple(ARCHITECTURES))
    parser.add_argument("--seed", type = int, required = True)
    parser.add_argument("--fold", type = int, default = 1, help = "Fold dùng làm Validation")
    parser.add_argument("--set", nargs = "+", default = [], metavar = "KEY=VALUE", help = "Ghi đè hằng số config (giá trị Python, ví dụ BATCH_SIZE=4)")
    args = parser.parse_args()

    # Ghi đè config: giá trị Python (số, tuple, None, True / False), còn lại là chuỗi
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value

    # Tạm dừng có chủ đích không phải lỗi: in điểm tốt nhất tới lúc dừng, thoát mã 0
    try:
        run_child(args.name, args.seed, args.fold, overrides)
    except TrainingPaused as paused:
        print(paused, flush = True)


if __name__ == "__main__":
    main()
