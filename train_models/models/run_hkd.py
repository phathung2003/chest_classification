"""Chưng cất từ ensemble dị thể CNN + Mamba (HKD; prereg/analysis_plan.md mục 7, dòng 2026-11-21 21:20, phương án A0-A2).

Khác models/run_kd.py (P2: teacher là 3 seed của chính kiến trúc học trò): teacher là trung bình xác suất của nhiều kiến trúc, thành phần cố định trong prereg
(ConvNeXt-T, DenseNet-121, VMamba-T ras, MambaVision-T x seed 42-44, không có ccmm); học trò ccmm (A1) hoặc ConvNeXt-T (A2) học cùng một teacher.
Dùng lại nguyên phần chưng cất của run_kd.py: DistillLoss (nhãn y' = (1 - λ) y + λ p_teacher, λ = 0,5; Loss Validation với nhãn cứng),
distill_build_loss, differences_from_reference. Chữ ký thí nghiệm chỉ băm tệp lớp mô hình (file này), nên SHA-256 của run_kd.py vào model_kwargs.

Cách làm:
  1. teacher : python models/run_hkd.py teacher het --runs <thư mục lượt> --fold 1
               --> training_results/explore/hkd/teacher_het_fold1.csv và .json (danh sách lượt, seed, SHA-256 best_model.pt, SHA-256 tệp CSV)
  2. train --dry-run <lượt gốc>: không huấn luyện, so cấu hình học trò với lượt gốc cùng seed (chỉ được khác phần chưng cất), mã 0 khi KHỚP
  3. train   : python models/run_hkd.py train ccmm --seed 42 --teacher het   (hậu tố thư mục _hkd)

Ví dụ (WSL2, conda activate mamba-t29):
    python models/run_hkd.py teacher het --runs "training_results/nih_chest_xray_14/convnextt_baseline_v1_clis_512px/run_[123]" ...
    python models/run_hkd.py train ccmm --seed 42 --dry-run training_results/nih_chest_xray_14/convnextvmamba_cxr_ccmm_512px/run_1
    python models/run_hkd.py train convnext_t --seed 42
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

import numpy as np
import torch

import config
import models.convnext_tiny as convnext
import models.run_clis as clis_runner
import models.run_kd as kd
import models.run_stitch as stitch_runner
import models.stitch_cxr as stx
import training.train as train_module
from analysis.evaluate_locked import build_model, expand_runs, sha256_file
from analysis.weight_soup import load_run, predict, prepare_data
from training.experiment import start_train
from utilities.file import save_csv, save_json
from utilities.log import timestamp
from utilities.setting import device_info

RUN_TAG = "hkd"                                                                    # Hậu tố tên mô hình / thư mục kết quả
DISTILL_LAMBDA = 0.5                                                               # λ cố định trong prereg (như P2), không dò
TEACHER_DIRECTORY = config.MODELS_OUTPUT_DIRECTORY / "explore" / "hkd"
NAMES = ("ccmm", "convnext_t")
KD_SOURCE = Path(kd.__file__).resolve()                                            # Mã chưng cất dùng lại (DistillLoss)
SAME_DATA_KEYS = ("image_size", "classes", "train_df_hash", "test_df_hash")        # Mọi lượt teacher phải trùng các khóa này của settings


# Tệp xác suất teacher theo nhãn thành phần (ví dụ "het") trên ảnh huấn luyện của fold
# Trả về: Path
def teacher_path(label, fold):
    return TEACHER_DIRECTORY / f"teacher_{label}_fold{fold}.csv"


# ============================================================
# Lớp học trò: kiến trúc, tham số và trọng số khởi tạo như lớp gốc; chỉ nhận thêm SHA-256 tệp teacher, λ và SHA-256 mã chưng cất để chúng (và file này) vào chữ ký
class StitchCXRHKD(stx.StitchCXR):
    def __init__(self, num_classes, teacher_sha256 = None, distill_lambda = None, distill_code_sha256 = None, **kwargs):
        super().__init__(num_classes, **kwargs)


class ConvNeXtTinyHKD(convnext.ConvNeXtTinyBaseline):
    def __init__(self, num_classes, teacher_sha256 = None, distill_lambda = None, distill_code_sha256 = None, **kwargs):
        super().__init__(num_classes, **kwargs)


STUDENTS = {stx.StitchCXR: StitchCXRHKD, convnext.ConvNeXtTinyBaseline: ConvNeXtTinyHKD}   # Lớp gốc mà run_child truyền --> lớp học trò


# ============================================================
# Các lượt teacher phải cùng dữ liệu (hash train / test), cùng độ phân giải, cùng bộ ảnh và cùng danh sách lớp; khác kiến trúc, khác seed thì được
# Trả về: Danh sách lỗi (rỗng = hợp lệ)
def teacher_errors(settings_list):
    first = settings_list[0]
    variant = lambda settings: settings.get("config", {}).get("IMAGE_VARIANT")
    errors = []
    for index, settings in enumerate(settings_list[1:], start = 2):
        errors += [f"lượt {index}: {key} khác lượt 1" for key in SAME_DATA_KEYS if settings.get(key) != first.get(key)]
        if variant(settings) != variant(first):
            errors.append(f"lượt {index}: IMAGE_VARIANT khác lượt 1")
    return errors


# Teacher: trung bình xác suất của các lượt (nhiều kiến trúc) trên ảnh huấn luyện của fold (không có ảnh Validation của fold)
def make_teacher(label, patterns, fold, workers):
    runs = expand_runs(patterns)
    if not runs:
        raise SystemExit("--runs: không tìm thấy lượt chạy nào")
    loaded = [load_run(run, fold) for run in runs]
    errors = teacher_errors([settings for settings, _ in loaded])
    if errors:
        raise SystemExit("Các lượt teacher không cùng dữ liệu / độ phân giải: " + "; ".join(errors))

    # Suy luận từng lượt trên ảnh huấn luyện của fold (phép biến đổi Validation), cộng dồn xác suất
    train_df, classes = prepare_data(loaded[0][0], workers)
    frame = train_df[train_df["Fold"] != int(fold)].reset_index(drop = True)
    columns = [f"prob_{name}" for name in classes]
    device = device_info()
    total = np.zeros((len(frame), len(classes)), dtype = np.float64)
    members = []
    for run, (settings, state) in zip(runs, loaded):
        model = build_model(settings, len(classes))
        model.load_state_dict(state, strict = True)
        total += predict(model.to(device), settings, frame, classes, device)[columns].to_numpy(dtype = np.float64)
        members.append({"run": str(run), "model_name": settings["model_name"], "seed": int(settings["seed"]),
                        "best_model_sha256": sha256_file(Path(run) / f"fold_{fold}" / "best_model.pt")})
        print(f"Teacher {label}: xong {run} ({settings['model_name']}, seed {settings['seed']})", flush = True)
        del model
        torch.cuda.empty_cache()

    # Lưu trung bình xác suất và danh sách thành phần
    teacher = frame[[config.IMAGE_ID_COLUMN]].copy()
    teacher[columns] = total / len(runs)
    path = teacher_path(label, fold)
    path.parent.mkdir(parents = True, exist_ok = True)
    save_csv(path, teacher)
    save_json(path.with_suffix(".json"), {"label": label, "fold": int(fold), "members": members, "images": len(teacher), "csv_sha256": sha256_file(path), "created_at": timestamp()})
    print(f"Teacher {label}: {len(runs)} lượt, {len(teacher):,} ảnh huấn luyện fold {fold} | {path} | SHA-256 {sha256_file(path)}", flush = True)


# ============================================================
# Thay start_train mà run_child của run_stitch / run_clis gọi: lớp gốc --> lớp học trò, SHA-256 tệp teacher, λ và SHA-256 mã chưng cất vào model_kwargs
# reference khác None: chỉ so cấu hình với lượt gốc rồi thoát (mã 0 khi KHỚP)
def student_start_train(path, distill_lambda, reference = None):

    def start(model_name, dataset_class, model_factory, model_kwargs = None, **protocol):
        if reference is not None:
            differences = kd.differences_from_reference(reference, dict(model_kwargs or {}), protocol)
            print(f"Dry run {model_name} so với {reference}: {'KHỚP' if not differences else 'LỆCH ở ' + ', '.join(differences)}", flush = True)
            sys.exit(1 if differences else 0)
        kwargs = {**(model_kwargs or {}), "teacher_sha256": sha256_file(path), "distill_lambda": float(distill_lambda), "distill_code_sha256": sha256_file(KD_SOURCE)}
        return start_train(model_name = model_name, dataset_class = dataset_class, model_factory = STUDENTS[model_factory], model_kwargs = kwargs, **protocol)

    return start


# Học trò: đúng run_child của lượt gốc, chỉ thay start_train (lớp, model_kwargs) và build_loss (nhãn mềm của teacher)
def train(name, seed, fold, label, reference = None):
    path = teacher_path(label, fold)
    if reference is None:                                                          # Dry run chỉ so cấu hình: chưa cần tệp teacher
        if not path.is_file():
            raise SystemExit(f"Thiếu {path}: chạy python models/run_hkd.py teacher {label} --runs ... trước")
        train_module.build_loss = kd.distill_build_loss(path, DISTILL_LAMBDA)
    start = student_start_train(path, DISTILL_LAMBDA, reference)
    overrides = {"RUN_TAG": RUN_TAG}
    if name == "ccmm":
        stitch_runner.start_train = start
        return stitch_runner.run_child("ccmm", seed, fold, overrides)
    clis_runner.start_train = start
    return clis_runner.run_child("convnext_t", seed, fold, None, overrides)


def main():
    parser = argparse.ArgumentParser(description = "Chưng cất từ ensemble dị thể CNN + Mamba (prereg mục 7, dòng 2026-11-21 21:20, A0-A2)")
    commands = parser.add_subparsers(dest = "command", required = True)
    teacher = commands.add_parser("teacher", help = "Tính xác suất teacher trên ảnh huấn luyện của fold")
    teacher.add_argument("label", help = "Nhãn thành phần teacher, ví dụ het")
    teacher.add_argument("--runs", nargs = "+", required = True, help = "Thư mục lượt chạy teacher; nhận mẫu *")
    teacher.add_argument("--fold", type = int, default = 1)
    teacher.add_argument("--workers", type = int, default = None)
    student = commands.add_parser("train", help = "Huấn luyện học trò")
    student.add_argument("name", choices = NAMES)
    student.add_argument("--seed", type = int, required = True)
    student.add_argument("--fold", type = int, default = 1)
    student.add_argument("--teacher", default = "het", help = "Nhãn thành phần teacher (tệp teacher_<nhãn>_fold<k>.csv)")
    student.add_argument("--dry-run", metavar = "REFERENCE_RUN", default = None, help = "Không huấn luyện: so cấu hình với lượt gốc cùng seed")
    args = parser.parse_args()
    if args.command == "teacher":
        make_teacher(args.label, args.runs, args.fold, args.workers)
    else:
        train(args.name, args.seed, args.fold, args.teacher, args.dry_run)


if __name__ == "__main__":
    main()
