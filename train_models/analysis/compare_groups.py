"""So sánh ghép cặp hai cấu hình theo 4 nhóm X-quang (vòng K, prereg/analysis_plan.md mục 7, dòng 2026-11-23 15:42): bootstrap theo bệnh nhân như analysis/compare_clis.py.

Cùng cách đọc tệp (mỗi seed một tệp, xác suất TRUNG BÌNH QUA SEED rồi mới bootstrap), cùng hàm lấy mẫu bệnh nhân (B = COMPARE_BOOTSTRAP_ITERATION, seed 0),
nên Δ macro 14 nhãn và CI của nó trùng compare_clis.py. Δ nhóm = trung bình Δ AUROC các nhãn trong nhóm trên cùng mẫu bootstrap; nhãn không tính được trong
một mẫu (thường là Hernia) bị bỏ khỏi trung bình của mẫu đó, như compare_clis.py. p-value hai phía của 4 nhóm hiệu chỉnh Holm.
Nhóm đặt ngày 23/11 sau khi đã xem Δ theo nhãn của seed 42, nên chỉ là phân tích phụ; riêng nhóm khu trú là đích của quy tắc B (ghi trước khi chạy B):
  focal (khu trú)        : Nodule, Mass
  pleural (màng phổi)    : Effusion, Pneumothorax, Pleural_Thickening
  diffuse (lan tỏa)      : Infiltration, Consolidation, Pneumonia, Edema, Fibrosis
  structural (cấu trúc)  : Cardiomegaly, Emphysema, Atelectasis, Hernia

Ví dụ (WSL2, conda activate mamba-t29; mẫu * do script tự mở rộng):
    python analysis/compare_groups.py
        --a "training_results/nih_chest_xray_14/convnextvmamba_dq_cxr_ccmm_512px/run_1/fold_1/oof_predictions.csv"
        --b "training_results/nih_chest_xray_14/convnextvmamba_cxr_ccmm_512px/run_1/fold_1/oof_predictions.csv"
        --name-a DQ --name-b ccmm --output training_results/explore/vong_k/dq_vs_ccmm_groups.json
"""
# Khai báo utilities
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Khai báo thư viện
import argparse
import glob

import numpy as np

import config
from analysis.compare_clis import load_configuration, p_values
from compare_models import holm
from utilities.file import save_json
from utilities.statistics import _bootstrap_samples, _interval, _macro, auroc_per_class

RADIOGRAPHIC_GROUPS = {
    "focal"     : ["Nodule", "Mass"],
    "pleural"   : ["Effusion", "Pneumothorax", "Pleural_Thickening"],
    "diffuse"   : ["Infiltration", "Consolidation", "Pneumonia", "Edema", "Fibrosis"],
    "structural": ["Cardiomegaly", "Emphysema", "Atelectasis", "Hernia"],
}


# ============================================================
# Bootstrap ghép cặp theo bệnh nhân: Δ macro 14 nhãn và Δ 4 nhóm trên cùng các mẫu; Holm trên 4 nhóm
def paired_radiographic_bootstrap(targets, probabilities_a, probabilities_b, patients, classes, *, bootstrap_iteration, seed, alpha):
    columns = {name: [classes.index(c) for c in members] for name, members in RADIOGRAPHIC_GROUPS.items()}

    def summaries(a, b):
        return {"macro_14": _macro(a) - _macro(b), **{f"group_{name}": _macro(a[index]) - _macro(b[index]) for name, index in columns.items()}}

    point = summaries(auroc_per_class(targets, probabilities_a), auroc_per_class(targets, probabilities_b))
    samples = {key: [] for key in point}
    for rows in _bootstrap_samples(patients, bootstrap_iteration, seed):
        for key, value in summaries(auroc_per_class(targets[rows], probabilities_a[rows]), auroc_per_class(targets[rows], probabilities_b[rows])).items():
            samples[key].append(value)

    result = {}
    for key, values in samples.items():
        low, high = _interval(np.asarray(values), alpha)
        two_sided, _ = p_values(np.asarray(values))
        result[key] = {"difference": float(point[key]), "ci_low": low, "ci_high": high, "p_two_sided": two_sided}
    for name, adjusted in zip(RADIOGRAPHIC_GROUPS, holm([result[f"group_{name}"]["p_two_sided"] for name in RADIOGRAPHIC_GROUPS])):
        result[f"group_{name}"]["p_two_sided_holm"] = None if not np.isfinite(adjusted) else float(adjusted)
    return result


# ============================================================
def main():
    parser = argparse.ArgumentParser(description = "So sánh ghép cặp hai cấu hình theo 4 nhóm X-quang (bootstrap theo bệnh nhân)")
    parser.add_argument("--a", nargs = "+", type = Path, required = True, help = "Tệp dự đoán của cấu hình A (mỗi seed một tệp)")
    parser.add_argument("--b", nargs = "+", type = Path, required = True, help = "Tệp dự đoán của cấu hình B (mỗi seed một tệp)")
    parser.add_argument("--name-a", default = "A")
    parser.add_argument("--name-b", default = "B")
    parser.add_argument("--n-boot", type = int, default = int(config.COMPARE_BOOTSTRAP_ITERATION))
    parser.add_argument("--seed", type = int, default = 0, help = "Seed của bootstrap (đăng ký trước: 0)")
    parser.add_argument("--patient-column", default = config.PATIENT_ID_COLUMN)
    parser.add_argument("--key-column", default = config.IMAGE_ID_COLUMN)
    parser.add_argument("--output", type = Path, default = None)
    args = parser.parse_args()
    alpha = round(1 - config.BOOTSTRAP_CONFIDENCE, 12)
    for side in ("a", "b"):
        paths = [Path(p) for pattern in getattr(args, side) for p in (sorted(glob.glob(str(pattern))) if glob.has_magic(str(pattern)) else [pattern])]
        if not paths:
            parser.error(f"--{side}: không tìm thấy tệp dự đoán nào")
        setattr(args, side, paths)

    # Kiểm tra cùng số seed, cùng lớp, cùng ảnh, cùng nhãn (như compare_clis.py)
    if len(args.a) != len(args.b):
        print(f"CẢNH BÁO: số seed khác nhau ({len(args.a)} và {len(args.b)}); so sánh chính thức phải dùng cùng số seed\n")
    frame_a, classes, seeds_a = load_configuration(args.a, args.key_column)
    frame_b, classes_b, seeds_b = load_configuration(args.b, args.key_column)
    if classes != classes_b or set(frame_a[args.key_column]) != set(frame_b[args.key_column]):
        raise ValueError("Hai cấu hình phải có cùng danh sách lớp và cùng tập ảnh")
    order = frame_b.set_index(args.key_column).index.get_indexer(frame_a[args.key_column])
    seeds_b = seeds_b[:, order]
    if not (frame_b[classes].to_numpy()[order] == frame_a[classes].to_numpy()).all():
        raise ValueError("Nhãn của hai cấu hình không khớp nhau")
    missing = sorted({c for members in RADIOGRAPHIC_GROUPS.values() for c in members if c not in classes})
    if missing:
        raise ValueError(f"Thiếu các lớp của nhóm X-quang: {missing}")

    # So sánh trên xác suất trung bình qua seed
    targets = frame_a[classes].to_numpy(dtype = np.float64)
    result = paired_radiographic_bootstrap(targets, seeds_a.mean(axis = 0), seeds_b.mean(axis = 0), frame_a[args.patient_column].to_numpy(), classes,
                                           bootstrap_iteration = args.n_boot, seed = args.seed, alpha = alpha)
    print(f"{args.name_a} − {args.name_b} | {len(args.a)} và {len(args.b)} seed | {len(targets):,} ảnh | B = {args.n_boot}, seed {args.seed}")
    for key, value in result.items():
        holm_text = f" | p Holm {value['p_two_sided_holm']:.4f}" if value.get("p_two_sided_holm") is not None else ""
        print(f"  {key:18s} Δ {value['difference']:+.4f} [{value['ci_low']:+.4f}; {value['ci_high']:+.4f}] | p {value['p_two_sided']:.4f}{holm_text}")
    if args.output is not None:
        args.output.parent.mkdir(parents = True, exist_ok = True)
        save_json(args.output, {"name_a": args.name_a, "name_b": args.name_b, "predictions_a": [str(p) for p in args.a], "predictions_b": [str(p) for p in args.b],
                                "bootstrap_iteration": args.n_boot, "seed": args.seed, "groups": RADIOGRAPHIC_GROUPS, "comparison": result})


if __name__ == "__main__":
    main()
