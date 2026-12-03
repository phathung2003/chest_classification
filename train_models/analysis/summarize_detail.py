"""Mục tiêu: Cổng và tổng kết của vòng kiến trúc ngày 01/12 (prereg/analysis_plan.md mục 7, dòng "2026-12-01 07:50"): mô hình lai tách độ phân giải
(rd_ccmm, đối chứng rd_cccc; models/stitch_rd.py) và chọn lọc của SSM do CNN dẫn hướng (cgs; models/stitch_cgs.py). Chỉ đọc tệp mà launcher
run_detail_pilot.sh đã ghi vào E (training_results/explore/detail) bằng analysis/compare_clis.py và analysis/compare_groups.py; không tự bootstrap lại.

Lệnh:
  gate1  --out E   G-RD1, G-CGS1 (fold 1, seed 42): Δ macro AUROC so với ccmm seed 42 >= +0,003 và cận dưới CI 95% > 0 --> E/gate1.env (G1_RD, G1_CGS = 1 / 0 / NA)
  gate2  --out E   G-RD2, G-CGS2 (chỉ đọc khi cổng 1 đạt): fold 1 ba seed (xác suất trung bình 3 seed mỗi bên) Δ >= +0,003 và cận dưới CI > 0;
                   fold 2 seed 42 Δ > 0 --> E/gate2.env (G2_RD, G2_CGS)
  report --out E   Tổng kết --> E/summary.txt (cổng, nhóm X-quang, AP, chi phí, sàng lọc 30% mô tả)
Thiếu tệp (lượt lỗi, quá hạn) --> "chưa xác định" (NA), không tính là không đạt.
"""
# Khai báo utilities
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Khai báo thư viện
import argparse

import analysis.summarize_proposed as sp

THRESHOLD = 0.003                                                               # Δ macro AUROC tối thiểu ở cổng 1 và phần 3 seed của cổng 2, kèm cận dưới CI > 0
CANDIDATES = {"RD": "rd", "CGS": "cgs"}                                         # Khóa cổng --> tiền tố tệp
GROUPS = ("focal", "pleural", "diffuse", "structural")
SCREENS = {                                                                     # Sàng lọc 30% bệnh nhân, 4 epoch (mô tả): nhãn --> thư mục kết quả
    "ccmm 512 px"            : "convnextvmamba_cxr_ccmm_512px_tune30",
    "rd_ccmm (CNN 1024 px)"  : "convnextvmamba_cxr_ccmm_rd_1024px_tune30",
    "ccmm toàn mạng 1024 px" : "convnextvmamba_cxr_ccmm_1024px_tune30",
}
FULL = {                                                                        # Lượt full-data mô tả chi phí: nhãn --> thư mục kết quả
    "ccmm 512 px (run_1)"   : "convnextvmamba_cxr_ccmm_512px",
    "rd_ccmm"               : "convnextvmamba_cxr_ccmm_rd_1024px",
    "rd_cccc"               : "convnextvmamba_cxr_cccc_rd_1024px",
    "cgs"                   : "convnextvmamba_cxr_ccmm_cgs_512px",
}


# ============================================================
# Δ và CI của một nhóm X-quang trong tệp compare_groups.py (None nếu chưa có)
def group(out_dir, name, key):
    result = sp.load_json(out_dir, name)
    return None if result is None else result["comparison"].get(f"group_{key}")


# Cổng 1 của một ứng viên: (mã 1 / 0 / NA, các dòng báo cáo)
def evaluate_gate1(out_dir, key, prefix):
    delta = sp.macro(out_dir, f"g1_{prefix}_vs_ccmm42")
    lines = [f"  G-{key}1 {prefix} − ccmm42 (fold 1, seed 42) {sp.fmt(delta)} (cần >= +{THRESHOLD:.3f}, cận dưới > 0)"]
    if delta is None:
        return "NA", lines + [f"  QUY TẮC G-{key}1: CHƯA XÁC ĐỊNH (thiếu kết quả)"]
    passed = delta["difference"] >= THRESHOLD and delta["ci_low"] > 0
    return ("1" if passed else "0"), lines + [f"  QUY TẮC G-{key}1: {'ĐẠT' if passed else 'KHÔNG ĐẠT'}"]


# Cổng 2 của một ứng viên: (mã 1 / 0 / NA, các dòng báo cáo)
def evaluate_gate2(out_dir, key, prefix):
    three, second = sp.macro(out_dir, f"g2_{prefix}3_vs_ccmm3"), sp.macro(out_dir, f"g2_{prefix}_fold2_vs_ccmm_fold2")
    lines = [f"  G-{key}2 (1) {prefix} − ccmm, fold 1, 3 seed {sp.fmt(three)} (cần >= +{THRESHOLD:.3f}, cận dưới > 0)",
             f"  G-{key}2 (2) {prefix} − ccmm, fold 2, seed 42 {sp.fmt(second)} (cần Δ > 0)"]
    if three is None or second is None:
        return "NA", lines + [f"  QUY TẮC G-{key}2: CHƯA XÁC ĐỊNH (thiếu kết quả)"]
    passed = three["difference"] >= THRESHOLD and three["ci_low"] > 0 and second["difference"] > 0
    return ("1" if passed else "0"), lines + [f"  QUY TẮC G-{key}2: {'ĐẠT' if passed else 'KHÔNG ĐẠT'}"]


def cmd_gate(out_dir, which):
    evaluate = evaluate_gate1 if which == 1 else evaluate_gate2
    values, lines = {}, [f"== Cổng {which} của vòng kiến trúc 01/12 (prereg mục 7, dòng 2026-12-01 07:50)"]
    for key, prefix in CANDIDATES.items():
        verdict, report = evaluate(out_dir, key, prefix)
        values[f"G{which}_{key}"] = verdict
        lines += report
    sp.write_env(out_dir, f"gate{which}.env", values)
    print("\n".join(lines), flush = True)


# ============================================================
def cmd_report(out_dir):
    lines = []
    for which, evaluate in ((1, evaluate_gate1), (2, evaluate_gate2)):
        lines.append(f"== Cổng {which}")
        for key, prefix in CANDIDATES.items():
            lines += evaluate(out_dir, key, prefix)[1]

    # Nhóm X-quang (mô tả; dự đoán cơ chế của RD: khu trú Δ > 0, lan tỏa không giảm quá 0,002)
    lines.append("\n== Δ theo nhóm X-quang so với ccmm42 (analysis/compare_groups.py, Holm 4 nhóm; mô tả)")
    for prefix in CANDIDATES.values():
        name = f"g1_{prefix}_vs_ccmm42_groups"
        for key in GROUPS:
            value = group(out_dir, name, key)
            holm = "" if value is None or value.get("p_two_sided_holm") is None else f" | p Holm {value['p_two_sided_holm']:.3f}"
            lines.append(f"  {prefix:4s} {key:10s} {sp.fmt(value)}{holm}")

    # Đối chứng tách độ phân giải trên CNN và lợi thế của mô hình lai (mô tả)
    lines.append("\n== Đối chứng (mô tả, fold 1, seed 42)")
    for name, label in (("rd_cccc_vs_cx42", "rd_cccc − ConvNeXt-T (tác dụng của tách độ phân giải trên CNN thuần)"),
                        ("rd_vs_rd_cccc", "rd_ccmm − rd_cccc (lợi thế của SSM khi cùng tách độ phân giải)"),
                        ("ccmm42_vs_cx42", "ccmm − ConvNeXt-T ở 512 px (mốc so sánh của dòng trên)")):
        lines.append(f"  {label}: {sp.fmt(sp.macro(out_dir, name))}")

    # Đỉnh, AP, chi phí của lượt full-data seed 42 fold 1
    lines.append("\n== Lượt full-data seed 42, fold 1: đỉnh macro AUROC / AP, epoch, VRAM đỉnh, tốc độ huấn luyện")
    for label, directory in FULL.items():
        run = sp.find_run(directory, seed = 42, fold = 1)
        peak = None if run is None else sp.peak_from_history(run)
        lines.append(f"  {label:22s} " + ("chưa có" if peak is None else
                     f"{peak['auroc']:.4f} / {peak['ap']:.4f} | epoch {peak['epoch']}/{peak['total_epochs']} | {peak['vram']:.2f} GB | {peak['ips']:.1f} ảnh/s | {Path(peak['run']).name}"))

    # Sàng lọc 30% (mô tả): đỉnh trong 4 epoch đầu của lượt seed 42 mới nhất có >= 4 epoch
    lines.append("\n== Sàng lọc 30% bệnh nhân, fold 1, seed 42, đỉnh trong epoch 1-4 (mô tả)")
    for label, directory in SCREENS.items():
        run = sp.find_run(directory, seed = 42, fold = 1, require_done = False, min_epochs = 4)
        peak = None if run is None else sp.peak_from_history(run, max_epoch = 4)
        lines.append(f"  {label:24s} " + ("chưa có" if peak is None else f"{peak['auroc']:.4f} / AP {peak['ap']:.4f} | epoch {peak['epoch']} | {Path(peak['run']).name}"))

    text = "\n".join(lines)
    (Path(out_dir) / "summary.txt").write_text(text + "\n", encoding = "utf-8")
    print(text, flush = True)


def main():
    parser = argparse.ArgumentParser(description = "Cổng và tổng kết vòng kiến trúc 01/12")
    parser.add_argument("cmd", choices = ("gate1", "gate2", "report"))
    parser.add_argument("--out", required = True)
    args = parser.parse_args()
    if args.cmd == "report":
        cmd_report(args.out)
    else:
        cmd_gate(args.out, 1 if args.cmd == "gate1" else 2)


if __name__ == "__main__":
    main()
