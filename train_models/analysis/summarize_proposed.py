"""Tinh chỉnh LR, cổng quyết định và tổng kết cho training_results/launchers/run_proposed.sh.

Quy tắc: prereg/analysis_plan.md mục 7, dòng "2026-11-25 13:58" (khóa hàng đợi: run_proposed.sh, quy tắc 2026-11-25).
Bản sửa 25/11 thay hai lệnh select-screen / select-winner cũ (cổng đặt trong code, chưa ghi prereg, AUROC >= 0,8615 cho qua
cả mô hình kém hơn ccmm seed 42) bằng đúng các quy tắc đã ghi.
Chỉ đọc kết quả Validation (history.csv, oof_predictions.csv), JSON của analysis/compare_clis.py / compare_groups.py
và JSON Open-i của analysis/evaluate_openi.py --compare. Không đụng tập Test.

Lệnh:
  tune-rank  --dir D --out E          Vòng 1 của prereg/lr_tuning_protocol.md (điểm = macro AUROC tốt nhất ở epoch <= 4):
                                      xếp hạng, 2 mức giữ cho vòng 2 --> E/tune_rank.env
  tune-pick  --dir D --out E          Sau vòng 2: m* = mức có macro AUROC tốt nhất; m* nằm ở biên lưới và chưa mở rộng
                                      --> mức mở rộng (protocol mục 3) --> E/tune_pick.env
  has-run    --dir D --seed S --fold F [--m M] [--min-epochs N]
                                      Mã thoát 0 khi đã có lượt (đủ N epoch, hoặc đã xong nếu không truyền --min-epochs)
  find-run   --dir D --seed S --fold F [--m M]
                                      In thư mục lượt đã xong (rỗng nếu chưa có)
  gate1 / gate2 --out E               Cổng G1 (fold 1 seed 42) và quy tắc xác nhận G2 --> E/gate1.env, E/gate2.env
  report     --out E                  Tổng kết --> E/summary.txt
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import csv
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

CLASSES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
    "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]
FOCAL_IDX = [CLASSES.index(c) for c in ("Nodule", "Mass", "Pneumothorax")]
NO_HERN_IDX = [i for i, c in enumerate(CLASSES) if c != "Hernia"]

RESULTS_ROOT = ROOT_DIR / "training_results" / "nih_chest_xray_14"

# Tinh chỉnh m (prereg/lr_tuning_protocol.md mục 3-4): lưới gốc, mức mở rộng biên, vòng 1 dài 4 epoch
GRID = (2.0, 5.0, 10.0, 20.0)
EXTENSION = {2.0: 1.0, 20.0: 40.0}
DECLARED = GRID + (1.0, 40.0)                                                   # Thứ tự khai báo: hòa điểm thì giữ mức khai báo trước
ROUND1_EPOCHS = 4

# Ngưỡng (prereg mục 7, dòng 2026-11-25 13:58)
THRESHOLD = 0.003                                                               # Δ macro AUROC tối thiểu, kèm cận dưới CI > 0
OPENI_FLOOR = -0.005                                                            # Δ Open-i tối thiểu
DEADLINE = pd.Timestamp("2026-12-12 23:59:59", tz = "Asia/Ho_Chi_Minh").timestamp()   # Hạn khám phá: fold xong sau hạn tính là chưa chạy

DIR_MAP = {
    "ms_csg":         "mscsgmamba_cxr_full_512px",
    "ms_csg_tune":    "mscsgmamba_cxr_full_512px_tune30",
    "csg_head_vm":    "mscsgmamba_cxr_head_vm_512px",
    "csg_head_cx":    "mscsgmamba_cxr_head_cx_512px",
    "ms_csg_cp":      "mscsgmamba_cxr_cp_only_512px",
    "ms_csg_fpn":     "mscsgmamba_cxr_cp_fpn_512px",
    "ms_csg_nolg":    "mscsgmamba_cxr_no_lg_512px",
    "freq_dual":      "freqdualmamba_cxr_full_512px_tune30",
    "anato_graph":    "anatographmamba_cxr_full_512px_tune30",
    "conv_ncssd":     "convv2ncssdmamba_cxr_full_512px_tune30",
    "conv_v2_only":   "convv2ncssdmamba_cxr_cnn_only_512px_tune30",
    # Mốc tham chiếu
    "ccmm":           "convnextvmamba_cxr_ccmm_512px",
    "ccmm_tune":      "convnextvmamba_cxr_ccmm_512px_tune30",
    "vm_ras":         "vmambat_cxr_vm_ras_512px",
    "convnext_t":     "convnextt_baseline_v1_clis_512px",
    "mambavision_t":  "mambavisiont_cxr_512px",
}


# ============================================================
# Đọc lượt chạy
# ============================================================

# Hệ số LR lớp mới của lượt (training_config, vào chữ ký thí nghiệm)
def lr_multiplier(info):
    return float(info["settings"]["training_config"]["optimizer"]["new_module_lr_multiplier"])


# Số epoch đã ghi trong history.csv của fold
def epochs_done(run, fold):
    path = Path(run) / f"fold_{fold}" / "history.csv"
    if not path.is_file():
        return 0
    with open(path, encoding = "utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


# Lượt mới nhất của thư mục mô hình có đúng seed (và hệ số m nếu truyền): require_done --> đã xong fold; min_epochs --> đủ số epoch
def find_run(model_dir_name, seed = 42, fold = 1, require_done = True, min_epochs = None, m = None):
    base = RESULTS_ROOT / model_dir_name
    if not base.is_dir():
        return None
    for run in sorted(base.glob("run_*"), key = lambda p: p.stat().st_mtime, reverse = True):
        info_path = run / "train_info.json"
        if not info_path.is_file():
            continue
        try:
            info = json.loads(info_path.read_text(encoding = "utf-8"))
        except ValueError:
            continue
        if int(info.get("settings", {}).get("seed", -1)) != int(seed):
            continue
        if m is not None and abs(lr_multiplier(info) - float(m)) > 1e-9:
            continue
        marker = run / f"fold_{fold}" / "fold_done.json"
        done = marker.is_file() and (run / f"fold_{fold}" / "oof_predictions.csv").is_file() and marker.stat().st_mtime <= DEADLINE
        if done or (not require_done and min_epochs is not None and epochs_done(run, fold) >= int(min_epochs)):
            return run
    return None


# Epoch có macro AUROC Validation cao nhất (giới hạn epoch <= max_epoch nếu truyền)
def peak_from_history(run_dir, fold = 1, max_epoch = None):
    history = pd.read_csv(Path(run_dir) / f"fold_{fold}" / "history.csv")
    if max_epoch is not None:
        history = history[history["epoch"] <= int(max_epoch)]
    if history.empty:
        return None
    best = history.loc[history["macro_auroc"].idxmax()]
    return {"auroc": float(best["macro_auroc"]), "ap": float(best["macro_ap"]), "epoch": int(best["epoch"]),
            "total_epochs": int(history["epoch"].max()), "vram": float(best["peak_gpu_memory_gb"]),
            "ips": float(best["train_images_per_second"]), "run": str(run_dir)}


# Chỉ số từ xác suất trung bình các seed (mô tả, không có CI)
def metrics_from_oofs(run_dirs, fold = 1):
    frames = [pd.read_csv(Path(r) / f"fold_{fold}" / "oof_predictions.csv") for r in run_dirs]
    y = frames[0][CLASSES].to_numpy(dtype = np.int32)
    p = np.mean([f[[f"prob_{c}" for c in CLASSES]].to_numpy(dtype = np.float64) for f in frames], axis = 0)
    aucs = np.array([roc_auc_score(y[:, i], p[:, i]) for i in range(len(CLASSES))])
    aps = np.array([average_precision_score(y[:, i], p[:, i]) for i in range(len(CLASSES))])
    return {"macro_auroc": float(aucs.mean()), "macro_ap": float(aps.mean()), "ap_no_hernia": float(aps[NO_HERN_IDX].mean()),
            "focal_auroc": float(aucs[FOCAL_IDX].mean()), "focal_ap": float(aps[FOCAL_IDX].mean())}


def load_json(out_dir, name):
    path = Path(out_dir) / f"{name}.json"
    return json.loads(path.read_text(encoding = "utf-8")) if path.is_file() else None


# Δ macro AUROC 14 nhãn và CI của một tệp compare_clis.py (None nếu chưa có)
def macro(out_dir, name):
    result = load_json(out_dir, name)
    return None if result is None else result["comparison"]["macro_14"]


# Δ Open-i và CI của một tệp evaluate_openi.py --compare --json (None nếu chưa có)
def openi(out_dir, name):
    result = load_json(out_dir, name)
    return None if result is None else {"difference": result["difference"], "ci_low": result["ci95"][0], "ci_high": result["ci95"][1]}


def fmt(d):
    return "thiếu" if d is None else f"{d['difference']:+.4f} [CI {d['ci_low']:+.4f}; {d['ci_high']:+.4f}]"


def write_env(out_dir, name, values):
    Path(out_dir).mkdir(parents = True, exist_ok = True)
    (Path(out_dir) / name).write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding = "utf-8")


# ============================================================
# Tinh chỉnh m của MS-CSG-Mamba (prereg/lr_tuning_protocol.md)
# ============================================================

def round1_scores(dir_name):
    scores = {}
    for m in DECLARED:
        run = find_run(dir_name, seed = 42, fold = 1, require_done = False, min_epochs = ROUND1_EPOCHS, m = m)
        if run is not None:
            scores[m] = peak_from_history(run, 1, ROUND1_EPOCHS)
    return scores


# Vòng 1: xếp hạng mọi mức đã chạy (lưới gốc phải đủ), giữ 2 mức cao nhất cho vòng 2; hòa điểm theo thứ tự 2, 5, 10, 20, 1, 40
def cmd_tune_rank(dir_name, out_dir):
    scores = round1_scores(dir_name)
    missing = [m for m in GRID if m not in scores]
    ranked = sorted(scores, key = lambda m: (-scores[m]["auroc"], DECLARED.index(m)))
    top2 = ranked[:2] if not missing else []

    print(f"=== Tinh chỉnh m, vòng 1 ({dir_name}; điểm = macro AUROC Validation tốt nhất ở epoch <= {ROUND1_EPOCHS})")
    for m in ranked:
        s = scores[m]
        print(f"  m = {m:>4g} | AUROC {s['auroc']:.4f} | AP {s['ap']:.4f} | epoch {s['epoch']} | {s['run']}")
    if missing:
        print(f"  Thiếu mức: {', '.join(f'{m:g}' for m in missing)} --> không giữ mức nào, không chọn m*")
    print(f"  Giữ cho vòng 2: {' '.join(f'{m:g}' for m in top2) or '-'}")
    write_env(out_dir, "tune_rank.env", {"TUNE_TOP2": f"\"{' '.join(f'{m:g}' for m in top2)}\""})


# Vòng 2: m* = mức có macro AUROC tốt nhất trong 2 mức đang giữ (cả hai phải xong).
# Luật mở rộng biên (protocol mục 3): m* nằm ở biên lưới (x2 / x20) và họ chưa mở rộng --> chạy vòng 1 cho mức kế tiếp (x1 / x40),
# xếp hạng lại rồi chọn lại; mỗi họ mở rộng một lần
def cmd_tune_pick(dir_name, out_dir):
    env = (Path(out_dir) / "tune_rank.env").read_text(encoding = "utf-8")
    top2 = [float(v) for v in env.split("TUNE_TOP2=")[1].splitlines()[0].strip('"').split()]
    finals = {}
    for m in top2:
        run = find_run(dir_name, seed = 42, fold = 1, require_done = True, m = m)
        if run is not None:
            finals[m] = peak_from_history(run, 1)
    print(f"=== Tinh chỉnh m, vòng 2 (2 mức chạy tiếp tới hết; chọn macro AUROC Validation tốt nhất)")
    for m in top2:
        s = finals.get(m)
        print(f"  m = {m:>4g} | " + (f"AUROC {s['auroc']:.4f} | AP {s['ap']:.4f} | epoch đỉnh {s['epoch']}/{s['total_epochs']}" if s else "chưa xong"))
    if len(top2) != 2 or len(finals) != 2:
        print("  m*: CHƯA XÁC ĐỊNH (vòng 2 chưa đủ 2 mức)")
        write_env(out_dir, "tune_pick.env", {"M_STAR": "", "TUNE_EXTEND": ""})
        return
    m_star = sorted(finals, key = lambda m: (-finals[m]["auroc"], DECLARED.index(m)))[0]

    # step Luật mở rộng biên
    extended = bool(round1_scores(dir_name).keys() & set(EXTENSION.values()))
    extend = EXTENSION.get(m_star) if not extended else None
    if extend:
        print(f"  m* tạm = {m_star:g} nằm ở biên lưới --> mở rộng: chạy vòng 1 cho m = {extend:g}, xếp hạng lại rồi chọn lại")
        write_env(out_dir, "tune_pick.env", {"M_STAR": "", "TUNE_EXTEND": f"{extend:g}"})
        return
    at_edge = m_star in EXTENSION.values() or (m_star in EXTENSION and extended)
    print(f"  m* = {m_star:g}" + (" (nằm ở biên lưới sau khi đã mở rộng)" if at_edge else ""))
    write_env(out_dir, "tune_pick.env", {"M_STAR": f"{m_star:g}", "TUNE_EXTEND": ""})


# ============================================================
# Cổng G1 và quy tắc xác nhận G2
# ============================================================

# G1, fold 1 seed 42: (1) MS-CSG − ccmm42 >= +0,003 và cận dưới CI > 0; (2) MS-CSG − VMamba-T cùng đầu đọc >= 0;
# (3) Open-i MS-CSG − ccmm (seed 42) > −0,005. Thiếu một vế --> CHƯA XÁC ĐỊNH, hàng đợi không chạy xác nhận
def evaluate_gate1(out_dir):
    d1, d2, o1 = macro(out_dir, "g1_mscsg_vs_ccmm"), macro(out_dir, "g1_mscsg_vs_headvm"), openi(out_dir, "g1_openi_mscsg_vs_ccmm")
    lines = ["== Cổng G1 (Validation fold 1, seed 42; prereg mục 7, dòng 2026-11-25 13:58)",
             f"  (1) MS-CSG − ccmm42              {fmt(d1)} (cần >= +0,003, cận dưới > 0)",
             f"  (2) MS-CSG − VMamba-T cùng đầu đọc {fmt(d2)} (cần >= 0)",
             f"  (3) Open-i MS-CSG − ccmm (seed 42) {fmt(o1)} (cần > −0,005)",
             "  Báo cáo kèm, không ngưỡng:",
             f"      MS-CSG − VMamba-T (GAP)        {fmt(macro(out_dir, 'g1_mscsg_vs_vmras'))}",
             f"      MS-CSG − ConvNeXt-T            {fmt(macro(out_dir, 'g1_mscsg_vs_cx'))}",
             f"      VMamba-T cùng đầu đọc − VMamba-T  {fmt(macro(out_dir, 'g1_headvm_vs_vmras'))} (tác dụng của đầu đọc trên Mamba)",
             f"      ConvNeXt-T cùng đầu đọc − ConvNeXt-T {fmt(macro(out_dir, 'g1_headcx_vs_cx'))} (tác dụng của đầu đọc trên CNN)"]
    if None in (d1, d2, o1):
        verdict = "NA"
        lines.append("  QUY TẮC G1: CHƯA XÁC ĐỊNH (thiếu kết quả) --> không chạy xác nhận")
    else:
        passed = d1["difference"] >= THRESHOLD and d1["ci_low"] > 0 and d2["difference"] >= 0 and o1["difference"] > OPENI_FLOOR
        verdict = "1" if passed else "0"
        lines.append(f"  QUY TẮC G1: {'ĐẠT' if passed else 'KHÔNG ĐẠT'}")
    return verdict, lines


# G2 (chỉ khi G1 đạt): (1) fold 1, 3 seed: MS-CSG − ccmm >= +0,003 và cận dưới CI > 0; (2) seed 42: Δ > 0 ở >= 4/5 fold;
# (3) Open-i 3 seed: Δ > −0,005. Diễn giải (4): MS-CSG − VMamba-T cùng đầu đọc, fold 1, 3 seed
def evaluate_gate2(out_dir):
    d3 = macro(out_dir, "g2_mscsg3_vs_ccmm3")
    folds = [macro(out_dir, "g1_mscsg_vs_ccmm")] + [macro(out_dir, f"g2_f{k}_mscsg_vs_ccmm") for k in (2, 3, 4, 5)]
    o3 = openi(out_dir, "g2_openi_mscsg3_vs_ccmm3")
    head = macro(out_dir, "g2_mscsg3_vs_headvm3")
    lines = ["== Quy tắc xác nhận G2 (prereg mục 7, dòng 2026-11-25 13:58)",
             f"  (1) Fold 1, 3 seed: MS-CSG − ccmm {fmt(d3)} (cần >= +0,003, cận dưới > 0)",
             "  (2) Seed 42 theo fold: " + " | ".join(f"F{k} {'thiếu' if d is None else format(d['difference'], '+.4f')}" for k, d in zip(range(1, 6), folds)) + " (cần > 0 ở >= 4/5 fold)",
             f"  (3) Open-i 3 seed: MS-CSG − ccmm {fmt(o3)} (cần > −0,005)",
             f"  (4) Fold 1, 3 seed: MS-CSG − VMamba-T cùng đầu đọc {fmt(head)}"]
    if None in (d3, o3) or any(d is None for d in folds):
        lines.append("  QUY TẮC G2: CHƯA XÁC ĐỊNH (thiếu lượt)")
        return "NA", lines
    passed = d3["difference"] >= THRESHOLD and d3["ci_low"] > 0 and sum(d["difference"] > 0 for d in folds) >= 4 and o3["difference"] > OPENI_FLOOR

    # step Diễn giải (4) không phải điều kiện của G2: thiếu so sánh thì ghi "chưa có"
    if head is None:
        reading = "chưa có so sánh (4)"
    elif head["difference"] >= THRESHOLD and head["ci_low"] > 0:
        reading = "lai CNN–Mamba vượt VMamba-T cùng đầu đọc"
    elif head["ci_high"] < 0:
        reading = "VMamba-T cùng đầu đọc tốt hơn: lợi thế đến từ đầu đọc, không phải từ lai"
    else:
        reading = "chưa tách được phần lợi do lai khỏi phần lợi do đầu đọc"
    lines += [f"  QUY TẮC G2: {'ĐẠT' if passed else 'KHÔNG ĐẠT'} | Diễn giải (4): {reading}",
              "  Không chấm Test từ hàng đợi này; muốn đưa lên Test phải có dòng prereg mới trước khi gắn tag prereg-v2"]
    return ("1" if passed else "0"), lines


def cmd_gate(out_dir, which):
    verdict, lines = (evaluate_gate1 if which == 1 else evaluate_gate2)(out_dir)
    print("\n".join(lines), flush = True)
    write_env(out_dir, f"gate{which}.env", {f"G{which}": verdict})


# ============================================================
# Tổng kết
# ============================================================

def cmd_report(out_dir):
    out_dir = Path(out_dir)
    lines = ["=== TỔNG KẾT HÀNG ĐỢI run_proposed.sh (chỉ Validation và Open-i; Test khóa) ==="]

    # step 1. Full-data fold 1 seed 42 (mô tả)
    lines += ["", "--- 1. Full-data fold 1, seed 42 (xác suất của lượt; mô tả) ---",
              f"{'Mô hình':14s} | {'AUROC':6s} | {'AP':6s} | {'AP bỏ Hernia':12s} | {'Khu trú AUROC/AP':16s} | {'Epoch':5s} | {'VRAM':5s} | {'ảnh/s':5s}"]
    for key in ("convnext_t", "ccmm", "vm_ras", "mambavision_t", "ms_csg", "csg_head_vm", "csg_head_cx", "ms_csg_cp", "ms_csg_fpn", "ms_csg_nolg"):
        run = find_run(DIR_MAP[key], seed = 42, fold = 1)
        if run is None:
            continue
        m, h = metrics_from_oofs([run]), peak_from_history(run)
        lines.append(f"{key:14s} | {m['macro_auroc']:.4f} | {m['macro_ap']:.4f} | {m['ap_no_hernia']:.4f}       | {m['focal_auroc']:.4f} / {m['focal_ap']:.4f} | {h['epoch']:2d}/{h['total_epochs']:<2d} | {h['vram']:5.2f} | {h['ips']:5.1f}")

    # step 2. Cổng G1, G2
    lines += [""] + evaluate_gate1(out_dir)[1] + [""] + evaluate_gate2(out_dir)[1]

    # step 3. Ablation (mô tả, không ngưỡng)
    lines += ["", "--- 3. Ablation seed 42, fold 1, cùng m* (mô tả) ---"]
    for key, label in (("cp", "chỉ CP-Stitch"), ("fpn", "CP-Stitch + FPN, đầu GAP"), ("nolg", "không đồ thị nhãn")):
        lines.append(f"  {label:26s} | so với MS-CSG {fmt(macro(out_dir, f'ab_{key}_vs_mscsg'))} | so với ccmm42 {fmt(macro(out_dir, f'ab_{key}_vs_ccmm'))}")

    # step 4. Sàng lọc mô tả 30%, 4 epoch (không tự chạy tiếp)
    lines += ["", f"--- 4. Sàng lọc mô tả: 30% bệnh nhân, fold 1, seed 42, macro AUROC tốt nhất ở epoch <= {ROUND1_EPOCHS} ---"]
    references = [("ccmm (m = 40)", DIR_MAP["ccmm_tune"], 40.0), ("MS-CSG (m = 5)", DIR_MAP["ms_csg_tune"], 5.0)]
    screens = [(key + (" (m = 40)" if key == "conv_v2_only" else " (m = 5)"), DIR_MAP[key], 40.0 if key == "conv_v2_only" else 5.0) for key in ("freq_dual", "anato_graph", "conv_ncssd", "conv_v2_only")]
    for label, dir_name, m in references + screens:
        run = find_run(dir_name, seed = 42, fold = 1, require_done = False, min_epochs = ROUND1_EPOCHS, m = m)
        s = peak_from_history(run, 1, ROUND1_EPOCHS) if run else None
        lines.append(f"  {label:24s} | " + (f"AUROC {s['auroc']:.4f} | AP {s['ap']:.4f} | epoch {s['epoch']}" if s else "thiếu"))

    text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(text, encoding = "utf-8")
    print(text, flush = True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest = "cmd", required = True)
    for name in ("tune-rank", "tune-pick"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required = True)
        p.add_argument("--out", required = True)
    for name in ("has-run", "find-run"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required = True)
        p.add_argument("--seed", type = int, default = 42)
        p.add_argument("--fold", type = int, default = 1)
        p.add_argument("--m", type = float, default = None)
        if name == "has-run":
            p.add_argument("--min-epochs", type = int, default = None)
    for name in ("gate1", "gate2", "report"):
        sub.add_parser(name).add_argument("--out", required = True)
    args = parser.parse_args()

    if args.cmd == "tune-rank":
        cmd_tune_rank(args.dir, args.out)
    elif args.cmd == "tune-pick":
        cmd_tune_pick(args.dir, args.out)
    elif args.cmd == "has-run":
        run = find_run(args.dir, args.seed, args.fold, require_done = args.min_epochs is None, min_epochs = args.min_epochs, m = args.m)
        sys.exit(0 if run is not None else 1)
    elif args.cmd == "find-run":
        run = find_run(args.dir, args.seed, args.fold, require_done = True, m = args.m)
        print(Path(run).relative_to(ROOT_DIR).as_posix() if run is not None else "")
    elif args.cmd in ("gate1", "gate2"):
        cmd_gate(args.out, 1 if args.cmd == "gate1" else 2)
    elif args.cmd == "report":
        cmd_report(args.out)


if __name__ == "__main__":
    main()
