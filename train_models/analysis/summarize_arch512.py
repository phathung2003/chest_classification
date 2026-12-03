"""Mục tiêu: Cổng và tổng kết của vòng kiến trúc 512 px ngày 01/12 (prereg/analysis_plan.md mục 7: dòng "2026-12-01 07:50" cho CGS, dòng "2026-12-01 09:00"
cho TSR và giao thức đo chi phí). Chỉ đọc tệp launcher run_arch512_pilot.sh đã ghi vào E (training_results/explore/arch512) bằng analysis/compare_clis.py,
analysis/compare_groups.py và analysis/profile_complexity.py; không tự bootstrap lại. Không đụng tập Test.

Lệnh:
  e0     --out E --runtime R.json   E0 (trước khi huấn luyện TSR; R = tệp runtime 3 vòng xen kẽ ccmm, tsr50): ở MỖI vòng (cần >= 3 vòng đủ số), thông lượng
                                    huấn luyện và thông lượng suy luận batch 32 của tsr50 đều cao hơn ccmm --> E/gate_e0.env (E0_TSR = 1 / 0 / NA)
  gate1  --out E                    G-CGS1 (dòng 07:50: cgs − ccmm42 >= +0,003 và cận dưới CI > 0); E1 (tsr50 − ccmm42: cận dưới CI > −ε, ε = 0,005)
                                    --> E/gate1.env (G1_CGS, E1_TSR)
  gate2  --out E                    G-CGS2 (dòng 07:50); E2 (tsr50 − ccmm 3 seed: cận dưới CI > −ε; fold 2 seed 42: cận dưới CI > −ε) --> E/gate2.env (G2_CGS, E2_TSR)
  report --out E --runtime R.json --static S.json [--e0-runtime R0.json]
                                    Tổng kết --> E/summary.txt: cổng, theo nhãn, nhóm X-quang, đối chứng, chi phí và hiệu năng, Pareto
Thiếu tệp (lượt lỗi, quá hạn, chưa chạy) --> "chưa xác định" (NA), không tính là không đạt.
E1 đạt chỉ là điều kiện để chạy tiếp (một seed, CI chỉ phản ánh nhiễu lấy mẫu bệnh nhân), không phải bằng chứng không kém; tsr25 chỉ mô tả.
"""
# Khai báo utilities
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Khai báo thư viện
import argparse
import json

import pandas as pd

import analysis.summarize_proposed as sp

THRESHOLD = 0.003                                                               # CGS (dòng 07:50): Δ macro AUROC tối thiểu, kèm cận dưới CI > 0
EPSILON = 0.005                                                                 # TSR: biên không kém ε của nghiên cứu (dòng 07/11; H-S2, H-S3 ở mục 8)
GROUPS = ("focal", "pleural", "diffuse", "structural")
DIRS = {                                                                        # Tên mô hình của profile_complexity.py --> thư mục kết quả (seed 42, fold 1)
    "densenet121"  : "densenet121_baseline_v1_clis_512px",
    "convnext_t"   : "convnextt_baseline_v1_clis_512px",
    "vmamba_t"     : "vmambat_cxr_vm_ras_512px",
    "mambavision_t": "mambavisiont_cxr_512px",
    "ccoo"         : "convnextmambaout_cxr_ccoo_512px",
    "ccaa"         : "convnextcoatnet_cxr_ccaa_512px",
    "duo"          : "convnextvmamba_duo_cxr_512px",
    "ccmm"         : "convnextvmamba_cxr_ccmm_512px",
    "cccm"         : "convnextvmamba_cxr_cccm_512px",
    "ccmc"         : "convnextvmamba_cxr_ccmc_512px",
    "cmmm"         : "convnextvmamba_cxr_cmmm_512px",
    "cgs"          : "convnextvmamba_cxr_ccmm_cgs_512px",
    **{name: f"convnextvmamba_cxr_ccmm_{name}_512px" for name in ("tsr50", "tsr25", "prior50", "grid50")},
}
CONTROLS = (                                                                    # So sánh mô tả (seed 42, fold 1): tệp --> nhãn
    ("tsr25_vs_ccmm42", "tsr25 − ccmm (điểm thứ hai trên đường Pareto)"),
    ("tsr50_vs_prior50", "tsr50 − prior50 (router học được so với tiên nghiệm trung tâm cố định)"),
    ("tsr50_vs_grid50", "tsr50 − grid50 (chọn theo CNN so với bàn cờ phủ đều)"),
    ("prior50_vs_ccmm42", "prior50 − ccmm"),
    ("grid50_vs_ccmm42", "grid50 − ccmm"),
)


# ============================================================
# Cổng E0: ở mỗi vòng đo xen kẽ (profile_complexity.py runtime --models ccmm tsr50 --rounds 3), tsr50 nhanh hơn ccmm khi huấn luyện và khi suy luận batch 32
# Vòng thiếu số đo (OOM, lỗi) không tính; cần >= 3 vòng đủ số, nếu không thì chưa xác định
# Trả về: (mã 1 / 0 / NA, các dòng báo cáo)
def evaluate_e0(runtime_path):
    results = [] if runtime_path is None or not Path(runtime_path).is_file() else json.loads(Path(runtime_path).read_text(encoding = "utf-8"))["results"]
    rounds = {}
    for row in results:
        train, infer = row.get("training_update"), row.get("inference_b32")
        if isinstance(train, dict) and isinstance(infer, dict) and row.get("train_micro_batch") == 8:
            rounds.setdefault(row.get("round", 1), {})[row["model"]] = (train["images_per_second"], infer["images_per_second"])
    complete = {number: pair for number, pair in sorted(rounds.items()) if "ccmm" in pair and "tsr50" in pair}
    lines = [f"  E0 vòng {number}: ảnh/s huấn luyện tsr50 / ccmm = {pair['tsr50'][0]:.1f} / {pair['ccmm'][0]:.1f} ({pair['tsr50'][0] / pair['ccmm'][0]:.3f} lần); "
             f"suy luận b32 {pair['tsr50'][1]:.1f} / {pair['ccmm'][1]:.1f} ({pair['tsr50'][1] / pair['ccmm'][1]:.3f} lần)" for number, pair in complete.items()]
    if len(complete) < 3:
        return "NA", lines + [f"  QUY TẮC E0: CHƯA XÁC ĐỊNH ({len(complete)} vòng đủ số, cần >= 3; không huấn luyện TSR)"]
    passed = all(pair["tsr50"][0] > pair["ccmm"][0] and pair["tsr50"][1] > pair["ccmm"][1] for pair in complete.values())
    return ("1" if passed else "0"), lines + [f"  QUY TẮC E0: {'ĐẠT' if passed else 'KHÔNG ĐẠT (không huấn luyện TSR)'} (tsr50 phải nhanh hơn ở cả hai số đo, ở mọi vòng)"]


# Cổng 1: G-CGS1 (ngưỡng hơn) và E1 (không kém)
def evaluate_gate1(out_dir):
    cgs, tsr = sp.macro(out_dir, "g1_cgs_vs_ccmm42"), sp.macro(out_dir, "g1_tsr50_vs_ccmm42")
    verdicts, lines = {}, [f"  G-CGS1 cgs − ccmm42 (fold 1, seed 42) {sp.fmt(cgs)} (cần >= +{THRESHOLD:.3f}, cận dưới > 0)",
                           f"  E1 tsr50 − ccmm42 (fold 1, seed 42) {sp.fmt(tsr)} (cần cận dưới > −{EPSILON:.3f})"]
    verdicts["G1_CGS"] = "NA" if cgs is None else "1" if cgs["difference"] >= THRESHOLD and cgs["ci_low"] > 0 else "0"
    verdicts["E1_TSR"] = "NA" if tsr is None else "1" if tsr["ci_low"] > -EPSILON else "0"
    return verdicts, lines


# Cổng 2: G-CGS2 (dòng 07:50) và E2 (không kém, 3 seed + fold 2)
def evaluate_gate2(out_dir):
    verdicts, lines = {}, []
    for key, prefix, rule in (("G2_CGS", "cgs", "hơn"), ("E2_TSR", "tsr50", "không kém")):
        three, second = sp.macro(out_dir, f"g2_{prefix}3_vs_ccmm3"), sp.macro(out_dir, f"g2_{prefix}_fold2_vs_ccmm_fold2")
        if rule == "hơn":
            lines += [f"  {key} (1) {prefix} − ccmm, fold 1, 3 seed {sp.fmt(three)} (cần >= +{THRESHOLD:.3f}, cận dưới > 0)",
                      f"  {key} (2) {prefix} − ccmm, fold 2, seed 42 {sp.fmt(second)} (cần Δ > 0)"]
            passed = None if three is None or second is None else three["difference"] >= THRESHOLD and three["ci_low"] > 0 and second["difference"] > 0
        else:
            lines += [f"  {key} (1) {prefix} − ccmm, fold 1, 3 seed {sp.fmt(three)} (cần cận dưới > −{EPSILON:.3f})",
                      f"  {key} (2) {prefix} − ccmm, fold 2, seed 42 {sp.fmt(second)} (cần cận dưới > −{EPSILON:.3f}; một seed, không phải kiểm định độc lập)"]
            passed = None if three is None or second is None else three["ci_low"] > -EPSILON and second["ci_low"] > -EPSILON
        verdicts[key] = "NA" if passed is None else "1" if passed else "0"
    return verdicts, lines


def verdict_text(code):
    return {"1": "ĐẠT", "0": "KHÔNG ĐẠT", "NA": "CHƯA XÁC ĐỊNH"}[code]


def cmd_gate(out_dir, which, runtime_path = None):
    if which == "e0":
        code, lines = evaluate_e0(runtime_path)
        sp.write_env(out_dir, "gate_e0.env", {"E0_TSR": code})
    else:
        verdicts, lines = (evaluate_gate1 if which == "gate1" else evaluate_gate2)(out_dir)
        lines += [f"  QUY TẮC {key}: {verdict_text(code)}" for key, code in verdicts.items()]
        sp.write_env(out_dir, f"{which}.env", verdicts)
    print("\n".join([f"== {which} của vòng kiến trúc 512 px (prereg mục 7, dòng 2026-12-01 07:50 và 09:00)"] + lines), flush = True)


# ============================================================
# Chỉ số Validation (seed 42, fold 1) của một mô hình: macro AUROC / AP ở epoch chọn, phút / epoch thực tế (None nếu chưa có lượt)
def validation(name):
    run = sp.find_run(DIRS[name], seed = 42, fold = 1)
    if run is None:
        return None
    peak = sp.peak_from_history(run)
    rows = pd.read_csv(run / "cross_validation_results.csv")
    row = rows[rows["fold"] == 1].iloc[0] if "fold" in rows else rows.iloc[0]
    return {"auroc": peak["auroc"], "ap": peak["ap"], "run": run.name, "minutes_per_epoch": float(row["training_minutes"]) / max(1, int(row["epochs_trained"]))}


# Tập không bị chi phối khi tối đa hóa `gain` và tối thiểu hóa `cost` (Pareto): mô hình i bị chi phối nếu có j không kém ở cả hai và hơn ở ít nhất một
def pareto(points):
    return [name for name, (gain, cost) in points.items()
            if not any(g >= gain and c <= cost and (g > gain or c < cost) for other, (g, c) in points.items() if other != name)]


def cmd_report(out_dir, runtime_path, static_path, e0_path = None):
    lines = ["== Cổng (prereg mục 7, dòng 2026-12-01 07:50 và 09:00)"]
    code, report = evaluate_e0(e0_path)
    lines += report
    for evaluate in (evaluate_gate1, evaluate_gate2):
        verdicts, report = evaluate(out_dir)
        lines += report + [f"  QUY TẮC {key}: {verdict_text(value)}" for key, value in verdicts.items()]

    # Theo nhãn (mô tả): Δ AUROC từng nhãn và CI so với ccmm42; đánh dấu nhãn giảm có CI dưới 0 hoàn toàn
    for name in ("g1_tsr50_vs_ccmm42", "g1_cgs_vs_ccmm42", "tsr25_vs_ccmm42"):
        result = sp.load_json(out_dir, name)
        lines.append(f"\n== {name}: Δ AUROC theo nhãn [CI 95%] (mô tả; '!' = cận trên < 0)")
        if result is None:
            lines.append("  chưa có")
            continue
        for row in result["classes"]:
            flag = " !" if row["ci_high"] < 0 else ""
            lines.append(f"  {row['class']:<20} {row['auroc_a']:.4f} vs {row['auroc_b']:.4f}  {row['difference']:+.4f} [{row['ci_low']:+.4f}; {row['ci_high']:+.4f}]{flag}")

    # Nhóm X-quang (mô tả, Holm 4 nhóm)
    lines.append("\n== Δ theo nhóm X-quang so với ccmm42 (analysis/compare_groups.py, Holm 4 nhóm; mô tả)")
    for prefix in ("tsr50", "cgs"):
        result = sp.load_json(out_dir, f"g1_{prefix}_vs_ccmm42_groups")
        for key in GROUPS:
            value = None if result is None else result["comparison"].get(f"group_{key}")
            holm = "" if value is None or value.get("p_two_sided_holm") is None else f" | p Holm {value['p_two_sided_holm']:.3f}"
            lines.append(f"  {prefix:6s} {key:10s} {sp.fmt(value)}{holm}")

    # Đối chứng của TSR (mô tả, một seed, không hiệu chỉnh bội số): "không kém (mô tả)" khi cận dưới CI > −ε như E1; chọn theo CNN chỉ ghi "tốt hơn chọn
    # cố định" khi cận dưới CI của cả tsr50 − prior50 lẫn tsr50 − grid50 > 0; tsr25 chỉ mô tả, không ghi "không kém"
    lines.append("\n== Đối chứng của TSR (mô tả, fold 1, seed 42)")
    controls = {name: sp.macro(out_dir, name) for name, _ in CONTROLS}
    for name, label in CONTROLS:
        value, note = controls[name], ""
        if value is not None and name in ("prior50_vs_ccmm42", "grid50_vs_ccmm42"):
            note = " | không kém ccmm (mô tả)" if value["ci_low"] > -EPSILON else " | không đạt tiêu chí không kém (mô tả)"
        lines.append(f"  {label}: {sp.fmt(value)}{note}")
    pair = [controls["tsr50_vs_prior50"], controls["tsr50_vs_grid50"]]
    lines.append("  Chọn token theo CNN tốt hơn chọn cố định: " + ("chưa xác định" if None in pair else
                 "CÓ (cả hai cận dưới CI > 0)" if all(value["ci_low"] > 0 for value in pair) else "chưa có bằng chứng"))

    # Chi phí, hiệu năng và Validation (seed 42, fold 1); thay đổi so với ccmm
    static = {} if static_path is None or not Path(static_path).is_file() else {r["model"]: r for r in json.loads(Path(static_path).read_text(encoding = "utf-8"))["results"]}
    runtime = {} if runtime_path is None or not Path(runtime_path).is_file() else {r["model"]: r for r in json.loads(Path(runtime_path).read_text(encoding = "utf-8"))["results"]}
    table = {}
    for name in DIRS:
        s, r, v = static.get(name), runtime.get(name, {}), validation(name)
        metric = lambda key, field: r[key][field] if isinstance(r.get(key), dict) else None
        table[name] = {
            "auroc": None if v is None else v["auroc"], "ap": None if v is None else v["ap"],
            "params_m": None if s is None else s["parameters"] / 1e6, "macs_g": None if s is None else s["macs"] / 1e9, "flops_g": None if s is None else s["flops"] / 1e9,
            "latency_ms": metric("inference_b1", "ms_median"), "throughput_b32": metric("inference_b32", "images_per_second"),
            "memory_b32_gb": metric("inference_b32", "peak_allocated_gb"), "train_ips": metric("training_update", "images_per_second"),
            "train_memory_gb": metric("training_update", "peak_allocated_gb"), "minutes_per_epoch": None if v is None else v["minutes_per_epoch"],
        }
    base = table["ccmm"]
    cell = lambda value, digits: "-" if value is None else f"{value:.{digits}f}"
    change = lambda value, reference: "" if value is None or not reference else f" ({100 * (value / reference - 1):+.0f}%)"
    lines.append("\n== Chi phí và hiệu năng ở 512 px (static: batch 1; runtime: GPU rảnh, BF16) và Validation fold 1 seed 42; (%) = thay đổi tương đối so với ccmm")
    lines.append(f"  {'Mô hình':<14} {'AUROC':>7} {'ΔAUROC(đpt)':>11} {'AP':>7} {'Tham số M':>9} {'MACs G':>13} {'FLOPs G':>13} {'Trễ b1 ms':>15} {'Ảnh/s b32':>15} {'VRAM b32':>8} {'HL ảnh/s':>14} {'VRAM HL':>7} {'Phút/epoch':>10}")
    for name, row in table.items():
        delta = "-" if row["auroc"] is None or base["auroc"] is None else f"{100 * (row['auroc'] - base['auroc']):+.2f}"
        lines.append(f"  {name:<14} {cell(row['auroc'], 4):>7} {delta:>11} {cell(row['ap'], 4):>7} {cell(row['params_m'], 2):>9} "
                     f"{cell(row['macs_g'], 2) + change(row['macs_g'], base['macs_g']):>13} {cell(row['flops_g'], 2) + change(row['flops_g'], base['flops_g']):>13} "
                     f"{cell(row['latency_ms'], 2) + change(row['latency_ms'], base['latency_ms']):>15} {cell(row['throughput_b32'], 0) + change(row['throughput_b32'], base['throughput_b32']):>15} "
                     f"{cell(row['memory_b32_gb'], 2):>8} {cell(row['train_ips'], 1) + change(row['train_ips'], base['train_ips']):>14} {cell(row['train_memory_gb'], 2):>7} {cell(row['minutes_per_epoch'], 1):>10}")
    lines.append("  ΔAUROC(đpt) = điểm phần trăm so với ccmm (×100); AUROC / AP là điểm của epoch chọn, một seed; phút / epoch thực tế gồm cả Validation và nạp dữ liệu")

    # Pareto (mô tả): hiệu suất (tối đa) theo từng chi phí (tối thiểu); chỉ mô hình có đủ hai số
    lines.append("\n== Tập Pareto (không bị chi phối), mô tả")
    for gain in ("auroc", "ap"):
        for cost, label in (("macs_g", "MACs"), ("flops_g", "FLOPs"), ("latency_ms", "độ trễ b1"), ("throughput_b32", "1 / thông lượng b32"),
                            ("memory_b32_gb", "VRAM suy luận b32"), ("train_ips", "1 / thông lượng huấn luyện"), ("train_memory_gb", "VRAM huấn luyện")):
            points = {name: (row[gain], (1 / row[cost]) if cost in ("throughput_b32", "train_ips") and row[cost] else row[cost])
                      for name, row in table.items() if row[gain] is not None and row[cost] is not None}
            lines.append(f"  {gain.upper()} theo {label}: {pareto(points) if len(points) > 1 else 'chưa đủ số'}")

    text = "\n".join(lines)
    Path(out_dir).mkdir(parents = True, exist_ok = True)
    (Path(out_dir) / "summary.txt").write_text(text + "\n", encoding = "utf-8")
    print(text, flush = True)


def main():
    parser = argparse.ArgumentParser(description = "Cổng và tổng kết vòng kiến trúc 512 px (CGS, TSR, chi phí, Pareto)")
    parser.add_argument("cmd", choices = ("e0", "gate1", "gate2", "report"))
    parser.add_argument("--out", required = True)
    parser.add_argument("--runtime", help = "JSON runtime của analysis/profile_complexity.py (e0: tệp 3 vòng ccmm, tsr50; report: tệp 16 mô hình)")
    parser.add_argument("--static", help = "JSON static của analysis/profile_complexity.py")
    parser.add_argument("--e0-runtime", help = "report: JSON runtime 3 vòng của cổng E0")
    args = parser.parse_args()
    if args.cmd == "report":
        cmd_report(args.out, args.runtime, args.static, args.e0_runtime)
    else:
        cmd_gate(args.out, args.cmd, args.runtime)


if __name__ == "__main__":
    main()
