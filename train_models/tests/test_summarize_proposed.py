# Kiểm thử analysis/summarize_proposed.py trên thư mục kết quả giả: luật mở rộng biên và hòa điểm của vòng 1, chọn m* sau vòng 2,
# cổng G1 (đạt / không đạt / thiếu kết quả). Không cần GPU, không đọc training_results thật.
# Chạy: python tests/test_summarize_proposed.py

import sys
import json
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import analysis.summarize_proposed as sp

TUNE = "mscsgmamba_cxr_full_512px_tune30"


# Một lượt giả: train_info.json (seed, m), history.csv (macro AUROC theo epoch), đánh dấu xong nếu done
def make_run(root, name, m, aurocs, done = False, seed = 42):
    run = root / TUNE / name
    (run / "fold_1").mkdir(parents = True, exist_ok = True)
    info = {"settings": {"seed": seed, "training_config": {"optimizer": {"new_module_lr_multiplier": m}}}}
    (run / "train_info.json").write_text(json.dumps(info), encoding = "utf-8")
    rows = ["epoch,macro_auroc,macro_ap,peak_gpu_memory_gb,train_images_per_second"] + [f"{i + 1},{a},0.2,4.0,40.0" for i, a in enumerate(aurocs)]
    (run / "fold_1" / "history.csv").write_text("\n".join(rows) + "\n", encoding = "utf-8")
    if done:
        (run / "fold_1" / "fold_done.json").write_text("{}", encoding = "utf-8")
        (run / "fold_1" / "oof_predictions.csv").write_text("x\n", encoding = "utf-8")


def read_env(out, name):
    return dict(line.split("=", 1) for line in (out / name).read_text(encoding = "utf-8").splitlines() if line)


def test_tune_extension_and_pick():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "results", Path(tmp) / "out"
        sp.RESULTS_ROOT = root
        make_run(root, "run_1", 2.0, [0.80, 0.81, 0.82, 0.825])
        make_run(root, "run_2", 5.0, [0.80, 0.82, 0.83, 0.828])
        make_run(root, "run_3", 10.0, [0.81, 0.82, 0.829, 0.831])
        make_run(root, "run_4", 20.0, [0.81, 0.83, 0.834, 0.833])

        # Kiểm tra: vòng 1 giữ 2 mức điểm cao nhất ở epoch <= 4; vòng 2 chưa xong --> m* chưa xác định
        sp.cmd_tune_rank(TUNE, out)
        assert read_env(out, "tune_rank.env")["TUNE_TOP2"] == '"20 10"'
        sp.cmd_tune_pick(TUNE, out)
        assert read_env(out, "tune_pick.env") == {"M_STAR": "", "TUNE_EXTEND": ""}

        # Kiểm tra: m* sau vòng 2 = 20, nằm ở biên trên --> mở rộng m = 40, chưa chốt m*
        make_run(root, "run_3", 10.0, [0.81, 0.82, 0.829, 0.831, 0.836, 0.835], done = True)
        make_run(root, "run_4", 20.0, [0.81, 0.83, 0.834, 0.833, 0.84, 0.838], done = True)
        sp.cmd_tune_pick(TUNE, out)
        assert read_env(out, "tune_pick.env") == {"M_STAR": "", "TUNE_EXTEND": "40"}

        # Kiểm tra: sau mở rộng, xếp hạng lại (điểm vòng 1 đọc ở epoch <= 4 dù lượt đã chạy xa hơn) rồi chọn lại; không mở rộng lần hai
        make_run(root, "run_5", 40.0, [0.80, 0.82, 0.831, 0.832, 0.95])
        sp.cmd_tune_rank(TUNE, out)
        assert read_env(out, "tune_rank.env")["TUNE_TOP2"] == '"20 40"'
        make_run(root, "run_5", 40.0, [0.80, 0.82, 0.831, 0.832, 0.845, 0.84], done = True)
        sp.cmd_tune_pick(TUNE, out)
        assert read_env(out, "tune_pick.env") == {"M_STAR": "40", "TUNE_EXTEND": ""}


def test_tune_no_extension_inside_grid():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "results", Path(tmp) / "out"
        sp.RESULTS_ROOT = root
        for i, (m, final) in enumerate(((2.0, None), (5.0, 0.84), (10.0, 0.835), (20.0, None))):
            history = [0.80, 0.81, 0.82, 0.83 if m in (5.0, 10.0) else 0.82] + ([final] if final else [])
            make_run(root, f"run_{i + 1}", m, history, done = final is not None)
        sp.cmd_tune_rank(TUNE, out)
        sp.cmd_tune_pick(TUNE, out)
        assert read_env(out, "tune_pick.env") == {"M_STAR": "5", "TUNE_EXTEND": ""}


def test_deadline_filter():
    import os
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"
        sp.RESULTS_ROOT = root
        make_run(root, "run_1", 5.0, [0.80, 0.81], done = True)
        assert sp.find_run(TUNE, m = 5.0) is not None

        # Kiểm tra: fold xong sau 12/12/2026 23:59 (giờ Việt Nam) tính là chưa chạy
        marker = root / TUNE / "run_1" / "fold_1" / "fold_done.json"
        os.utime(marker, (sp.DEADLINE + 60, sp.DEADLINE + 60))
        assert sp.find_run(TUNE, m = 5.0) is None


def test_tune_tie_keeps_declared_order():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "results", Path(tmp) / "out"
        sp.RESULTS_ROOT = root
        for i, m in enumerate((2.0, 5.0, 10.0, 20.0)):
            make_run(root, f"run_{i + 1}", m, [0.80, 0.81, 0.82, 0.83 if m in (5.0, 10.0) else 0.82])
        sp.cmd_tune_rank(TUNE, out)
        env = read_env(out, "tune_rank.env")
        assert env["TUNE_TOP2"] == '"5 10"', env


def test_gate1():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)

        def write(name, payload):
            (out / f"{name}.json").write_text(json.dumps(payload), encoding = "utf-8")

        def macro(difference, low, high):
            return {"comparison": {"macro_14": {"difference": difference, "ci_low": low, "ci_high": high}}}

        # Kiểm tra: thiếu Open-i --> chưa xác định
        write("g1_mscsg_vs_ccmm", macro(0.004, 0.001, 0.007))
        write("g1_mscsg_vs_headvm", macro(0.001, -0.002, 0.004))
        assert sp.evaluate_gate1(out)[0] == "NA"

        # Kiểm tra: đủ ba vế --> đạt
        write("g1_openi_mscsg_vs_ccmm", {"difference": -0.002, "ci95": [-0.006, 0.002]})
        assert sp.evaluate_gate1(out)[0] == "1"

        # Kiểm tra: kém VMamba-T cùng đầu đọc, hoặc Δ chưa đủ +0,003 --> không đạt
        write("g1_mscsg_vs_headvm", macro(-0.0005, -0.003, 0.002))
        assert sp.evaluate_gate1(out)[0] == "0"
        write("g1_mscsg_vs_headvm", macro(0.001, -0.002, 0.004))
        write("g1_mscsg_vs_ccmm", macro(0.0029, 0.0005, 0.005))
        assert sp.evaluate_gate1(out)[0] == "0"

        # Kiểm tra G2: đủ (1)-(3) thì chấm được dù thiếu so sánh diễn giải (4); 3/5 fold dương --> không đạt
        write("g1_mscsg_vs_ccmm", macro(0.004, 0.001, 0.007))
        write("g2_mscsg3_vs_ccmm3", macro(0.0035, 0.0012, 0.006))
        write("g2_openi_mscsg3_vs_ccmm3", {"difference": 0.001, "ci95": [-0.004, 0.006]})
        for k, d in zip((2, 3, 4, 5), (0.002, 0.001, -0.001, 0.003)):
            write(f"g2_f{k}_mscsg_vs_ccmm", macro(d, d - 0.003, d + 0.003))
        verdict, lines = sp.evaluate_gate2(out)
        assert verdict == "1" and any("chưa có so sánh (4)" in line for line in lines), lines
        write("g2_f5_mscsg_vs_ccmm", macro(-0.002, -0.005, 0.001))
        assert sp.evaluate_gate2(out)[0] == "0"


if __name__ == "__main__":
    for name, fn in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        fn()
        print(f"[PASS] {name}")
