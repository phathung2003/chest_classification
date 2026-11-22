"""Xác suất Validation của từng nhánh mô hình lai song song (models/stitch_duo.py): nhánh CNN, nhánh Mamba và đầu ra gộp.

Báo cáo kèm của phương án B1 (prereg/analysis_plan.md mục 7, dòng 2026-11-21 21:20): AUROC từng nhánh; nhánh Mamba của Duo so với ccmm seed 42
(huấn luyện chung có làm nhánh Mamba tốt hơn ccmm huấn luyện riêng không), nhánh CNN so với ConvNeXt-T seed 42.
Kiểm tra: đầu ra gộp chấm lại phải trùng oof_predictions.csv của lượt (độ lệch xác suất ≤ 1e-4), nếu không thì dừng.

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/duo_branches.py --run training_results/nih_chest_xray_14/convnextvmamba_duo_cxr_512px/run_1 --output training_results/explore/hkd_arch
Kết quả: <output>/duo_<nhánh>.csv cùng định dạng oof_predictions.csv (analysis/compare_clis.py đọc được)
"""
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
import argparse

import numpy as np
import pandas as pd

import config
import models.stitch_duo as duo
from analysis.evaluate_locked import MAX_PROBABILITY_DIFFERENCE, build_model
from analysis.weight_soup import load_run, predict, prepare_data
from utilities.file import save_csv
from utilities.setting import device_info


def main():
    parser = argparse.ArgumentParser(description = "Xác suất Validation từng nhánh của mô hình Duo")
    parser.add_argument("--run", type = Path, required = True, help = "Thư mục lượt chạy Duo (chứa train_info.json)")
    parser.add_argument("--fold", type = int, default = 1)
    parser.add_argument("--output", type = Path, required = True)
    parser.add_argument("--workers", type = int, default = None)
    args = parser.parse_args()

    # Lượt chạy, dữ liệu Validation của fold và mô hình (trọng số EMA tốt nhất)
    settings, state = load_run(args.run, args.fold)
    if not settings["model_name"].startswith(duo.MODEL_NAME):
        raise SystemExit(f"{args.run}: không phải lượt {duo.MODEL_NAME}")
    train_df, classes = prepare_data(settings, args.workers)
    frame = train_df[train_df["Fold"] == int(args.fold)].reset_index(drop = True)
    device = device_info()
    model = build_model(settings, len(classes))
    model.load_state_dict(state, strict = True)
    model = model.to(device)

    # Xác suất của từng đầu ra
    args.output.mkdir(parents = True, exist_ok = True)
    columns = [f"prob_{name}" for name in classes]
    results = {}
    for output in duo.OUTPUTS:
        model.output = output
        results[output] = predict(model, settings, frame, classes, device)
        save_csv(args.output / f"duo_{output}.csv", results[output])
        print(f"Nhánh {output}: đã ghi {args.output / f'duo_{output}.csv'}", flush = True)

    # Kiểm tra đầu ra gộp trùng dự đoán lúc huấn luyện
    saved = pd.read_csv(args.run / f"fold_{args.fold}" / "oof_predictions.csv").set_index(config.IMAGE_ID_COLUMN)
    fused = results["fused"].set_index(config.IMAGE_ID_COLUMN)
    difference = float(np.abs(fused.loc[saved.index, columns].to_numpy() - saved[columns].to_numpy()).max())
    print(f"Đầu ra gộp so với oof_predictions.csv: lệch tối đa {difference:.2e}", flush = True)
    if difference > MAX_PROBABILITY_DIFFERENCE:
        raise SystemExit(f"Lệch {difference:.2e} > {MAX_PROBABILITY_DIFFERENCE:g}: không dùng xác suất từng nhánh")


if __name__ == "__main__":
    main()
