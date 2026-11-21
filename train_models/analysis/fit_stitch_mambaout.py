"""Tính lớp nối bình phương tối thiểu ConvNeXt-T --> MambaOut-T sau stage 2 cho đối chứng ccoo (models/stitch_mambaout.py).

Cùng cách làm với analysis/fit_stitch.py: dùng lại collect, solve_stitch, r_squared; cùng cách chọn ảnh (fold huấn luyện, mỗi bệnh nhân một ảnh, 96 ảnh,
seed 0, không nhãn); 3 / 4 ảnh để khớp, 1 / 4 để đo R². Chỉ khác họ đích: MambaOut-T ImageNet nguyên bản (timm mambaout_tiny.in1k), đặc trưng NHWC
được đổi về NCHW trước khi lấy token nên hai họ cùng thứ tự token.

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/fit_stitch_mambaout.py
    python analysis/fit_stitch_mambaout.py --device cpu          --> khi GPU đang bận
Kết quả: pretrained/stitch/stitch_c2o_stage2.pt (weight, bias, R², danh sách ảnh). models/run_hybrid.py ghi SHA-256 của tệp vào model_kwargs.
"""
# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Khai báo thư viện
import argparse

import timm
import torch
import torch.nn as nn

import config
import models.stitch_cxr as stx
import models.stitch_mambaout as mo
from analysis.fit_stitch import RIDGE, collect, r_squared, solve_stitch
from models.vmamba_cxr import sha256_file
from utilities.data import create_dataloader, load_dataset, transform_setting
from utilities.dataset import NIHChestXrayDataset
from utilities.log import timestamp
from utilities.setting import apply_config


# ============================================================
# MambaOut-T ImageNet nguyên bản, chỉ dùng để lấy đặc trưng sau một stage (giao diện stage_features như StitchCXR mà fit_stitch.collect gọi)
class MambaOutStages(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model(mo.MAMBAOUT_WEIGHTS, pretrained = True, num_classes = 0)

    # Đặc trưng sau stage `last` (0-3), NHWC --> NCHW như ConvNeXt
    def stage_features(self, x, last, stitched = False):
        x = self.net.stem(x)
        for stage in range(last + 1):
            x = self.net.stages[stage](x)
        return x.permute(0, 3, 1, 2)


# ============================================================
def main():
    parser = argparse.ArgumentParser(description = "Lớp nối bình phương tối thiểu ConvNeXt-T --> MambaOut-T sau stage 2 (ảnh huấn luyện, không nhãn)")
    parser.add_argument("--images", type = int, default = 96, help = "Số ảnh (mỗi bệnh nhân một ảnh); 3 / 4 để khớp, 1 / 4 để đo R²")
    parser.add_argument("--fold", type = int, default = 1, help = "Fold Validation (không lấy ảnh từ fold này)")
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--batch-size", type = int, default = 4)
    parser.add_argument("--workers", type = int, default = 2)
    parser.add_argument("--device", default = "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    # Ảnh huấn luyện: đúng cách chọn của analysis/fit_stitch.py
    apply_config({**config.CLIS_CONFIG, "NUMBER_OF_WORKERS": int(args.workers)})
    train_df, _, _, classes, _ = load_dataset()
    frame = train_df[train_df["Fold"] != int(args.fold)]
    frame = frame.groupby(config.PATIENT_ID_COLUMN).sample(n = 1, random_state = args.seed).sample(n = args.images, random_state = args.seed).reset_index(drop = True)
    _, eval_transform = transform_setting()
    _, loader = create_dataloader(NIHChestXrayDataset, classes, device, frame, eval_transform, False, batch_size = int(args.batch_size), seed = args.seed)
    fit_images = (3 * args.images) // 4

    # Hai backbone ImageNet nguyên bản, đặc trưng sau stage 2 trên cùng ảnh, cùng token
    source, target = mo.LAYOUT[mo.BOUNDARY], mo.LAYOUT[mo.BOUNDARY + 1]
    models = {source: stx.StitchCXR(len(classes), layout = "cccc", pretrained = True).to(device).eval(), target: MambaOutStages().to(device).eval()}
    features = collect(models, loader, mo.BOUNDARY, device, torch.Generator().manual_seed(args.seed))
    x, y = features[source], features[target]
    channels = x.size(-1)
    if y.size(-1) != channels or y.shape[:2] != x.shape[:2]:
        raise SystemExit(f"Đặc trưng hai họ không cùng hình dạng: {tuple(x.shape)} và {tuple(y.shape)}")

    # Nghiệm ridge trên ảnh khớp, R² trên ảnh để riêng (kèm R² của lớp nối đơn vị)
    weight, bias = solve_stitch(x[:fit_images].reshape(-1, channels), y[:fit_images].reshape(-1, channels))
    held_x, held_y = x[fit_images:].reshape(-1, channels), y[fit_images:].reshape(-1, channels)
    r2 = r_squared(held_x, held_y, weight, bias)
    r2_identity = r_squared(held_x, held_y, torch.eye(channels, dtype = torch.float64), torch.zeros(channels, dtype = torch.float64))

    # Lưu như analysis/fit_stitch.py
    path = mo.stitch_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save({"weight": weight.float(), "bias": bias.float(), "source": source, "target": target, "stage": int(mo.BOUNDARY), "r2": r2, "r2_identity": r2_identity,
                "images": frame[config.IMAGE_ID_COLUMN].tolist(), "fit_images": int(fit_images), "tokens_per_image": int(x.size(1)), "image_size": int(config.IMAGE_SIZE),
                "image_variant": str(config.IMAGE_VARIANT), "ridge": RIDGE, "seed": int(args.seed), "target_weights": mo.MAMBAOUT_WEIGHTS, "created_at": timestamp()}, path)
    print(f"Ranh giới sau stage {mo.BOUNDARY + 1} ({source} --> {target}, {channels} kênh): khớp trên {fit_images} ảnh x {x.size(1)} token | "
          f"R² ảnh để riêng {r2:.3f} (lớp nối đơn vị {r2_identity:.3f}) | {path.name} SHA-256 {sha256_file(path)}", flush = True)


if __name__ == "__main__":
    main()
