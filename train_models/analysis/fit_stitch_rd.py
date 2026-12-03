"""Tính lớp nối RD (bình phương tối thiểu) cho mô hình lai tách độ phân giải models/stitch_rd.py.

Vì sao cần: trong mô hình RD, stage 1-2 ConvNeXt-T chạy trên ảnh 1024 px rồi giảm mẫu 2 x 2 về lưới 64 x 64, còn stage 3 (VMamba-T với layout ccmm,
ConvNeXt-T với cccc) được tiền huấn luyện trên đặc trưng stage 2 của chính họ đó. Lớp nối conv 1 x 1 đưa đặc trưng ConvNeXt 1024 px đã giảm mẫu về gần
đặc trưng stage 2 của họ đích tính trên ảnh 512 px của cùng ảnh, nên stage 3-4 xuất phát ở chế độ 512 px mà ccmm đã đạt 0,8621.

Cách tính (như analysis/fit_stitch.py, dùng lại solve_stitch / r_squared):
  - X: ConvNeXt-T ImageNet stem + stage 1-2 trên ảnh images_1024_aligned, trung bình 2 x 2 --> (64 x 64, 192)
  - Y: stage 2 của họ đích (VMamba-T hoặc ConvNeXt-T ImageNet nguyên bản) trên ảnh images_512_aligned của cùng ảnh --> (64 x 64, 192)
  - Nghiệm ridge của Y = X·W + b trên 3/4 số ảnh; R² trên 1/4 ảnh để riêng, kèm R² của lớp nối đơn vị
Ảnh lấy từ các fold huấn luyện (không lấy fold Validation, không mở Test), mỗi bệnh nhân một ảnh, cùng cách chọn và seed với analysis/fit_stitch.py, không dùng nhãn.

Ví dụ (WSL2, conda activate mamba-t29):
    python analysis/fit_stitch_rd.py --layout ccmm
    python analysis/fit_stitch_rd.py --layout cccc
Kết quả: pretrained/stitch/stitch_rd_c2<họ đích>_stage2.pt (weight, bias, R², danh sách ảnh). models/run_detail.py ghi SHA-256 của tệp vào model_kwargs.
Không ghi đè tệp đã có (lượt đã chạy ghim SHA-256 của tệp): muốn khớp lại thì xóa tệp cũ và ghi lý do vào prereg mục 7.
"""
# Khai báo utilities
import sys
import os
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"                           # cuBLAS tất định (DETERMINISTIC_ALGORITHMS)
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"                                  # mamba-ssm >= 2.3 ở chế độ tất định: lưu autotune kernel Triton thay vì cảnh báo

# Khai báo thư viện
import argparse

import torch

import config
import models.stitch_cxr as stx
import models.stitch_rd as rd
import models.vmamba_cxr as vmx
from analysis.fit_stitch import RIDGE, TOKENS_PER_IMAGE, r_squared, solve_stitch
from utilities.data import create_dataloader, load_dataset, transform_setting
from utilities.dataset import NIHChestXrayDataset
from utilities.log import timestamp
from utilities.setting import apply_config

SOURCE_SIZE = 512 * rd.FACTOR                                               # Ảnh của nửa CNN trong mô hình RD
TARGET_SIZE = 512                                                           # Ảnh mà stage 3-4 được giữ chế độ


# ============================================================
# DataLoader ảnh của `frame` ở kích thước `size` (bộ ảnh aligned theo IMAGE_SIZE, cùng thứ tự ảnh)
def loader_at(size, frame, classes, device, batch_size, seed):
    apply_config({"IMAGE_SIZE": int(size)})
    _, eval_transform = transform_setting()
    _, loader = create_dataloader(NIHChestXrayDataset, classes, device, frame.copy(), eval_transform, False, batch_size = batch_size, seed = seed)
    return loader


# Đặc trưng nguồn (ConvNeXt 1024 px, giảm mẫu) và đích (stage 2 của họ đích ở 512 px) trên cùng ảnh, lấy cùng các token ngẫu nhiên ở mỗi ảnh
# Trả về: (x, y) dạng (số ảnh, token, c)
def collect(source_model, target_model, source_loader, target_loader, device, generator):
    xs, ys = [], []
    with torch.no_grad():
        for (big, _), (small, _) in zip(source_loader, target_loader):
            x = source_model.stage_features(big.to(device), rd.REDUCE_AFTER, stitched = False).float().flatten(2).transpose(1, 2).cpu()     # (b, 4096, 192)
            y = target_model.stage_features(small.to(device), rd.REDUCE_AFTER, stitched = False).float().flatten(2).transpose(1, 2).cpu()
            if x.shape != y.shape:
                raise RuntimeError(f"Lưới nguồn {tuple(x.shape)} khác lưới đích {tuple(y.shape)}")
            index = torch.randperm(x.size(1), generator = generator)[:TOKENS_PER_IMAGE]
            xs.append(x[:, index])
            ys.append(y[:, index])
    return torch.cat(xs), torch.cat(ys)


# ============================================================
def main():
    parser = argparse.ArgumentParser(description = "Lớp nối RD bình phương tối thiểu: ConvNeXt-T 1024 px (giảm mẫu 2 x 2) --> stage 2 của họ đích ở 512 px")
    parser.add_argument("--layout", default = "ccmm", choices = rd.LAYOUTS)
    parser.add_argument("--images", type = int, default = 96, help = "Số ảnh (mỗi bệnh nhân một ảnh); 3 / 4 để khớp, 1 / 4 để đo R²")
    parser.add_argument("--fold", type = int, default = 1, help = "Fold Validation (không lấy ảnh từ fold này)")
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--batch-size", type = int, default = 4)
    parser.add_argument("--workers", type = int, default = 2)
    parser.add_argument("--device", default = "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                                 # Selective scan bản PyTorch của VMamba trên CPU
    path = rd.stitch_path(args.layout)

    # Kiểm tra không ghi đè tệp lớp nối đã có
    if path.is_file():
        raise SystemExit(f"{path} đã có (SHA-256 {vmx.sha256_file(path)}): không ghi đè")

    # step 1. Ảnh huấn luyện: mỗi bệnh nhân một ảnh, chọn ngẫu nhiên có seed, không lấy fold Validation (như analysis/fit_stitch.py)
    apply_config({**config.CLIS_CONFIG, "NUMBER_OF_WORKERS": int(args.workers)})
    train_df, _, _, classes, _ = load_dataset()
    frame = train_df[train_df["Fold"] != int(args.fold)]
    frame = frame.groupby(config.PATIENT_ID_COLUMN).sample(n = 1, random_state = args.seed).sample(n = args.images, random_state = args.seed).reset_index(drop = True)
    image_ids = frame[config.IMAGE_ID_COLUMN].tolist()
    fit_images = (3 * args.images) // 4

    # step 2. Hai DataLoader cùng thứ tự ảnh: 1024 px cho nửa CNN của mô hình RD, 512 px cho họ đích
    #         load_dataset đổi image_path theo IMAGE_SIZE lúc đọc, nên mỗi kích thước đọc lại danh sách rồi lọc đúng các ảnh đã chọn
    loaders = {}
    for size in (SOURCE_SIZE, TARGET_SIZE):
        apply_config({"IMAGE_SIZE": int(size)})
        sized_df = load_dataset()[0].set_index(config.IMAGE_ID_COLUMN).loc[image_ids].reset_index()
        loaders[size] = loader_at(size, sized_df, classes, device, int(args.batch_size), args.seed)

    # step 3. Hai mô hình ImageNet nguyên bản: RD (chỉ dùng nửa CNN, lớp nối đơn vị) và backbone một họ của họ đích
    target_family = args.layout[rd.REDUCE_AFTER + 1]
    source_model = rd.ResolutionDecoupledCXR(len(classes), layout = args.layout, stitch_init = "identity", pretrained = True).to(device).eval()
    target_model = stx.StitchCXR(len(classes), layout = target_family * len(args.layout), pretrained = True).to(device).eval()
    x, y = collect(source_model, target_model, loaders[SOURCE_SIZE], loaders[TARGET_SIZE], device, torch.Generator().manual_seed(args.seed))

    # step 4. Nghiệm ridge trên ảnh khớp, R² trên ảnh để riêng
    channels = x.size(-1)
    weight, bias = solve_stitch(x[:fit_images].reshape(-1, channels), y[:fit_images].reshape(-1, channels))
    held_x, held_y = x[fit_images:].reshape(-1, channels), y[fit_images:].reshape(-1, channels)
    r2 = r_squared(held_x, held_y, weight, bias)
    r2_identity = r_squared(held_x, held_y, torch.eye(channels, dtype = torch.float64), torch.zeros(channels, dtype = torch.float64))

    # step 5. Lưu
    stx.STITCH_DIRECTORY.mkdir(parents = True, exist_ok = True)
    torch.save({"weight": weight.float(), "bias": bias.float(), "source": "c", "target": target_family, "stage": rd.REDUCE_AFTER, "r2": r2, "r2_identity": r2_identity,
                "images": image_ids, "fit_images": int(fit_images), "tokens_per_image": int(x.size(1)), "source_size": SOURCE_SIZE, "target_size": TARGET_SIZE,
                "image_variant": str(config.CLIS_CONFIG["IMAGE_VARIANT"]), "ridge": RIDGE, "seed": int(args.seed), "created_at": timestamp()}, path)
    print(f"Lớp nối RD {args.layout} (c {SOURCE_SIZE} px giảm mẫu --> {target_family} {TARGET_SIZE} px, {channels} kênh): khớp trên {fit_images} ảnh x {x.size(1)} token | "
          f"R² ảnh để riêng {r2:.3f} (lớp nối đơn vị {r2_identity:.3f}) | {path.name} SHA-256 {vmx.sha256_file(path)}", flush = True)


if __name__ == "__main__":
    main()
