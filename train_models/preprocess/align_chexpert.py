# Khai báo utilities
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Khai báo thư viện
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import config
from preprocess.align_midline import rle_decode, shift_horizontal, midline
from utilities.log import TqdmComma

# ============================================================
# Căn đường giữa cơ thể về giữa ảnh cho CheXpert (cùng cách với preprocess/align_midline.py của NIH), đệm đen thành ảnh vuông, rồi resize.
#   Đọc danh sách ảnh từ dataset/chexpert/train_folds.csv và test.csv (notebook preprocess/chexpert.ipynb chạy trước).
#   x_mid = trung bình hoành độ trọng tâm phổi trái và phổi phải (mặt nạ CheXmask CheXpert.csv, thư mục OriginalResolution, quy về pixel ảnh gốc),
#   dx = round(W / 2 - x_mid), đệm đen trên-dưới hoặc trái-phải cho đủ vuông (ảnh CheXpert không vuông, không cắt mất phổi, không méo),
#   rồi dịch ngang dx pixel trên ảnh đã đệm (đệm 0), resize LANCZOS về <kích thước>, PNG xám.
# Mặt nạ có Dice RCA (Mean) < --rca-min, thiếu dòng CheXmask hoặc mặt nạ rỗng: không dịch (dx = 0), vẫn đệm vuông, ghi lý do.
# Kết quả: dataset/chexpert/images_<kích thước>_aligned/ và dataset/chexpert/alignment_midline.csv
# (dx, pad_left, pad_top theo pixel ảnh gốc: áp cùng phép biến đổi cho hộp bao khi phân tích vị trí).
#
# Chạy --check trước: lưới 5 x 10 ảnh phủ mặt nạ và thống kê vị trí / diện tích phổi (quy ước RLE như NIH: start tính từ 1, trải phẳng theo hàng).
#   python preprocess/align_chexpert.py 512 --check 50
#   python preprocess/align_chexpert.py 512
# Chạy lại đúng lệnh sau khi bị ngắt: ảnh đã có được bỏ qua (alignment_midline.csv được tính lại toàn bộ).
CHEXPERT_DATASET_DIRECTORY = config.DATASET_DIRECTORY / "chexpert"
CHEXMASK_CSV = config.ORIGINAL_DATASET_DIRECTORY / "CheXmask" / "OriginalResolution" / "CheXpert.csv"
ALIGNMENT_CSV = CHEXPERT_DATASET_DIRECTORY / "alignment_midline.csv"
MASK_COLUMNS = ["Path", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Height", "Width"]


# ============================================================
# Đường giữa từ một dòng CheXmask, tính theo pixel mặt nạ (ảnh gốc chưa mở ở bước này). Trả về (Path, x_mid hoặc None, chiều rộng mặt nạ, thông tin)
def mask_midline(job):
    row, rca_min, one_based, order = job
    x_mid, info = midline(row, int(row["Width"]), rca_min, one_based, order)
    return row["Path"], x_mid, int(row["Width"]), info


# ============================================================
# Đọc CheXmask theo khối (tệp 9,4 GB), chỉ giữ ảnh cần dùng và tính đường giữa ngay trong lúc đọc để không giữ chuỗi RLE trong bộ nhớ
def read_midlines(path, wanted, rca_min, one_based, order, pool):
    header = pd.read_csv(path, nrows = 0).columns.tolist()
    missing = [c for c in MASK_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path}: thiếu cột {missing}. Các cột có trong tệp: {header}")
    wanted, midlines = set(wanted), {}
    for chunk in TqdmComma(pd.read_csv(path, usecols = MASK_COLUMNS, chunksize = 2000), desc = "Đọc CheXmask + tính đường giữa", unit = " khối"):
        rows = chunk[chunk["Path"].isin(wanted)].drop_duplicates(subset = ["Path"]).to_dict("records")
        for key, x_mid, mask_width, info in pool.map(mask_midline, [(row, rca_min, one_based, order) for row in rows], chunksize = 16):
            midlines[key] = (x_mid, mask_width, info)
    return midlines


# ============================================================
# Đệm đen cho đủ vuông, ảnh nằm giữa. Trả về (ảnh vuông, pad_left, pad_top)
def pad_square(pixels):
    height, width = pixels.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    square = np.zeros((side, side), dtype = pixels.dtype)
    square[top:top + height, left:left + width] = pixels
    return square, left, top


# ============================================================
# Một ảnh: đọc ảnh gốc, quy x_mid về pixel ảnh, dịch, đệm vuông, resize, lưu (tệp tạm rồi đổi tên). Trả về dòng của alignment_midline.csv
def align_image(job):
    name, source, target, size, x_mid_mask, mask_width = job
    with Image.open(source) as image:
        width, height = image.size
        x_mid = None if x_mid_mask is None else x_mid_mask * width / mask_width     # Mặt nạ khác kích thước ảnh: quy về pixel ảnh
        dx = 0 if x_mid is None else int(round(width / 2 - x_mid))
        side = max(width, height)
        pad_left, pad_top = (side - width) // 2, (side - height) // 2
        if not target.exists():
            square, pad_left, pad_top = pad_square(np.asarray(image.convert("L")))
            square = shift_horizontal(square, dx)                                   # Đệm trước rồi dịch: phần dịch ra nằm trong vùng đệm, không mất ảnh khi |dx| <= pad_left
            resized = Image.fromarray(square).resize((size, size), Image.Resampling.LANCZOS)
            temporary = target.with_name(f"{target.stem}.part.png")
            resized.save(temporary, format = "PNG")
            os.replace(temporary, target)
    return {config.IMAGE_ID_COLUMN: name, "image_width": width, "image_height": height, "x_mid": x_mid, "dx": dx,
            "dx_fraction": dx / width, "pad_left": pad_left, "pad_top": pad_top}


# ============================================================
# Kiểm tra quy ước RLE trên ảnh thật: phổi phải của bệnh nhân nằm ở nửa TRÁI ảnh (quy ước PA / AP), diện tích mỗi phổi 5-25% ảnh,
# kích thước mặt nạ cùng tỉ lệ với ảnh, và lưới ảnh phủ mặt nạ (đỏ: phổi phải, xanh dương: phổi trái, xanh lá: đường giữa ước tính, xám: giữa ảnh)
def check_masks(images, source_directory, count, args):
    picked = images.sample(n = min(count, len(images)), random_state = 2026)
    wanted = set(picked["chexmask_path"])
    masks = {}
    for chunk in TqdmComma(pd.read_csv(args.chexmask, usecols = MASK_COLUMNS, chunksize = 2000), desc = "Đọc CheXmask", unit = " khối"):
        for row in chunk[chunk["Path"].isin(wanted)].to_dict("records"):
            masks[row["Path"]] = row
        if len(masks) == len(wanted):
            break

    rows, thumbnails, thumb = [], [], 160
    for key, original in zip(picked["chexmask_path"], picked["original_path"]):
        row = masks.get(key)
        with Image.open(source_directory / str(original)) as image:
            pixels = np.asarray(image.convert("L"))
        x_mid, info = midline(row, pixels.shape[1], -np.inf, not args.rle_zero_based, args.rle_order)
        rows.append({"path": key, **info, "x_mid": x_mid, "dx": None if x_mid is None else pixels.shape[1] / 2 - x_mid,
                     "aspect_match": None if row is None else abs(row["Height"] / row["Width"] - pixels.shape[0] / pixels.shape[1]) < 0.01})
        canvas = Image.fromarray(pixels).convert("RGB").resize((thumb, thumb))
        if row is not None and info["mask_status"] == "ok":
            height, width = int(row["Height"]), int(row["Width"])
            overlay = np.zeros((height, width, 3), np.uint8)
            overlay[rle_decode(row["Right Lung"], height, width, not args.rle_zero_based, args.rle_order)] = (255, 0, 0)
            overlay[rle_decode(row["Left Lung"], height, width, not args.rle_zero_based, args.rle_order)] = (0, 80, 255)
            canvas = Image.blend(canvas, Image.fromarray(overlay).resize((thumb, thumb)), 0.35)
        draw = ImageDraw.Draw(canvas)
        draw.line([(thumb // 2, 0), (thumb // 2, thumb)], fill = (160, 160, 160))
        if x_mid is not None:
            x = x_mid / pixels.shape[1] * thumb
            draw.line([(x, 0), (x, thumb)], fill = (0, 255, 0))
        thumbnails.append(canvas)

    grid = Image.new("RGB", (10 * thumb, ((len(thumbnails) + 9) // 10) * thumb))
    for i, canvas in enumerate(thumbnails):
        grid.paste(canvas, ((i % 10) * thumb, (i // 10) * thumb))
    output = CHEXPERT_DATASET_DIRECTORY / f"alignment_check_{args.rle_order}_{'0' if args.rle_zero_based else '1'}based.png"
    grid.save(output)

    frame = pd.DataFrame(rows)
    ok = frame[frame["mask_status"] == "ok"]
    half = ok["right_lung_centroid_x"] < ok["left_lung_centroid_x"]
    area = ok[["left_lung_area", "right_lung_area"]].stack()
    print(f"Quy ước RLE: start tính từ {0 if args.rle_zero_based else 1}, trải phẳng order = {args.rle_order}")
    print(f"Có mặt nạ: {len(ok)}/{len(frame)} ảnh | trạng thái: {frame['mask_status'].value_counts().to_dict()}")
    print(f"Tỉ lệ cao / rộng của mặt nạ khớp ảnh gốc: {frame['aspect_match'].dropna().mean():.1%} (cần 100%)")
    print(f"Phổi phải nằm bên trái phổi trái trên ảnh: {half.mean():.1%} (cần ~100%)")
    print(f"Diện tích mỗi phổi trong 5-25% ảnh: {area.between(0.05, 0.25).mean():.1%} | trung vị {area.median():.1%}")
    print(f"|dx| trung vị: {ok['dx'].abs().median():.1f} px ảnh gốc")
    print(f"Lưới kiểm tra bằng mắt: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Căn đường giữa (CheXmask), đệm vuông rồi resize ảnh CheXpert vào dataset/chexpert/images_<kích thước>_aligned/")
    parser.add_argument("size", type = int, help = "Kích thước ảnh, chia hết cho 32 (ví dụ 512)")
    parser.add_argument("--chexmask", type = Path, default = CHEXMASK_CSV, help = "Đường dẫn CheXpert.csv của CheXmask (OriginalResolution)")
    parser.add_argument("--rca-min", type = float, default = 0.7, help = "Ngưỡng Dice RCA (Mean) để tin mặt nạ (như NIH)")
    parser.add_argument("--rle-order", choices = ["C", "F"], default = "C", help = "Thứ tự trải phẳng RLE: C (theo hàng) | F (theo cột)")
    parser.add_argument("--rle-zero-based", action = "store_true", help = "start của RLE tính từ 0 (mặc định tính từ 1)")
    parser.add_argument("--check", type = int, default = 0, metavar = "N", help = "Chỉ kiểm tra quy ước RLE trên N ảnh ngẫu nhiên, không tạo bộ ảnh")
    parser.add_argument("--workers", type = int, default = max(1, (os.cpu_count() or 2) - 2), help = "Số tiến trình song song (GPU đang huấn luyện thì nên giảm)")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("Kích thước phải là số dương chia hết cho 32")

    # Mọi ảnh của train_folds.csv và test.csv, mỗi ảnh một lần
    dataset_info = json.loads((CHEXPERT_DATASET_DIRECTORY / "dataset_info.json").read_text(encoding = "utf-8"))
    source_directory = Path(dataset_info["source_directory"])
    train_df = pd.read_csv(CHEXPERT_DATASET_DIRECTORY / "train_folds.csv")
    test_df = pd.read_csv(CHEXPERT_DATASET_DIRECTORY / "test.csv")
    train_df["split"] = np.where(train_df["Fold"] == 1, "validation_fold_1", "train_fold_1")
    test_df["split"] = "test"
    images = pd.concat([train_df, test_df]).drop_duplicates(subset = [config.IMAGE_ID_COLUMN])

    if args.check:
        check_masks(images, source_directory, args.check, args)
        sys.exit(0)

    target_directory = CHEXPERT_DATASET_DIRECTORY / f"images_{args.size}_aligned"
    target_directory.mkdir(parents = True, exist_ok = True)
    for partial in target_directory.glob("*.part.png"):
        partial.unlink()

    # Kiểm tra đủ ảnh gốc trước khi chạy (so tên tệp với danh sách thư mục, nhanh hơn kiểm tra từng tệp)
    sources = [source_directory / str(original) for original in images["original_path"]]
    listed = {}
    for source in sources:
        if source.parent not in listed:
            listed[source.parent] = set(os.listdir(source.parent)) if source.parent.is_dir() else set()
    missing = [str(source) for source in sources if source.name not in listed[source.parent]]
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing):,} ảnh gốc, ví dụ: {missing[0]}")

    with ProcessPoolExecutor(max_workers = args.workers) as pool:
        midlines = read_midlines(args.chexmask, images["chexmask_path"], args.rca_min, not args.rle_zero_based, args.rle_order, pool)
        print(f"CheXmask: {len(midlines):,}/{len(images):,} ảnh có dòng mặt nạ")
        jobs = []
        for name, key, source in zip(images[config.IMAGE_ID_COLUMN], images["chexmask_path"], sources):
            x_mid_mask, mask_width, _ = midlines.get(key, (None, 1, None))
            jobs.append((name, source, target_directory / str(name), args.size, x_mid_mask, mask_width))
        records = list(TqdmComma(pool.map(align_image, jobs, chunksize = 32), total = len(jobs), desc = f"Căn giữa + đệm vuông + resize {args.size} px"))

    # Thông tin mặt nạ (trạng thái, trọng tâm, diện tích; theo pixel mặt nạ) ghép vào từng ảnh
    information = [midlines.get(key, (None, None, {"mask_status": "missing"}))[2] for key in images["chexmask_path"]]
    alignment = pd.concat([pd.DataFrame(records), pd.DataFrame(information)], axis = 1).merge(images[[config.IMAGE_ID_COLUMN, "split"]], on = config.IMAGE_ID_COLUMN)
    alignment.to_csv(ALIGNMENT_CSV, index = False)

    # Báo cáo: tỉ lệ ảnh không dịch được theo tập, |dx| trung vị, các ảnh |dx| > 15% chiều rộng (cần xem bằng mắt)
    print(f"\nĐã lưu {ALIGNMENT_CSV} | ảnh: {target_directory}")
    print(alignment.groupby("split")["mask_status"].value_counts(normalize = True).unstack(fill_value = 0).round(4).to_string())
    print(f"|dx| trung vị: {alignment['dx'].abs().median():.0f} px | |dx| > 15% chiều rộng: {(alignment['dx_fraction'].abs() > 0.15).sum():,} ảnh")
