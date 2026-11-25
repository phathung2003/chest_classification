"""Standalone external Open-i evaluator for the 4 independently proposed CNN-Mamba architectures.
Reuses analysis/evaluate_openi.py labels, images (dataset/openi/images_512/), and bootstrap comparison
without modifying analysis/evaluate_locked.py or any existing pipeline file.

Usage (WSL2, conda activate mamba-t29):
    python analysis/eval_proposed_openi.py --runs <run_dir>... --names <tag>... --output training_results/explore/proposed_hybrids/openi
"""

import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_CACHE_AUTOTUNING"] = "1"

import argparse
import json
import numpy as np
import pandas as pd
import torch

import config
import analysis.evaluate_openi as eoi
from models.ms_csg_mamba import MSCSGMambaCXR
from models.freq_dual_mamba import FreqDualMambaCXR
from models.conv_ncssd_mamba import ConvV2NCSSDMambaCXR
from models.anato_graph_mamba import AnatoGraphMambaCXR
from training.evaluate import evaluate
from utilities.data import create_dataloader, transform_setting
from utilities.dataset import NIHChestXrayDataset
from utilities.file import load_torch, read_json
from utilities.metric import with_probabilities
from utilities.setting import apply_config


def build_proposed_model(settings, num_classes):
    name = str(settings["model_name"])
    kwargs = dict(settings.get("model_kwargs") or {})
    kwargs["pretrained"] = False
    kwargs.pop("init_from", None)
    kwargs.pop("pinned_sha256", None)

    if name.startswith("MS-CSG-Mamba"):
        return MSCSGMambaCXR(num_classes, **kwargs)
    if name.startswith("FreqDual-Mamba"):
        return FreqDualMambaCXR(num_classes, **kwargs)
    if name.startswith("ConvV2-NCSSD-Mamba"):
        return ConvV2NCSSDMambaCXR(num_classes, **kwargs)
    if name.startswith("AnatoGraph-Mamba"):
        return AnatoGraphMambaCXR(num_classes, **kwargs)
    raise ValueError(f"Unsupported proposed model_name: {name!r}")


def score_run(run_directory, fold, workers, device):
    run_directory = Path(run_directory)
    info = read_json(run_directory / "train_info.json")
    settings = info["settings"]
    classes = list(settings["classes"])
    if int(settings["image_size"]) != eoi.IMAGE_SIZE:
        raise SystemExit(f"{run_directory}: image_size {settings['image_size']} != {eoi.IMAGE_SIZE}")

    apply_config({**config.CLIS_CONFIG, "IMAGE_SIZE": eoi.IMAGE_SIZE, **({} if workers is None else {"NUMBER_OF_WORKERS": int(workers)})})
    if not eoi.LABEL_PATH.is_file():
        raise SystemExit(f"Missing Open-i labels: {eoi.LABEL_PATH}")
    frame = pd.read_csv(eoi.LABEL_PATH)
    absent = [n for n in frame["Image Index"].head(50) if not (eoi.IMAGE_DIRECTORY / n).is_file()]
    if absent:
        raise SystemExit(f"Missing Open-i images in {eoi.IMAGE_DIRECTORY}")

    best = load_torch(run_directory / f"fold_{fold}" / "best_model.pt", device)
    if best.get("signature") != info["signature"] or int(best.get("fold")) != int(fold):
        raise SystemExit(f"{run_directory}: best_model.pt signature/fold mismatch")

    model = build_proposed_model(settings, len(classes)).to(device).eval()
    model.load_state_dict(best["model_state_dict"], strict = True)

    _, eval_transform = transform_setting()
    _, loader = create_dataloader(
        NIHChestXrayDataset, classes, device, frame, eval_transform, False,
        batch_size = int(settings["training_config"]["batch_size"]),
        seed = int(settings["seed"]) + 900_000,
    )
    _, _, targets, probabilities = evaluate(device, len(classes), model, loader)
    if not (targets == frame[classes].to_numpy(dtype = np.float32)).all():
        raise SystemExit(f"{run_directory}: loader labels mismatch Open-i CSV")
    del model, best
    return with_probabilities(frame, probabilities, classes)


def main():
    parser = argparse.ArgumentParser(description = "Evaluate proposed CNN-Mamba hybrids on external Open-i dataset")
    parser.add_argument("--runs", nargs = "+", required = True, help = "Run directories containing fold_<k>/best_model.pt")
    parser.add_argument("--names", nargs = "+", required = True, help = "Output CSV stem names (1-to-1 with --runs)")
    parser.add_argument("--fold", type = int, default = 1)
    parser.add_argument("--workers", type = int, default = 4)
    parser.add_argument("--output", type = Path, required = True)
    args = parser.parse_args()

    if len(args.runs) != len(args.names):
        raise SystemExit("--runs and --names must have equal length")

    args.output.mkdir(parents = True, exist_ok = True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kept = json.loads(eoi.CLASS_PATH.read_text(encoding = "utf-8"))["classes"]

    for run_dir, name in zip(args.runs, args.names):
        out_csv = args.output / f"{name}.csv"
        if not out_csv.is_file():
            df = score_run(run_dir, args.fold, args.workers, device)
            df.to_csv(out_csv, index = False)
        else:
            df = pd.read_csv(out_csv)
        truth = df[kept].to_numpy(dtype = np.int64)
        probs = df[[f"prob_{c}" for c in kept]].to_numpy(dtype = np.float64)
        m_auc, _ = eoi.macro_auroc(truth, probs, kept)
        print(f"[Open-i] {name:28s} | 10-class macro AUROC = {m_auc:.4f} | {out_csv}", flush = True)


if __name__ == "__main__":
    main()
