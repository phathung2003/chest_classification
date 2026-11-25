"""Standalone runner for the 4 independently proposed CNN-Mamba hybrid architectures
and their controlled ablation variants. Does NOT modify any existing files or signatures.

Architectures:
  ms_csg        : Arch 1 - MS-CSG-Mamba (full: CP-Stitch + M2C-FPN + SAC-LG Head)
  ms_csg_cp     : Ablation 1a - ccmm + CP-Stitch only
  ms_csg_fpn    : Ablation 1b - ccmm + CP-Stitch + M2C-FPN (GAP head, no SAC)
  ms_csg_nolg   : Ablation 1c - MS-CSG-Mamba without Symmetric Label-Graph
  ms_csg_v2     : Ablation 1d - MS-CSG-Mamba with ConvNeXt-V2-Tiny (FCMAE IN-1K) stages 1-2
  csg_head_vm   : Đối chứng - VMamba-T đủ 4 stage + CÙNG FPN + đầu đọc SAC-LG (tách phần lợi do đầu đọc với phần lợi do lai)
  csg_head_cx   : Đối chứng - ConvNeXt-T đủ 4 stage + CÙNG FPN + đầu đọc SAC-LG
  freq_dual     : Arch 2 - FreqDual-Mamba (Haar DWT HF GRN-CNN + VMamba + Bidirectional Cross-Gate)
  freq_nodwt    : Ablation 2a - FreqDual-Mamba without Haar DWT (raw RGB HF stream)
  freq_nogate   : Ablation 2b - FreqDual-Mamba without Bidirectional Cross-Gating
  conv_ncssd    : Arch 3 - ConvV2-NCSSD-Mamba (ConvNeXt-V2 + Interleaved Non-Causal SSD + Multi-Scale Head)
  conv_v2_only  : Ablation 3a - Pure ConvNeXt-V2-Tiny baseline (no NC-SSD, GAP head)
  conv_ncssd_gap: Ablation 3b - ConvNeXt-V2 + Interleaved NC-SSD with GAP head
  anato_graph   : Arch 4 - AnatoGraph-Mamba (Content-Adaptive Anatomical Zones + Contralateral Comparison)
  anato_nocontra: Ablation 4a - AnatoGraph-Mamba without contralateral asymmetry/symmetry tokens

Examples (WSL2 conda activate mamba-t29; Arch 3 conv_ncssd also runs natively on Windows!):
  python models/run_proposed_hybrids.py ms_csg --seed 42 --set TRAIN_PATIENT_FRACTION=0.3 PAUSE_AFTER_EPOCH=5
  python models/run_proposed_hybrids.py ms_csg --seed 42 --fold 1 --lr-multiplier 5.0
  python models/run_proposed_hybrids.py freq_dual --seed 42 --fold 1 --lr-multiplier 5.0
  python models/run_proposed_hybrids.py conv_ncssd --seed 42 --fold 1 --lr-multiplier 5.0
  python models/run_proposed_hybrids.py anato_graph --seed 42 --fold 1 --lr-multiplier 5.0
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
import ast
import copy

import config
import models.stitch_cxr as stx
import models.ms_csg_mamba as mscsg
import models.freq_dual_mamba as freqd
import models.conv_ncssd_mamba as ncssd
import models.anato_graph_mamba as anato
from models.run_stitch import stitch_hashes
from models.vmamba_cxr import sha256_file
from training.experiment import start_train
from utilities.dataset import NIHChestXrayDataset
from utilities.setting import apply_config

DEFAULT_NEW_MODULE_LR_MULT = 5.0

REGISTRY = {
    "ms_csg":         (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("full", s),         {"use_cp_stitch": True,  "use_m2c_fpn": True,  "use_sac_head": True,  "use_label_graph": True},  True),
    "ms_csg_cp":      (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("cp_only", s),      {"use_cp_stitch": True,  "use_m2c_fpn": False, "use_sac_head": False, "use_label_graph": False}, True),
    "ms_csg_fpn":     (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("cp_fpn", s),       {"use_cp_stitch": True,  "use_m2c_fpn": True,  "use_sac_head": False, "use_label_graph": False}, True),
    "ms_csg_nolg":    (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("no_lg", s),        {"use_cp_stitch": True,  "use_m2c_fpn": True,  "use_sac_head": True,  "use_label_graph": False}, True),
    "ms_csg_v2":      (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("convv2_full", s),  {"cnn_backbone": "convnextv2_tiny.fcmae_ft_in1k", "stitch_init": "identity", "use_cp_stitch": True, "use_m2c_fpn": True, "use_sac_head": True, "use_label_graph": True}, False),
    "csg_head_vm":    (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("head_vm", s),      {"layout": "mmmm", "use_cp_stitch": False, "use_m2c_fpn": True, "use_sac_head": True, "use_label_graph": True}, False),
    "csg_head_cx":    (mscsg.MSCSGMambaCXR, lambda s = None: mscsg.model_name("head_cx", s),      {"layout": "cccc", "use_cp_stitch": False, "use_m2c_fpn": True, "use_sac_head": True, "use_label_graph": True}, False),
    "freq_dual":      (freqd.FreqDualMambaCXR, lambda s = None: freqd.model_name("full", s),      {"use_dwt": True,  "use_bidir_gate": True,  "use_hf_stream": True},  True),
    "freq_nodwt":     (freqd.FreqDualMambaCXR, lambda s = None: freqd.model_name("no_dwt", s),    {"use_dwt": False, "use_bidir_gate": True,  "use_hf_stream": True},  True),
    "freq_nogate":    (freqd.FreqDualMambaCXR, lambda s = None: freqd.model_name("no_gate", s),   {"use_dwt": True,  "use_bidir_gate": False, "use_hf_stream": True},  True),
    "conv_ncssd":     (ncssd.ConvV2NCSSDMambaCXR, lambda s = None: ncssd.model_name("full", s),   {"use_ncssd": True,  "use_multiscale_head": True},  False),
    "conv_v2_only":   (ncssd.ConvV2NCSSDMambaCXR, lambda s = None: ncssd.model_name("cnn_only", s), {"use_ncssd": False, "use_multiscale_head": False}, False),
    "conv_ncssd_gap": (ncssd.ConvV2NCSSDMambaCXR, lambda s = None: ncssd.model_name("gap_only", s), {"use_ncssd": True,  "use_multiscale_head": False}, False),
    "anato_graph":    (anato.AnatoGraphMambaCXR, lambda s = None: anato.model_name("full", s),    {"use_contralateral": True,  "use_spatial_prior": True},  True),
    "anato_nocontra": (anato.AnatoGraphMambaCXR, lambda s = None: anato.model_name("no_contra", s), {"use_contralateral": False, "use_spatial_prior": True}, True),
}


def build_kwargs(name):
    _, _, extra, uses_ccmm_stitch = REGISTRY[name]
    kwargs = dict(extra)
    kwargs["grad_checkpoint"] = bool(config.BLOCK_GRAD_CHECKPOINT)
    if uses_ccmm_stitch:
        kwargs.setdefault("stitch_init", "lstsq")
        kwargs["pinned_sha256"] = {stx.VMAMBA_SOURCE.name: sha256_file(stx.VMAMBA_SOURCE), **stitch_hashes("ccmm", "lstsq")}
    elif kwargs.get("layout") == "mmmm":
        kwargs["pinned_sha256"] = {stx.VMAMBA_SOURCE.name: sha256_file(stx.VMAMBA_SOURCE)}     # VMamba-T đủ 4 stage: chỉ ghim mã VMamba, không có lớp nối
    if float(config.DROP_PATH_RATE) > 0:
        kwargs["drop_path_rate"] = float(config.DROP_PATH_RATE)
    return kwargs


def main():
    parser = argparse.ArgumentParser(description = "Train independently proposed CNN-Mamba hybrid architectures")
    parser.add_argument("name", choices = tuple(REGISTRY))
    parser.add_argument("--seed", type = int, default = 42)
    parser.add_argument("--fold", type = int, default = 1)
    parser.add_argument("--lr-multiplier", type = float, default = DEFAULT_NEW_MODULE_LR_MULT)
    parser.add_argument("--set", nargs = "+", default = [], metavar = "KEY=VALUE")
    args = parser.parse_args()

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value

    apply_config({**config.CLIS_CONFIG, **overrides, "SEED": int(args.seed), "TRAIN_ALL_FOLD": False, "SELECTED_FOLD": [int(args.fold)]})
    protocol = copy.deepcopy(config.CLIS_PROTOCOL)
    protocol["optimizer_config"]["new_module_lr_multiplier"] = float(args.lr_multiplier)

    model_cls, name_fn, _, _ = REGISTRY[args.name]
    m_name = name_fn()
    if float(config.TRAIN_PATIENT_FRACTION) < 1:
        m_name = f"{m_name} tune{round(float(config.TRAIN_PATIENT_FRACTION) * 100)}"
    if config.RUN_TAG:
        m_name = f"{m_name} {config.RUN_TAG}"

    start_train(
        model_name = m_name,
        dataset_class = NIHChestXrayDataset,
        model_factory = model_cls,
        model_kwargs = build_kwargs(args.name),
        **protocol,
    )


if __name__ == "__main__":
    main()
