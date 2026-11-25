# ============================================================
# Comprehensive Verification & Profiling Suite for All 4 Proposed CNN-Mamba Hybrids:
#   1. MS-CSG-Mamba       (models/ms_csg_mamba.py)
#   2. FreqDual-Mamba     (models/freq_dual_mamba.py)
#   3. ConvV2-NCSSD-Mamba (models/conv_ncssd_mamba.py)
#   4. AnatoGraph-Mamba   (models/anato_graph_mamba.py)
#
# Runs strictly on CPU (no GPU interference with active training jobs).
# On Windows without Triton, injects a minimal CPU-only stub so vendored vmamba.py
# falls back cleanly to its pure-PyTorch selective scan reference.
# ============================================================

import sys
import os
import types
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import traceback
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

# Minimal Windows CPU fallback stub when Triton is absent (WSL2 mamba-t29 has real Triton)
try:
    import triton  # noqa: F401
except ImportError:
    triton_stub = types.ModuleType("triton")
    triton_stub.jit = lambda fn = None, **kw: (fn if fn is not None else (lambda f: f))
    triton_stub.autotune = lambda *a, **kw: (lambda f: f)
    triton_stub.cdiv = lambda a, b: (a + b - 1) // b
    triton_stub.Config = lambda *a, **kw: None
    tl_stub = types.ModuleType("triton.language")
    tl_stub.constexpr = int
    tl_stub.tensor = object
    sys.modules["triton"] = triton_stub
    sys.modules["triton.language"] = tl_stub
try:
    import fvcore  # noqa: F401
except ImportError:
    fv_stub = types.ModuleType("fvcore")
    fv_nn = types.ModuleType("fvcore.nn")
    fv_nn.FlopCountAnalysis = object
    fv_nn.flop_count_str = lambda *a, **kw: ""
    fv_nn.flop_count = lambda *a, **kw: ({}, {})
    fv_nn.parameter_count = lambda *a, **kw: {}
    sys.modules["fvcore"] = fv_stub
    sys.modules["fvcore.nn"] = fv_nn

import models.vmamba_cxr as vmx
import models.stitch_cxr as stx
from models.ms_csg_mamba import MSCSGMambaCXR, SymmetricLabelGraph
from models.freq_dual_mamba import FreqDualMambaCXR, HaarDWT2D
from models.conv_ncssd_mamba import ConvV2NCSSDMambaCXR
from models.anato_graph_mamba import AnatoGraphMambaCXR
from training.optimizer import parameter_groups

# Force pure-PyTorch VMamba selective scan on CPU
vmx.vm.WITH_TRITON = False
vmx.vm.WITH_SELECTIVESCAN_MAMBA = False

NUM_CLASSES = 14
TEST_SIZE = 128


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def check_all_grads(model, name, size = TEST_SIZE):
    torch.use_deterministic_algorithms(True)
    model.train()
    x = torch.randn(2, 3, size, size)
    logits = model(x)
    assert logits.shape == (2, NUM_CLASSES), f"{name}: bad logits shape {logits.shape}"
    assert torch.isfinite(logits).all(), f"{name}: non-finite logits"
    loss = nn.BCEWithLogitsLoss()(logits, torch.rand(2, NUM_CLASSES))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
    nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nonfinite, f"{name}: non-finite gradients in {nonfinite[:5]}"
    assert not missing, f"{name}: zero/None gradients in {missing[:8]} (total {len(missing)})"


def test_arch1_ms_csg_mamba():
    torch.manual_seed(0)
    model = MSCSGMambaCXR(NUM_CLASSES, pretrained = False)
    check_all_grads(model, "MS-CSG-Mamba full")

    model.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 128, 128)
        f1, f2, f3, f4 = model.forward_stages(x)
        assert f1.shape == (1, 96, 32, 32)
        assert f2.shape == (1, 192, 16, 16)
        assert f3.shape == (1, 384, 8, 8)
        assert f4.shape == (1, 768, 4, 4)
        pi = model.sac_head.scale_weights()
        assert pi.shape == (NUM_CLASSES,) and (0.2 < pi.mean().item() < 0.4)

    ridge_path = stx.stitch_path("c", "m", 1)
    if ridge_path.is_file():
        model.stitch.load_ridge(ridge_path)
        with torch.no_grad():
            feat = torch.randn(1, 192, 16, 16)
            y_core = model.stitch.core(feat)
            y_full = model.stitch(feat) + model.stitch_bridge(feat)
            cos = nn.functional.cosine_similarity(y_core.flatten(), y_full.flatten(), dim = 0).item()
            assert cos > 0.999, f"Step-0 CP-Stitch drifted from ridge core: cos={cos}"

    for cfg_name, kw in [
        ("no_cp_stitch", {"use_cp_stitch": False}),
        ("no_fpn", {"use_m2c_fpn": False}),
        ("no_label_graph", {"use_label_graph": False}),
        ("fpn_gap_only", {"use_sac_head": False, "use_m2c_fpn": True}),
        ("ccmm_equiv", {"use_cp_stitch": False, "use_m2c_fpn": False, "use_sac_head": False}),
    ]:
        m = MSCSGMambaCXR(NUM_CLASSES, pretrained = False, **kw).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 64, 64))
            assert y.shape == (1, NUM_CLASSES) and torch.isfinite(y).all(), f"Ablation {cfg_name} failed"


def test_arch1_same_head_controls():
    # Kiểm tra: hai đối chứng cùng FPN + đầu đọc (VMamba-T và ConvNeXt-T đủ 4 stage) đúng hình dạng, đủ gradient, đúng khối LR backbone
    torch.manual_seed(0)
    for layout, pretrained_modules in (("mmmm", ("mamba",)), ("cccc", ("cnn",))):
        model = MSCSGMambaCXR(NUM_CLASSES, layout = layout, use_cp_stitch = False, pretrained = False)
        check_all_grads(model, f"same-head control {layout}")
        assert model.PRETRAINED_MODULES == pretrained_modules, f"{layout}: PRETRAINED_MODULES = {model.PRETRAINED_MODULES}"
        model.eval()
        with torch.no_grad():
            f1, f2, f3, f4 = model.forward_stages(torch.randn(1, 3, 128, 128))
        assert (f1.shape, f2.shape, f3.shape, f4.shape) == ((1, 96, 32, 32), (1, 192, 16, 16), (1, 384, 8, 8), (1, 768, 4, 4)), layout

    # Kiểm tra: CP-Stitch cần ranh giới CNN --> Mamba, layout khác phải báo lỗi
    for layout in ("mmmm", "cccc"):
        try:
            MSCSGMambaCXR(NUM_CLASSES, layout = layout, pretrained = False)
        except ValueError:
            continue
        raise AssertionError(f"layout {layout} with use_cp_stitch = True must raise ValueError")

    # Kiểm tra: tắt FPN + đầu đọc thì trùng mô hình gốc cùng trọng số (VMamba-T vm_ras, ConvNeXt-T của dự án)
    import models.convnext_tiny as cxt
    x = torch.randn(1, 3, 64, 64)
    vm_ref = vmx.VMambaCXR(NUM_CLASSES, mixer = "vm_ras", pretrained = False).eval()
    vm_gap = MSCSGMambaCXR(NUM_CLASSES, layout = "mmmm", use_cp_stitch = False, use_m2c_fpn = False, use_sac_head = False, pretrained = False).eval()
    vm_gap.mamba.load_state_dict(vm_ref.backbone.state_dict())
    vm_gap.classifier_gap.load_state_dict(vm_ref.classifier.state_dict())
    cx_ref = cxt.ConvNeXtTinyBaseline(NUM_CLASSES, pretrained = False).eval()
    cx_gap = MSCSGMambaCXR(NUM_CLASSES, layout = "cccc", use_cp_stitch = False, use_m2c_fpn = False, use_sac_head = False, pretrained = False).eval()
    cx_gap.cnn.load_state_dict(cx_ref.cnn.state_dict())
    cx_gap.classifier_gap.load_state_dict(cx_ref.classifier.state_dict())
    with torch.no_grad():
        for name, ours, ref in (("mmmm", vm_gap, vm_ref), ("cccc", cx_gap, cx_ref)):
            gap = (ours(x) - ref(x)).abs().max().item()
            assert gap < 1e-5, f"{name} without FPN / SAC head differs from its base model by {gap}"

    # Kiểm tra: cầu ngữ cảnh của CP-Stitch học ở LR lớp mới, lõi ridge ở LR backbone
    model = MSCSGMambaCXR(NUM_CLASSES, pretrained = False)
    groups = parameter_groups(model, nn.BCEWithLogitsLoss(), 1e-4, 20.0, no_weight_decay_1d = True)
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert all(abs(lr_of[id(p)] - 2e-3) < 1e-12 for p in model.stitch_bridge.parameters()), "stitch_bridge must use the new-module LR"
    assert all(abs(lr_of[id(p)] - 1e-4) < 1e-12 for p in model.stitch.parameters()), "ridge stitch core must use the backbone LR"


def test_label_graph_permutation_equivariance():
    torch.manual_seed(7)
    lg = SymmetricLabelGraph(dim = 64, heads = 4, dropout = 0.0).eval()
    x = torch.randn(2, NUM_CLASSES, 64)
    perm = torch.randperm(NUM_CLASSES)
    with torch.no_grad():
        y1 = lg(x)[:, perm, :]
        y2 = lg(x[:, perm, :])
        diff = (y1 - y2).abs().max().item()
        assert diff < 1e-5, f"Label graph is NOT permutation equivariant! max diff={diff}"


def test_arch2_freq_dual_mamba():
    dwt = HaarDWT2D()
    img = torch.randn(2, 3, 64, 64)
    ll, hf = dwt(img)
    assert ll.shape == (2, 3, 32, 32) and hf.shape == (2, 9, 32, 32)
    e_in = img.pow(2).sum().item()
    e_out = ll.pow(2).sum().item() + hf.pow(2).sum().item()
    assert abs(e_in - e_out) / e_in < 1e-5, f"Haar DWT energy mismatch: {e_in} vs {e_out}"

    torch.manual_seed(1)
    model = FreqDualMambaCXR(NUM_CLASSES, pretrained = False)
    check_all_grads(model, "FreqDual-Mamba full")

    for cfg_name, kw in [
        ("no_dwt", {"use_dwt": False}),
        ("no_bidir_gate", {"use_bidir_gate": False}),
        ("no_hf_stream", {"use_hf_stream": False}),
    ]:
        m = FreqDualMambaCXR(NUM_CLASSES, pretrained = False, **kw).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 64, 64))
            assert y.shape == (1, NUM_CLASSES) and torch.isfinite(y).all(), f"Ablation {cfg_name} failed"


def test_arch3_conv_ncssd_mamba():
    torch.manual_seed(2)
    model = ConvV2NCSSDMambaCXR(NUM_CLASSES, pretrained = False)
    check_all_grads(model, "ConvV2-NCSSD-Mamba full")

    model.eval()
    with torch.no_grad():
        for sz in (64, 128, 192):
            y = model(torch.randn(1, 3, sz, sz))
            assert y.shape == (1, NUM_CLASSES) and torch.isfinite(y).all(), f"Failed at size {sz}"

    for cfg_name, kw in [
        ("cnn_only", {"use_ncssd": False, "use_multiscale_head": False}),
        ("ncssd_gap_only", {"use_ncssd": True, "use_multiscale_head": False}),
    ]:
        m = ConvV2NCSSDMambaCXR(NUM_CLASSES, pretrained = False, **kw).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 64, 64))
            assert y.shape == (1, NUM_CLASSES) and torch.isfinite(y).all(), f"Ablation {cfg_name} failed"


def test_arch4_anato_graph_mamba():
    torch.manual_seed(3)
    model = AnatoGraphMambaCXR(NUM_CLASSES, pretrained = False)
    check_all_grads(model, "AnatoGraph-Mamba full")

    for cfg_name, kw in [
        ("no_contralateral", {"use_contralateral": False}),
        ("no_spatial_prior", {"use_spatial_prior": False}),
    ]:
        m = AnatoGraphMambaCXR(NUM_CLASSES, pretrained = False, **kw).eval()
        with torch.no_grad():
            y = m(torch.randn(1, 3, 64, 64))
            assert y.shape == (1, NUM_CLASSES) and torch.isfinite(y).all(), f"Ablation {cfg_name} failed"


def test_numerical_stability_bf16_and_determinism():
    for cls, name in [
        (MSCSGMambaCXR, "MS-CSG-Mamba"),
        (FreqDualMambaCXR, "FreqDual-Mamba"),
        (ConvV2NCSSDMambaCXR, "ConvV2-NCSSD-Mamba"),
        (AnatoGraphMambaCXR, "AnatoGraph-Mamba"),
    ]:
        torch.manual_seed(42)
        m = cls(NUM_CLASSES, pretrained = False).eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            y1 = m(x)
            y2 = m(x)
            assert torch.equal(y1, y2), f"{name}: non-deterministic forward!"
            with torch.autocast(device_type = "cpu", dtype = torch.bfloat16):
                y_bf = m(x)
            assert torch.isfinite(y_bf).all(), f"{name}: non-finite BF16 output!"
            y_hi = m(x * 10.0)
            y_lo = m(x * 1e-3)
            assert torch.isfinite(y_hi).all() and torch.isfinite(y_lo).all(), f"{name}: failed extreme scale test!"


def test_optimizer_parameter_groups_and_profile_512():
    print("\n=== MODEL SPECIFICATION & 512x512 FLOPs / PARAMETER PROFILE ===")
    print(f"{'Architecture':26s} | {'Params(M)':9s} | {'New(M)':7s} | {'GFLOPs@512':10s} | {'SSM_GFLOP':9s} | {'Est.VRAM_B8(GB)':15s}")
    specs = [
        ("ccmm (ref)", stx.StitchCXR(NUM_CLASSES, layout = "ccmm", pretrained = False)),
        ("MS-CSG-Mamba (Arch 1)", MSCSGMambaCXR(NUM_CLASSES, pretrained = False)),
        ("FreqDual-Mamba (Arch 2)", FreqDualMambaCXR(NUM_CLASSES, pretrained = False)),
        ("ConvV2-NCSSD (Arch 3)", ConvV2NCSSDMambaCXR(NUM_CLASSES, pretrained = False)),
        ("AnatoGraph-Mamba (Arch 4)", AnatoGraphMambaCXR(NUM_CLASSES, pretrained = False)),
    ]
    x512 = torch.randn(1, 3, 512, 512)
    x128 = torch.randn(1, 3, 128, 128)
    x256 = torch.randn(1, 3, 256, 256)
    for name, model in specs:
        model.eval()
        groups = parameter_groups(model, nn.BCEWithLogitsLoss(), 1e-4, 40.0, no_weight_decay_1d = True)
        total_grouped = sum(p.numel() for g in groups for p in g["params"])
        total_p, _ = count_params(model)
        assert total_grouped == total_p, f"{name}: param group count mismatch {total_grouped} vs {total_p}"
        new_p = sum(p.numel() for g in groups if g["lr"] > 2e-4 for p in g["params"])

        if "ConvV2" in name:
            with FlopCounterMode(display = False) as fc:
                _ = model(x512)
            counted = fc.get_total_flops()
            uncounted = model.uncounted_flops(512, 512)
            total_flops = counted + uncounted
        else:
            with FlopCounterMode(display = False) as fc1:
                _ = model(x128)
            f128 = fc1.get_total_flops()
            with FlopCounterMode(display = False) as fc2:
                _ = model(x256)
            f256 = fc2.get_total_flops()
            s128 = (f256 - f128) / 3.0
            c0 = f128 - s128
            counted = 16.0 * s128 + c0
            uncounted = model.uncounted_flops(512, 512)
            total_flops = counted + uncounted

        # Calibrated analytical VRAM estimate at 512px, batch 8, BF16 AMP, fused AdamW (anchor: ccmm = 3.89 GB measured)
        param_gb = (total_p * 18.0) / (1024 ** 3)
        est_act_gb = 3.39 * (total_flops / 50.92e9)
        est_vram = param_gb + est_act_gb
        print(f"{name:26s} | {total_p/1e6:9.2f} | {new_p/1e6:7.2f} | {total_flops/1e9:10.2f} | {uncounted/1e9:9.3f} | ~{est_vram:.2f} GB", flush = True)


if __name__ == "__main__":
    tests = [(n, fn) for n, fn in list(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}", flush = True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[FAIL] {name}", flush = True)
    print(f"\nSummary: {len(tests) - len(failed)}/{len(tests)} passed" + (f" (failed: {failed})" if failed else ""))
    sys.exit(1 if failed else 0)
