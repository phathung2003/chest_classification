# Kiểm thử ConvNeXt-VMamba TSR CXR (models/stitch_tsr.py): giữ mọi token thì trùng ccmm, phép quét trên tập con trùng phép quét đầy đủ khi Δ của token
# không chọn bằng 0, gradient của các phép lấy / đặt / hoán vị token, cách chọn token, gradient và nhóm LR, sao chép sâu (EMA), FLOPs quét, từ chối cấu hình sai.
# Không cần GPU (selective scan bản PyTorch của VMamba). WSL2: conda activate mamba-t29 && CUDA_VISIBLE_DEVICES= python tests/test_stitch_tsr.py
# Có GPU thì chạy thêm test_gpu_*: một bước huấn luyện BF16 ở chế độ tất định (launcher chạy bước này trước khi huấn luyện)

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
import copy
import traceback

import torch

import models.clis_mamba as clis
import models.stitch_cxr as stx
import models.stitch_tsr as tsr
import models.vmamba_cxr as vmx

SIZE = 128                                                                  # Ảnh 128 px: CNN stage 2 16 x 16; stage 3 8 x 8 (64 token); stage 4 4 x 4
vmx.vm.WITH_SELECTIVESCAN_MAMBA = False                                     # Selective scan bản PyTorch của VMamba trên CPU


def make(seed = 0, **kwargs):
    torch.manual_seed(seed)
    return tsr.SelectiveStitchCXR(3, pretrained = False, **kwargs)


def make_base(seed = 0):
    torch.manual_seed(seed)
    return stx.StitchCXR(3, layout = "ccmm", pretrained = False)


# Router ngẫu nhiên (khác 0) để cách chọn khác tiên nghiệm và cổng khác 1
def randomize_router(model, scale = 0.05, seed = 7):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.router.weight.copy_(torch.randn(model.router.weight.shape, generator = generator) * scale)
        model.router.bias.copy_(torch.randn(model.router.bias.shape, generator = generator) * scale)


# Số tham số = ccmm + 385 (routed: conv 1 x 1 384 --> 1) hoặc ccmm (prior, grid); router khởi tạo 0; tên mô hình
def test_parameters_and_names():
    base = clis.count_parameters(make_base())
    assert clis.count_parameters(make(keep_ratio = 0.5, selection = "routed")) == base + 384 + 1
    assert clis.count_parameters(make(keep_ratio = 0.5, selection = "prior")) == base
    assert clis.count_parameters(make(keep_ratio = 0.5, selection = "grid")) == base
    assert all(float(p.detach().abs().sum()) == 0 for p in make().router.parameters())
    assert tsr.model_name("tsr50", 512) == "ConvNeXt-VMamba CXR ccmm tsr50 512px"
    assert tsr.VARIANTS["tsr50"] == (0.5, "routed") and tsr.VARIANTS["grid50"] == (0.5, "grid")


# Giữ mọi token (ρ = 1): trùng ccmm cùng trọng số, cả khi router khác 0 (thứ tự token không đổi tập; cổng chỉ nhân phần cập nhật nên phải bằng 0 lúc router 0)
def test_matches_ccmm_when_keeping_all_tokens():
    x = torch.randn(2, 3, SIZE, SIZE)
    base = make_base(seed = 2).eval()
    for selection in ("routed", "prior"):
        model = make(seed = 1, keep_ratio = 1.0, selection = selection).eval()
        base.load_state_dict({name: value for name, value in model.state_dict().items() if not name.startswith("router.")}, strict = True)
        with torch.no_grad():
            out = model(x)
            assert out.shape == (2, 3)
            assert torch.allclose(out, base(x), atol = 1e-5), selection


# Phép quét trên K token (sparse_route_outputs) trùng phép quét đầy đủ của VMamba khi dt trước softplus của token không chọn là -1e4
# (Δ = 0: token đó không ghi vào trạng thái và không làm suy giảm trạng thái), lấy đầu ra tại token được chọn. Tham chiếu độc lập với mã hoán vị của TSR
def test_sparse_scan_matches_masked_full_scan():
    model = make(seed = 1).eval()
    op = model.mamba.layers[tsr.SPARSE_STAGE].blocks[0].op
    b, d, h, w = 2, op.d_inner, 8, 8
    k, n, r, length = op.k_group, op.d_state, op.dt_rank, h * w
    generator = torch.Generator().manual_seed(3)
    u = torch.randn(b, d, h, w, generator = generator)
    keep = 23
    index = torch.stack([torch.randperm(length, generator = generator)[:keep] for _ in range(b)]).sort(dim = 1).values

    with torch.no_grad():
        # TSR
        order_full, route_inverse, _, _ = vmx.route_orders(op, h, w, u.device)
        order = route_inverse[:, index].permute(1, 0, 2).argsort(dim = -1)
        sparse = tsr.sparse_route_outputs(op, torch.gather(u.flatten(2), 2, index[:, None].expand(b, d, keep)), order, order.argsort(dim = -1))

        # Tham chiếu: chuỗi đầy đủ theo từng tuyến, dt của token không chọn = -1e4
        kept = torch.zeros(b, length, dtype = torch.bool)
        kept[torch.arange(b)[:, None], index] = True
        xs = clis.RoutePermute.apply(u.flatten(2)[:, None].expand(b, k, d, length), order_full, route_inverse)
        dts, Bs, Cs = torch.split(op.x_proj(xs.reshape(b, -1, length)).view(b, k, -1, length), [r, n, n], dim = 2)
        dts = op.dt_projs(dts.contiguous().view(b, -1, length)).view(b, k, d, length)
        dts = torch.where(kept[:, order_full][:, :, None, :], dts, torch.full_like(dts, -1e4))
        ys = vmx.vm.selective_scan_fn(xs.reshape(b, -1, length), dts.reshape(b, -1, length), -op.A_logs.float().exp(), Bs.contiguous(), Cs.contiguous(),
                                      op.Ds.float(), op.dt_projs_bias.view(-1).float(), True, True, backend = "torch")
        full = clis.RoutePermute.apply(ys.view(b, k, d, length), route_inverse, order_full)          # (b, k, d, L) theo thứ tự raster
        reference = torch.gather(full, 3, index[:, None, None, :].expand(b, k, d, keep))
    assert sparse.shape == (b, k, d, keep)
    assert torch.allclose(sparse, reference, atol = 1e-5), (sparse - reference).abs().max()


# Gradient của TakeTokens / PutTokens / PermuteTokens (backward tự viết bằng gather) đúng theo gradcheck (float64)
def test_token_ops_gradients():
    generator = torch.Generator().manual_seed(5)
    b, c, length, keep = 2, 3, 10, 4
    index = torch.stack([torch.randperm(length, generator = generator)[:keep] for _ in range(b)]).sort(dim = 1).values
    cells = torch.arange(length)[None].expand(b, -1).contiguous()
    slot = torch.searchsorted(index, cells).clamp(max = keep - 1)
    kept = (torch.gather(index, 1, slot) == cells).unsqueeze(1)
    chosen = (index, slot, kept)
    base = torch.randn(b, c, length, dtype = torch.float64, requires_grad = True)
    source = torch.randn(b, c, keep, dtype = torch.float64, requires_grad = True)
    assert torch.autograd.gradcheck(lambda x: tsr.TakeTokens.apply(x, *chosen), (base,))
    assert torch.autograd.gradcheck(lambda x, y: tsr.PutTokens.apply(x, y, *chosen), (base, source))
    order = torch.stack([torch.stack([torch.randperm(keep, generator = generator) for _ in range(2)]) for _ in range(b)])      # (b, k = 2, K)
    routes = torch.randn(b, 2, c, keep, dtype = torch.float64, requires_grad = True)
    assert torch.autograd.gradcheck(lambda x: tsr.PermuteTokens.apply(x, order, order.argsort(dim = -1)), (routes,))
    with torch.no_grad():
        placed = tsr.PutTokens.apply(base, source, *chosen)
        assert torch.equal(tsr.TakeTokens.apply(placed, *chosen), source)
        others = ~kept[:, 0]
        assert int(kept.sum()) == b * keep and torch.equal(placed.permute(0, 2, 1)[others], base.permute(0, 2, 1)[others])


# Cách chọn: bàn cờ (K = L / 2, i + j chẵn); tiên nghiệm (cùng tập mọi ảnh, gần tâm nhất); routed lúc khởi tạo chọn đúng tập của tiên nghiệm, router khác 0
# thì tập khác giữa các ảnh; index tăng dần, inverse khớp index
def test_selection():
    x = torch.randn(2, 384, 8, 8)
    guide = torch.randn(2, 192, 16, 16)
    grid, _, _, _ = make(selection = "grid").select(x, guide)
    assert grid.shape == (2, 32) and all(int(cell) // 8 % 2 == int(cell) % 8 % 2 for cell in grid[0])
    prior_model = make(keep_ratio = 0.25, selection = "prior")
    prior, slot, kept, logit = prior_model.select(x, guide)
    assert logit is None and prior.shape == (2, 16) and torch.equal(prior[0], prior[1])
    assert torch.equal(prior[0], torch.tensor([18, 19, 20, 21, 26, 27, 28, 29, 34, 35, 36, 37, 42, 43, 44, 45]))     # 4 x 4 ô trung tâm của lưới 8 x 8
    assert torch.equal(slot[0, prior[0]], torch.arange(16)) and torch.equal(kept[0, 0].nonzero().flatten(), prior[0])
    routed = make(keep_ratio = 0.25, selection = "routed")
    index, _, _, logit = routed.select(x, guide)
    assert torch.equal(index, prior) and float(logit.detach().abs().max()) == 0
    randomize_router(routed, scale = 1.0)
    index, slot, kept, logit = routed.select(x, guide)
    assert not torch.equal(index[0], index[1]) and bool((index.diff(dim = 1) > 0).all())
    assert torch.equal(slot.gather(1, index), torch.arange(16).expand(2, 16)) and int(kept.sum()) == 32


# Mọi tham số nhận gradient (router qua cổng); nhóm LR; sao chép sâu sau forward / backward (EMA); từ chối cấu hình sai và mã khác bản đã ghim
def test_gradients_groups_and_checks():
    x = torch.randn(2, 3, SIZE, SIZE)
    for selection in ("routed", "prior", "grid"):
        model = make(keep_ratio = 0.5, selection = selection).train()
        if selection == "routed":
            randomize_router(model)
        model(x).sum().backward()
        missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or parameter.grad.abs().sum() == 0]
        assert not missing, f"{selection}: tham số không nhận gradient: {missing[:5]}"
        copy.deepcopy(model)
        backbone = {id(p) for name in model.PRETRAINED_MODULES for p in getattr(model, name).parameters()}
        assert {id(p) for p in model.parameters()} - backbone == {id(p) for p in model.classifier.parameters()}
    for kwargs, error in (({"grad_checkpoint": True}, ValueError), ({"selection": "grid", "keep_ratio": 0.25}, ValueError), ({"keep_ratio": 0.0}, ValueError),
                          ({"selection": "random"}, ValueError), ({"pinned_sha256": {tsr.STITCH_SOURCE.name: "0" * 64}}, RuntimeError)):
        try:
            make(**kwargs)
        except error:
            continue
        raise AssertionError(f"Phải từ chối {kwargs}")


# FLOPs quét: stage 3 của tsr50 / grid50 bằng một nửa, tsr25 bằng một phần tư của ccmm (stage 4 đầy đủ); ở 512 px giữ 512 / 256 token
def test_uncounted_flops():
    base = make_base()
    for variant, (ratio, selection) in tsr.VARIANTS.items():
        model = make(keep_ratio = ratio, selection = selection)
        stage3 = sum(9 * 1024 * block.op.k_group * block.op.d_inner * block.op.d_state for block in base.mamba.layers[2].blocks)
        assert base.uncounted_flops(512, 512) - model.uncounted_flops(512, 512) == round(stage3 * (1 - ratio)), variant
        assert model.keep_tokens(1024) == round(1024 * ratio), variant


# GPU: một bước huấn luyện BF16 ở chế độ tất định (kernel selective scan của mamba-ssm) cho cả ba cách chọn; bỏ qua khi không có CUDA
def test_gpu_training_step():
    if not torch.cuda.is_available():
        print("    (bỏ qua: không có CUDA)")
        return
    vmx.vm.WITH_SELECTIVESCAN_MAMBA = True
    torch.use_deterministic_algorithms(True)
    try:
        for selection in ("routed", "prior", "grid"):
            model = make(keep_ratio = 0.5, selection = selection).cuda().train()
            if selection == "routed":
                randomize_router(model)
            x = torch.randn(2, 3, 256, 256, device = "cuda")
            with torch.autocast("cuda", dtype = torch.bfloat16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).float(), torch.ones(2, 3, device = "cuda"))
            loss.backward()
            assert torch.isfinite(loss)
            bad = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
            assert not bad, f"{selection}: gradient thiếu hoặc không hữu hạn: {bad[:5]}"
            del model
    finally:
        torch.use_deterministic_algorithms(False)
        vmx.vm.WITH_SELECTIVESCAN_MAMBA = False


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_")]
    failed = []
    for name, test in tests:
        try:
            test()
            print(f"[ĐẠT] {name}", flush = True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[LỖI] {name}", flush = True)
    print(f"\n{len(failed)} lỗi trên {len(tests)} kiểm thử" + (f": {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
