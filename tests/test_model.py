# AI-assisted (Claude): tests of the networks, the loss and a tiny end-to-end training run.
import json

import numpy as np
import pytest
import torch

from transit_hunter.losses import LossConfig, compute_loss
from transit_hunter.metrics import ece, fit_temperature
from transit_hunter.model import AstroNetCNN, TransitUNet, build_model, render
from transit_hunter.train import run

CAD = 10 / 1440


def fake_batch(B=6, T=1024):
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(B, 2, T)), dtype=torch.float32)
    x[:, 1] = 1.0
    y = torch.tensor([1.0, 0.0] * (B // 2))
    mask = torch.zeros(B, T)
    params = torch.zeros(B, 7)
    for i in range(0, B, 2):
        mask[i, 500:540] = 1
        params[i] = torch.tensor([3e-3, 40 * CAD, 520 / 1023, 0.055, 0.3, 10.0, 2.0])
    return dict(x=x, y=y, mask=mask, params=params, snr=torch.full((B,), 10.0), sigma=torch.full((B,), 1e-3),
                flare=torch.zeros(B))


def test_unet_outputs_and_loss_backward():
    m = TransitUNet()
    b = fake_batch()
    out = m(b["x"])
    assert out["seg"].shape == (6, 1024) and out["window"].shape == (6,)
    assert set(out["phys"]) == {"rp", "b", "dur", "t0"}
    loss, parts = compute_loss(out, b, LossConfig(), CAD)
    assert {"window", "seg_bce", "dice", "recon", "param"} <= set(parts)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_ablation_switches():
    b = fake_batch()
    out = TransitUNet()(b["x"])
    _, parts = compute_loss(out, b, LossConfig(lambda_phys=0.0), CAD)
    assert "recon" not in parts and "param" not in parts
    _, parts = compute_loss(out, b, LossConfig(use_recon=False), CAD)
    assert "recon" not in parts and "param" in parts
    m = build_model("unet", physics=False)
    assert m(b["x"])["phys"] is None


def _grads_from_phys_loss(**model_kw):
    torch.manual_seed(0)
    m = build_model("unet", **model_kw)
    b = fake_batch()
    out = m(b["x"])
    # physics loss alone: compute_loss always adds the window BCE, so remove it again
    total, _ = compute_loss(out, b, LossConfig(seg_weight=0.0), CAD)
    window_only, _ = compute_loss(out, b, LossConfig(seg_weight=0.0, lambda_phys=0.0), CAD)
    (total - window_only).backward()
    trunk = [p for n, p in m.named_parameters() if not n.startswith("phys_head")]
    return m, any(p.grad is not None and p.grad.abs().sum() > 0 for p in trunk)


def test_detach_switches():
    # default: physics loss reaches the shared trunk; detach_locator still lets it in through the features
    assert _grads_from_phys_loss()[1]
    assert _grads_from_phys_loss(detach_locator=True)[1]
    # detach_trunk: physics loss trains only the physics head
    m, trunk_touched = _grads_from_phys_loss(detach_trunk=True)
    assert not trunk_touched
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.phys_head.parameters())


def test_astronet_baseline():
    m = AstroNetCNN()
    out = m(torch.randn(3, 2, 1024))
    assert out["window"].shape == (3,) and out["seg"] is None


def test_render_depth_in_sigma_units():
    phys = dict(rp=torch.tensor([0.1]), b=torch.tensor([0.0]), dur=torch.tensor([0.2]), t0=torch.tensor([0.5]))
    xhat = render(phys, torch.tensor([1e-3]), 1024, CAD)
    # central depth = rp^2 / (1 - u1/3 - u2/6) = 1e-2 / 0.825 = 12.1 sigma with the fixed limb darkening
    assert -12.4 < xhat.min() < -11.8
    assert abs(int(xhat.argmin()) - 511) < 3 and xhat[0, :100].abs().max() < 1e-6


def test_temperature_and_ece():
    rng = np.random.default_rng(1)
    y = rng.random(4000) < 0.5
    logit = np.where(y, 1.0, -1.0) * 4 + rng.normal(0, 4, y.size)   # overconfident logits
    t = fit_temperature(logit, y)
    assert t > 1.5
    p_raw, p_cal = 1 / (1 + np.exp(-logit)), 1 / (1 + np.exp(-logit / t))
    assert ece(p_cal, y) < ece(p_raw, y)


def test_training_smoke(lc_files, tmp_path):
    conf = dict(epochs=1, epoch_windows=32, val_windows=32, batch_size=8, num_workers=0, amp=False,
                model_kw=dict(widths=(8, 8, 16, 16, 16), n_layers=1))
    m = run(conf, lc_dir=lc_files[0].parent, catalog_dir=tmp_path / "none", out_dir=tmp_path / "out", log=lambda s: None)
    assert (tmp_path / "out" / "model.pt").exists()
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["epochs_run"] == 1 and "test" in saved and np.isfinite(m["temperature"])


def test_unet_without_transformer_runs_and_trains():
    # AI-assisted (Claude), 15 Dec: n_layers = 0 is the "plain U-Net" of the transformer ablation
    import torch
    from transit_hunter.model import build_model, n_params
    m = build_model("unet", detach_locator=True, n_layers=0)
    assert n_params(m) < n_params(build_model("unet", detach_locator=True))
    out = m(torch.randn(2, 2, 1024))
    (out["seg"].mean() + out["window"].mean()).backward()
    assert out["seg"].shape == (2, 1024) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_astronet_start_keeps_the_signal():
    # AI-assisted (Claude), 16 Dec: with PyTorch's standard starting weights all windows give the same output
    # (why the small-scale training stays at a coin toss); He weights or batch normalization keep them apart.
    x = torch.ones(64, 2, 1024)
    x[:, 0] = torch.randn(64, 1024, generator=torch.Generator().manual_seed(0))

    def spread(**kw):
        torch.manual_seed(0)
        m = build_model("astronet", **kw).eval() if not kw.get("norm") else build_model("astronet", **kw)
        for d in m.modules():
            if isinstance(d, torch.nn.Dropout):
                d.p = 0.0
        with torch.no_grad():
            return m(x)["window"].std().item()

    assert spread() < 1e-3
    assert spread(init="he") > 100 * spread()
    assert spread(norm=True) > 10 * spread()


def test_astronet_default_still_loads_old_checkpoints():
    # AI-assisted (Claude), 16 Dec: the new switches must not rename the layers of the trained baselines
    keys = list(build_model("astronet").state_dict())
    assert keys == list(build_model("astronet", init="he").state_dict())
    assert keys[0] == "conv.0.weight" and len(keys) == 28
    with pytest.raises(ValueError):
        build_model("astronet", init="magic")


# AI-assisted (Claude), 17 Dec: the physics head's depth in units of the noise
def test_old_physics_head_cannot_see_the_noise_level():
    torch.manual_seed(0)
    m, x = build_model("unet", detach_locator=True).eval(), fake_batch()["x"]
    a, b = m(x, torch.full((6,), 1e-3)), m(x, torch.full((6,), 1e-2))
    assert torch.equal(a["phys"]["rp"], b["phys"]["rp"]) and torch.equal(a["phys"]["rp"], m(x)["phys"]["rp"])


def test_depth_in_noise_scales_the_planet_with_the_noise_and_leaves_detection_alone():
    torch.manual_seed(0)
    old = build_model("unet", detach_locator=True).eval()
    new = build_model("unet", detach_locator=True, depth_in_noise=True).eval()
    new.load_state_dict(old.state_dict())                          # same weights fit both
    x = fake_batch()["x"]
    a, b, none = new(x, torch.full((6,), 1e-3)), new(x, torch.full((6,), 4e-3)), new(x)
    assert torch.allclose(b["phys"]["rp"], 2 * a["phys"]["rp"])    # 4x the noise, same picture: 4x the depth, 2x the radius
    assert torch.isnan(none["phys"]["rp"]).all() and torch.isfinite(none["phys"]["dur"]).all()
    for k in ("window", "seg"):
        assert torch.equal(old(x)[k], a[k])
    assert torch.equal(old(x)["phys"]["dur"], a["phys"]["dur"])


def test_depth_in_noise_trains():
    m, b = build_model("unet", detach_locator=True, depth_in_noise=True), fake_batch()
    loss, parts = compute_loss(m(b["x"], b["sigma"]), b, LossConfig(), CAD)
    assert {"recon", "param"} <= set(parts) and torch.isfinite(loss)
    loss.backward()
    assert m.phys_head[-1].weight.grad[0].abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
