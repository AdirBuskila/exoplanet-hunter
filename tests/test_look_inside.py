# AI-assisted (Claude): the step-by-step view of the network must show what the network really does.
import numpy as np
import pytest
import torch

from transit_hunter.look_inside import attention, encoder_maps, far_share, plot_steps, stages
from transit_hunter.model import ModelConfig, TransitUNet, n_params


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return TransitUNet(ModelConfig(detach_locator=True)).eval()


def test_stage_shapes_and_parameters(net):
    s = stages(net, torch.randn(2, 2, 1024))
    shape = {name: sh for name, sh, _ in s}
    assert shape["encoder start"] == (32, 1024) and shape["encoder step 4"] == (128, 64)
    assert shape["transformer"] == (64, 128) and shape["decoder step 4"] == (32, 1024)
    assert shape["output: transit at each point"] == (1, 1024)
    rest = net.pos.numel() + n_params(net.tok_norm)            # the only parts that are not a stage of their own
    assert sum(p for *_, p in s) + rest == n_params(net)
    assert not net.seg_head._forward_hooks                     # the hooks are gone


def test_attention_repeats_the_real_transformer(net):
    x = torch.randn(3, 2, 1024)
    w, h = attention(net, x)
    with torch.no_grad():
        real = net.transformer(encoder_maps(net, x)[-1].transpose(1, 2) + net.pos)
    assert torch.allclose(h, real, atol=1e-4)
    assert w.shape == (3, 4, 64, 64) and torch.allclose(w.sum(-1), torch.ones(3, 4, 64), atol=1e-4)


def test_attention_needs_eval_mode():
    with pytest.raises(ValueError):
        attention(TransitUNet(ModelConfig()).train(), torch.randn(1, 2, 1024))


def test_far_share():
    even = np.full((2, 1, 64, 64), 1 / 64)
    got, base = far_share(even, np.array([512, 8]), 1024, 6, 12)
    assert np.allclose(got[:, 0], base)
    here = np.zeros((1, 1, 64, 64))
    here[0, 0, 32, 32] = 1                                     # the dip token looks only at itself
    assert far_share(here, np.array([520]), 1024, 6, 12)[0][0, 0] == 0
    here[0, 0, 32] = np.eye(64)[0]                             # ... only at the start of the window
    assert far_share(here, np.array([520]), 1024, 6, 12)[0][0, 0] == 1


def test_explained_numbers_match_the_network_and_the_results_file(net):
    """docs/MODEL_EXPLAINED.md: layer sizes from the code, attention shares from the committed results."""
    import json

    from conftest import REPO
    doc = REPO / "docs" / "MODEL_EXPLAINED.md"
    if not doc.exists():
        pytest.skip("docs/ is not shipped here")
    text = doc.read_text(encoding="utf-8")
    p = {name: n for name, _, n in stages(net, torch.randn(1, 2, 1024))}
    for part in ("encoder step", "decoder step", "transformer", "output: physics head", "output: transit in the window"):
        assert f"{sum(v for k, v in p.items() if k.startswith(part)):,}" in text
    assert f"{n_params(net):,}" in text
    res = json.loads((REPO / "results" / "look_inside_2026-12-17.json").read_text())
    for name in ("clear dips", "empty windows"):
        for share in res[f"attention farther than 12 h, {name}"]["mean"]:
            assert f"{share:.0%}" in text


def test_picture_of_every_step_with_the_notebooks_call(net):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from transit_hunter.config import PipelineConfig
    x = np.random.default_rng(0).normal(size=(2, 1024)).astype(np.float32)
    x[1] = 1
    fig, out = plot_steps(net, x, 0.01, PipelineConfig(), 0.4)
    assert len(fig.axes) == 6 and out["seg"].shape == (1, 1024)
    plt.close(fig)


def test_picture_redraws_the_dip_with_the_repaired_size_head():   # 21 Dec: without the noise level the redrawn dip was empty (NaN)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from transit_hunter.config import PipelineConfig
    x = np.ones((2, 1024), np.float32)
    fig, out = plot_steps(TransitUNet(ModelConfig(detach_locator=True, depth_in_noise=True)).eval(), x, 0.01, PipelineConfig(), 0.4)
    assert torch.isfinite(out["phys"]["rp"]).all() and np.isfinite(fig.axes[5].lines[1].get_ydata()).all()
    plt.close(fig)
