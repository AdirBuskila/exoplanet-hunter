# AI-assisted (Claude): checks of the differentiable transit model against batman.
import numpy as np
import pytest
import torch

from transit_hunter.inject import TransitParams, transit_model
from transit_hunter.torch_transit import circle_overlap, transit_flux


def test_circle_overlap_limits():
    R = torch.tensor([1.0, 1.0, 1.0, 0.5])
    p = torch.tensor([0.1, 0.1, 0.1, 1.0])
    z = torch.tensor([2.0, 0.0, 1.0, 0.0])
    a = circle_overlap(R, p, z)
    assert a[0] == 0
    assert torch.isclose(a[1], torch.tensor(np.pi * 0.01))
    assert 0 < a[2] < np.pi * 0.01            # planet half on the limb
    assert torch.isclose(a[3], torch.tensor(np.pi * 0.25))


@pytest.mark.parametrize("rp,b,period", [(0.05, 0.2, 30.0), (0.12, 0.7, 100.0), (0.2, 0.95, 50.0)])
def test_matches_batman(rp, b, period):
    rho = 15.0
    a_rs = 4.2075 * period ** (2 / 3) * rho ** (1 / 3)
    p = TransitParams(t0=1.0, rp=rp, a_rs=a_rs, b=b, period=period, u1=0.4, u2=0.25)
    t = np.linspace(0.6, 1.4, 600)
    exp = 10 / 1440
    ref = transit_model(t, p, exp_time_days=exp)
    out = transit_flux(torch.tensor(t), torch.tensor([1.0], dtype=torch.float64),
                       torch.tensor([p.duration], dtype=torch.float64), torch.tensor([rp], dtype=torch.float64),
                       torch.tensor([b], dtype=torch.float64), 0.4, 0.25, exp_time=exp)[0].numpy()
    depth = 1 - ref.min()
    assert np.max(np.abs(out - ref)) < 0.03 * depth


def test_gradients_finite():
    t = torch.linspace(0, 2, 300)
    params = [torch.tensor([v], requires_grad=True) for v in (1.0, 0.2, 0.08, 0.5)]
    f = transit_flux(t, *params, exp_time=10 / 1440)
    f.sum().backward()
    for q in params:
        assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
