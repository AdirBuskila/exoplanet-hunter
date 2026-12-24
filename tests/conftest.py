# AI-assisted (Claude): shared offline test helpers (synthetic TESS-like light curves on disk).
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def load_script(name, module_name=None):
    """AI-assisted (Claude), 9 Dec: import scripts/<name> as a module, or SKIP the test when the script is not
    there. The Kaggle health check gets only the tests and the installed package (no scripts/), and on 8 Dec the
    search job stopped because test_search_report could not find scripts/10_search_report.py."""
    path = REPO / "scripts" / name
    if not path.exists():
        pytest.skip(f"scripts/{name} is not shipped here (e.g. the Kaggle health check)", allow_module_level=True)
    spec = importlib.util.spec_from_file_location(module_name or path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

CAD2 = 2.0 / 1440.0


def fake_lc(rng, days=13.0, noise=1e-3, trend=True):
    t = 2000.0 + np.arange(0, days, CAD2)
    f = 1.0 + rng.normal(0, noise, t.size)
    if trend:
        f += 1e-3 * np.sin(2 * np.pi * t / 10.0)   # slow stellar variability
    return t, f


def write_lc(path, t, f, tic, sector=1):
    np.savez_compressed(path, time=t, flux=np.asarray(f, np.float32), flux_err=np.full(t.size, 1e-3, np.float32),
                        tic=tic, sector=sector, exptime=120.0)
    return path


@pytest.fixture
def lc_files(tmp_path):
    rng = np.random.default_rng(6)
    return [write_lc(tmp_path / f"TIC{tic}_S001_SPOC.npz", *fake_lc(rng), tic) for tic in range(1, 9)]


@pytest.fixture
def make_lc_file(tmp_path):
    """make_lc_file(tic, depth=0.0): a 13-day light curve, optionally with one 4-hour box dip of `depth`."""
    def make(tic, depth=0.0, seed=None):
        rng = np.random.default_rng(tic if seed is None else seed)
        t, f = fake_lc(rng)
        if depth:
            f[np.abs(t - (t[0] + 6.5)) < 2.0 / 24] -= depth
        return write_lc(tmp_path / f"TIC{tic}_S099_SPOC.npz", t, f, tic, 99)
    return make
