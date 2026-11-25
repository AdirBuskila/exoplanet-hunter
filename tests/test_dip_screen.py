# AI-assisted (Claude): the deep-dip screen flags light curves with eclipses far above the noise.
from transit_hunter.config import PipelineConfig
from transit_hunter.targets import DEEP_DIP_SNR, max_dip_snr


def test_max_dip_snr_flags_only_deep_dips(make_lc_file):
    flat = make_lc_file(1, depth=0.0)
    deep = make_lc_file(2, depth=0.02)   # 2% eclipse, 4 h long
    cfg = PipelineConfig()
    assert max_dip_snr(flat, cfg) < DEEP_DIP_SNR
    assert max_dip_snr(deep, cfg) > DEEP_DIP_SNR


def test_max_dip_snr_short_file_is_zero(tmp_path):
    import numpy as np
    from conftest import write_lc
    t = 2000.0 + np.arange(50) * 2 / 1440
    p = write_lc(tmp_path / "TIC3_S099_SPOC.npz", t, np.ones(50), 3)
    assert max_dip_snr(p, PipelineConfig()) == 0.0
