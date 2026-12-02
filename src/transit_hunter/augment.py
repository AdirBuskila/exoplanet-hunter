# AI-assisted (Claude): synthetic M-dwarf flares and starspot modulation, used as labelled negatives.
"""Things that are NOT planets but can look like signals, added to training windows.

M dwarfs flare often and many spin fast, so a detector trained only on "transit vs quiet star" learns
little about them. We add them to windows whatever the transit label is, so the model must learn
"flare or spot wiggle -> no transit" without learning "flare -> never a transit".

- Flares: the empirical template of Davenport et al. 2014 (ApJ 797, 122): fast polynomial rise,
  two-exponential decay, in units of the full width at half maximum t_half.
- Spots: a rotating spotted star gives a quasi-sinusoidal signal at the rotation period, often with a
  second harmonic; P_rot 0.2-5 days covers the fast rotators that our 2-day detrending does not remove.

Amplitudes are drawn relative to the window's white-noise level `noise` (relative flux units), then
capped in relative flux (spots <= 5%, flares <= 100% of the star): on the faintest stars the noise is
~25%, and an uncapped spot amplitude made 1 + A sin() cross zero (29 Nov 2026 NaN bug).
"""
import numpy as np


def point_noise(flux: np.ndarray) -> float:
    """White-noise level from point-to-point differences (insensitive to slow trends)."""
    d = np.diff(flux[np.isfinite(flux)])
    if d.size < 10:
        return np.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def davenport_flare(t: np.ndarray, t_peak: float, t_half: float, amp: float) -> np.ndarray:
    """Flare profile (relative flux added to the star), Davenport et al. 2014 template."""
    x = (t - t_peak) / t_half
    out = np.zeros_like(t, dtype=np.float64)
    rise = (x > -1) & (x <= 0)
    xr = x[rise]
    out[rise] = 1 + 1.941 * xr - 0.175 * xr ** 2 - 2.246 * xr ** 3 - 1.125 * xr ** 4
    dec = x > 0
    out[dec] = 0.6890 * np.exp(-1.600 * x[dec]) + 0.3030 * np.exp(-0.2783 * x[dec])
    return amp * out


def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def random_flares(rng, t: np.ndarray, noise: float, mean_n: float = 1.5, amp_sigma=(2.0, 100.0),
                  t_half_min=(4.0, 40.0), max_amp: float = 1.0) -> np.ndarray:
    """At least one flare (1 + Poisson(mean_n - 1)), amplitude amp_sigma x noise, t_half in minutes."""
    n = 1 + rng.poisson(max(mean_n - 1, 0))
    out = np.zeros_like(t, dtype=np.float64)
    for _ in range(n):
        out += davenport_flare(t, rng.uniform(t[0], t[-1]), log_uniform(rng, *t_half_min) / 1440.0,
                               min(log_uniform(rng, *amp_sigma) * noise, max_amp))
    return np.minimum(out, max_amp)


def random_spots(rng, t: np.ndarray, noise: float, p_rot_days=(0.2, 5.0), amp_sigma=(1.0, 50.0),
                 max_amp: float = 0.05) -> np.ndarray:
    """Multiplicative spot modulation: 1 + A sin(2 pi t / P + phi) + A2 sin(4 pi t / P + phi2)."""
    p = log_uniform(rng, *p_rot_days)
    a = min(log_uniform(rng, *amp_sigma) * noise, max_amp)
    a2 = a * rng.uniform(0.0, 0.5)
    ph, ph2 = rng.uniform(0, 2 * np.pi, 2)
    return 1 + a * np.sin(2 * np.pi * t / p + ph) + a2 * np.sin(4 * np.pi * t / p + ph2)
