# AI-assisted (Claude): synthetic transit generation with batman (Mandel & Agol model).
"""Inject physically realistic single transits into real light curves.

A single transit is described by: mid-time t0, radius ratio rp = Rp/Rs, scaled distance a/Rs,
impact parameter b and two limb-darkening coefficients. The period only matters through a/Rs,
i.e. through how long the transit lasts.
"""
from dataclasses import dataclass, asdict

import batman
import numpy as np

A_RS_EARTH = 4.2075  # a/Rs = 4.2075 * P[days]^(2/3) * rho[solar]^(1/3)  (Kepler's third law)
R_EARTH_PER_RSUN = 0.009168  # Earth radius in solar radii


@dataclass
class TransitParams:
    t0: float          # mid-transit time, same units as the time array (days)
    rp: float          # planet radius / star radius
    a_rs: float        # semi-major axis / star radius
    b: float           # impact parameter
    period: float      # days
    u1: float
    u2: float

    @property
    def inc_deg(self) -> float:
        return float(np.degrees(np.arccos(self.b / self.a_rs)))

    @property
    def depth(self) -> float:
        """Approximate depth (ignores limb darkening): (Rp/Rs)^2."""
        return self.rp ** 2

    @property
    def duration(self) -> float:
        """Total transit duration T14 in days (circular orbit)."""
        sin_i = np.sin(np.radians(self.inc_deg))
        arg = np.sqrt(max((1 + self.rp) ** 2 - self.b ** 2, 0.0)) / (self.a_rs * sin_i)
        return float(self.period / np.pi * np.arcsin(min(arg, 1.0)))

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(depth=self.depth, duration=self.duration)
        return d


def sample_transit_params(rng: np.random.Generator, t_min: float, t_max: float,
                          rp_range=(0.02, 0.15), period_range=(20.0, 400.0),
                          rho_star_range=(0.3, 10.0), b_max: float = 0.9) -> TransitParams:
    """Draw one random transit whose mid-time lies in [t_min, t_max]."""
    def log_uniform(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    period = log_uniform(*period_range)
    rho = log_uniform(*rho_star_range)
    a_rs = A_RS_EARTH * period ** (2.0 / 3.0) * rho ** (1.0 / 3.0)
    return TransitParams(
        t0=float(rng.uniform(t_min, t_max)),
        rp=log_uniform(*rp_range),
        a_rs=float(a_rs),
        b=float(rng.uniform(0.0, b_max)),
        period=period,
        u1=float(rng.uniform(0.2, 0.6)),
        u2=float(rng.uniform(0.1, 0.4)),
    )


def star_density(mass_sun, radius_sun) -> float:
    """Mean stellar density in solar units, rho = M / R^3. NaN if either value is missing or <= 0."""
    try:
        m, r = float(mass_sun), float(radius_sun)
    except (TypeError, ValueError):
        return float("nan")
    if not (np.isfinite(m) and np.isfinite(r)) or m <= 0 or r <= 0:
        return float("nan")
    return m / r ** 3


def sample_transit_params_for_star(rng: np.random.Generator, t_min: float, t_max: float, r_star: float,
                                   rho_star: float, rp_earth_range=(0.8, 12.0), period_range=(20.0, 400.0),
                                   b_max: float = 0.9, max_rp_rs: float = 0.3) -> tuple[TransitParams, float]:
    """Draw one transit for a star of radius r_star (Rsun) and density rho_star (solar units).

    The planet radius is drawn in Earth radii (log-uniform) and converted to Rp/Rs with the star's
    radius, so planets are physically sized. Radii giving Rp/Rs > max_rp_rs are redrawn (a 12 R_earth
    planet would be bigger than a 0.1 Rsun star). Returns (params, planet radius in R_earth).
    """
    def log_uniform(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    lo, hi = rp_earth_range
    hi = min(hi, max_rp_rs * r_star / R_EARTH_PER_RSUN)   # largest planet that still fits the cap
    if hi < lo:
        raise ValueError(f"star too small ({r_star} Rsun) for the planet range {rp_earth_range}")
    rp_earth = log_uniform(lo, hi)
    period = log_uniform(*period_range)
    a_rs = A_RS_EARTH * period ** (2.0 / 3.0) * rho_star ** (1.0 / 3.0)
    p = TransitParams(
        t0=float(rng.uniform(t_min, t_max)),
        rp=rp_earth * R_EARTH_PER_RSUN / r_star,
        a_rs=float(a_rs),
        b=float(rng.uniform(0.0, b_max)),
        period=period,
        u1=float(rng.uniform(0.2, 0.6)),
        u2=float(rng.uniform(0.1, 0.4)),
    )
    return p, rp_earth


def transit_model(time: np.ndarray, p: TransitParams, exp_time_days: float | None = None) -> np.ndarray:
    """Relative flux of the transit (1.0 outside transit).

    exp_time_days: if given, the model is averaged over the exposure (matters for 10-30 min cadence).
    """
    bp = batman.TransitParams()
    bp.t0, bp.per, bp.rp, bp.a, bp.inc = p.t0, p.period, p.rp, p.a_rs, p.inc_deg
    bp.ecc, bp.w = 0.0, 90.0
    bp.limb_dark, bp.u = "quadratic", [p.u1, p.u2]
    time = np.ascontiguousarray(time, dtype=np.float64)
    if exp_time_days:
        m = batman.TransitModel(bp, time, supersample_factor=5, exp_time=exp_time_days)
    else:
        m = batman.TransitModel(bp, time)
    return m.light_curve(bp)


def true_depth(time: np.ndarray, p: TransitParams, exp_time_days: float | None = None) -> float:
    """Real depth of the transit as seen at these times: 1 - minimum of the model.
    Unlike p.depth = (Rp/Rs)^2 this is right for grazing transits and includes limb darkening."""
    return float(1.0 - transit_model(time, p, exp_time_days).min())


def inject(time: np.ndarray, flux: np.ndarray, p: TransitParams, exp_time_days: float | None = None):
    """Multiply the light curve by a transit. Returns (new flux, in-transit mask)."""
    model = transit_model(time, p, exp_time_days)
    return flux * model, model < 1.0 - 1e-7
