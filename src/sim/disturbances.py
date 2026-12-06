"""
disturbances.py - wind and turbulence models.

The simulator calls disturbance.step() once per time step and holds the
returned Gust constant across the RK4 stages of that step (sample-and-hold,
as the discrete updates in the Project Tips assume).

Sign conventions (body axes of dynamics.py, aircraft convention):
  u_g : gust along x_b (toward the nose), m/s
  w_g : gust along z_b (the body "down" side), m/s  -- same sign as aircraft w_g
  q_g : rotational gust, rad/s, + nose up
  wind_east, wind_up : optional steady wind in the Earth frame, m/s
The aero model uses u - u_g, w - w_g, q - q_g (W13-L01, Project Tips slide 3).
"""
from dataclasses import dataclass
import math

import numpy as np

FT = 0.3048   # m per ft (the Dryden altitude schedule on W13-L01 is in feet)


@dataclass
class Gust:
    wind_east: float = 0.0
    wind_up: float = 0.0
    u_g: float = 0.0
    w_g: float = 0.0
    q_g: float = 0.0


@dataclass
class FlightCondition:
    """What a disturbance model may need to know about the current flight state."""
    t: float
    altitude: float        # m above MSL
    airspeed: float        # m/s (air-relative, from the previous step)
    mach: float
    rho: float
    theta: float           # pitch angle from horizontal, rad
    vehicle_length: float  # m, length scale b for the q gust (clarification)
    agl: float = 0.0       # m above the launch site (Dryden schedule uses height above ground)


class Disturbance:
    """Base class. Subclass and override reset() / step()."""

    def reset(self, rng=None):
        self.rng = rng

    def step(self, t: float, dt: float, cond: FlightCondition) -> Gust:
        return Gust()


class NoDisturbance(Disturbance):
    """Calm air: the nominal case."""
    pass


class ConstantWind(Disturbance):
    """Steady horizontal wind, useful for testing weathercocking. + = blowing toward east."""

    def __init__(self, wind_east: float = 0.0):
        self.wind_east = wind_east

    def step(self, t, dt, cond):
        return Gust(wind_east=self.wind_east)


# ----------------------------------------------------------------------------
# Turbulence level as a function of altitude (W13-L01, last Dryden slide)
# ----------------------------------------------------------------------------
def dryden_scales(h_m: float, sigma_gust: float):
    """Return (L_u, L_w, sigma_u, sigma_w) in m and m/s for height h above ground.

    W13-L01 (MIL-F-8785C schedule, h in ft):
      h <= 1000 ft : L_w = h, L_u = L_v = h / (0.177 + 0.000823 h)^1.2,
                     sigma_w = sigma_gust, sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4
      h >= 2000 ft : L_w = L_u = L_v = 1750 ft, sigma_w = sigma_u = sigma_v = sigma_gust
      in between   : interpolate between the two limits (linear in h, ASSUMED form)
    """
    h = max(h_m / FT, 10.0)   # ft; floor of 10 ft keeps L > 0 on the pad (ASSUMED)

    def low(hf):
        k = 0.177 + 0.000823 * hf
        return hf / k ** 1.2, hf, sigma_gust / k ** 0.4, sigma_gust

    def high():
        return 1750.0, 1750.0, sigma_gust, sigma_gust

    if h <= 1000.0:
        Lu, Lw, su, sw = low(h)
    elif h >= 2000.0:
        Lu, Lw, su, sw = high()
    else:
        f = (h - 1000.0) / 1000.0
        a, b = low(1000.0), high()
        Lu, Lw, su, sw = [(1 - f) * x + f * y for x, y in zip(a, b)]
    return Lu * FT, Lw * FT, su, sw


class DrydenTurbulence(Disturbance):
    """Dryden turbulence as O-U processes (W13-L01; Project Tips slides 8-10).

    u_g, w_g: exact exponential O-U update (Project Tips slide 10, "use the exact
    linear solution"), with stationary variance sigma^2:
        a = V / L
        x(t+h) = exp(-a h) x(t) + sigma * sqrt(1 - exp(-2 a h)) * N(0,1)
    For small h this reduces to the Euler-Maruyama form on Project Tips slide 8:
        x(t+h) = (1 - V h / L) x(t) + sigma * sqrt(2 V h / L) * N(0,1)
    NOTE: the exact form printed on slide 10 has sqrt((1 - e^{-2ah}) / (2a)), which
    is missing a factor 2a under the root (it does not reduce to slide 8 and has the
    wrong units). The version above is the one that matches slide 8.

    q_g: filter on the rate of change of w_g (Project Tips slide 9), b = rocket length:
        Euler (slide 9): q_g(t+h) = (1 - pi V h / 4b) q_g(t) - pi/(4b) (w_g(t) - w_g(t-h))
    Same idea as slide 10: the decay is replaced by its exact exponential, and the
    input is integrated exactly for w_g changing linearly over the step:
        c = pi V / (4b)
        q_g(t+h) = exp(-c h) q_g(t) - pi/(4b) * (1 - exp(-c h)) / (c h) * (w_g(t) - w_g(t-h))
    The previous w_g starts at 0 on the first step (slide 9).
    """

    def __init__(self, sigma_gust: float = 1.5, b: float = 8.0):
        self.sigma_gust = sigma_gust
        self.b = b

    def reset(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.ug = self.wg = self.qg = 0.0
        self.wg_prev = 0.0

    def step(self, t, dt, cond):
        V = max(cond.airspeed, 0.0)
        Lu, Lw, su, sw = dryden_scales(cond.agl, self.sigma_gust)
        n1, n2 = self.rng.standard_normal(2)

        # q_g first: it uses w_g(t) - w_g(t-h) (the last completed increment)
        c = math.pi * V / (4.0 * self.b)
        ch = c * dt
        decay = math.exp(-ch)
        gain = (1.0 - decay) / ch if ch > 1e-12 else 1.0
        self.qg = decay * self.qg - math.pi / (4.0 * self.b) * gain * (self.wg - self.wg_prev)

        # u_g, w_g: exact O-U
        au, aw = V / Lu, V / Lw
        eu, ew = math.exp(-au * dt), math.exp(-aw * dt)
        self.wg_prev = self.wg
        self.ug = eu * self.ug + su * math.sqrt(max(1.0 - eu * eu, 0.0)) * n1
        self.wg = ew * self.wg + sw * math.sqrt(max(1.0 - ew * ew, 0.0)) * n2

        return Gust(u_g=self.ug, w_g=self.wg, q_g=self.qg)
