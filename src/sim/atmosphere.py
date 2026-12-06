"""
atmosphere.py - U.S. Standard Atmosphere 1976, 0-86 km.

atmosphere(h) takes geometric altitude above MSL (m) and returns an
Atmos tuple with temperature, pressure, density, speed of sound and
dynamic viscosity.
"""
from collections import namedtuple
import math

R_AIR = 287.05287          # J/(kg K)
GAMMA_AIR = 1.4
G0 = 9.80665               # m/s^2, defines geopotential altitude
R_EARTH_GP = 6356766.0     # m, radius used by US76 for geopotential altitude

Atmos = namedtuple("Atmos", "T p rho a mu")

# (base geopotential altitude m, lapse rate K/m)
_LAYERS = [(0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.001), (32000.0, 0.0028),
           (47000.0, 0.0), (51000.0, -0.0028), (71000.0, -0.002), (84852.0, 0.0)]

# Build base temperatures and pressures once
_BASE = []
_T, _P = 288.15, 101325.0
for i, (hb, lapse) in enumerate(_LAYERS):
    _BASE.append((hb, lapse, _T, _P))
    if i + 1 < len(_LAYERS):
        dh = _LAYERS[i + 1][0] - hb
        if lapse == 0.0:
            _P = _P * math.exp(-G0 * dh / (R_AIR * _T))
        else:
            T_next = _T + lapse * dh
            _P = _P * (_T / T_next) ** (G0 / (R_AIR * lapse))
            _T = T_next


def atmosphere(h: float) -> Atmos:
    """US76 properties at geometric altitude h (m above MSL)."""
    H = R_EARTH_GP * h / (R_EARTH_GP + h)            # geopotential altitude
    layer = _BASE[0]
    for b in _BASE:
        if H >= b[0]:
            layer = b
        else:
            break
    hb, lapse, Tb, pb = layer
    dH = H - hb
    if lapse == 0.0:
        T = Tb
        p = pb * math.exp(-G0 * dH / (R_AIR * Tb))
    else:
        T = Tb + lapse * dH
        p = pb * (Tb / T) ** (G0 / (R_AIR * lapse))
    rho = p / (R_AIR * T)
    a = math.sqrt(GAMMA_AIR * R_AIR * T)
    mu = 1.458e-6 * T ** 1.5 / (T + 110.4)            # Sutherland's law
    return Atmos(T, p, rho, a, mu)
