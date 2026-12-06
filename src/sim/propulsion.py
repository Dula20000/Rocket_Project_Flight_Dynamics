"""
propulsion.py - LOX/RP-1 engine model from the updated nozzle parameters.

Steady chamber, so mass flow, exit velocity and exit pressure are constant
(Project Tips, slide 11). Thrust varies only with ambient pressure:

    T(h) = mdot * Ve + (pe - pa(h)) * Ae
"""
import math

G0 = 9.80665
R_UNIVERSAL = 8314.46


def _area_ratio(M: float, g: float) -> float:
    """A/A* for Mach M (isentropic)."""
    return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** (
        (g + 1.0) / (2.0 * (g - 1.0)))


def _supersonic_mach(eps: float, g: float) -> float:
    """Supersonic Mach that gives area ratio eps (bisection, A/A* rises with M here)."""
    lo, hi = 1.0 + 1e-9, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _area_ratio(mid, g) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class Engine:
    def __init__(self, prop):
        g = prop.gamma
        R = R_UNIVERSAL / prop.molecular_weight
        self.Ae = math.pi * prop.exit_diameter ** 2 / 4.0
        self.At = math.pi * prop.throat_diameter ** 2 / 4.0
        self.area_ratio = self.Ae / self.At

        self.Me = _supersonic_mach(self.area_ratio, g)
        self.Te = prop.chamber_temperature / (1.0 + 0.5 * (g - 1.0) * self.Me ** 2)
        self.Ve = prop.nozzle_efficiency * self.Me * math.sqrt(g * R * self.Te)
        self.pe = prop.exit_pressure
        self.pc = self.pe * (1.0 + 0.5 * (g - 1.0) * self.Me ** 2) ** (g / (g - 1.0))

        # Mass flow chosen so the sea-level thrust is exactly the given value
        self.mdot = (prop.sea_level_thrust - (self.pe - 101325.0) * self.Ae) / self.Ve
        # Independent check from choked-throat flow (should agree closely)
        self.mdot_throat = (self.At * self.pc / math.sqrt(prop.chamber_temperature)
                            * math.sqrt(g / R)
                            * ((g + 1.0) / 2.0) ** (-(g + 1.0) / (2.0 * (g - 1.0))))
        self.isp_sl = prop.sea_level_thrust / (self.mdot * G0)
        self.misalignment = prop.thrust_misalignment

    def thrust(self, p_ambient: float, burning: bool) -> float:
        if not burning:
            return 0.0
        return self.mdot * self.Ve + (self.pe - p_ambient) * self.Ae
