"""
mass_props.py - mass, CG and pitch inertia as propellant drains.

Every table entry is a point mass (as the clarification allows). Positions
are converted from "distance from the aft end" to "distance from the nose
tip", which is the axis Barrowman uses, so CG and CP share one axis.

The two propellant entries drain at the same fractional rate, which keeps
the LOX/RP-1 mixture ratio fixed.
"""
import numpy as np


class MassProperties:
    def __init__(self, params, mdot: float):
        L = params.geometry.total_length
        m = np.asarray(params.mass.mass, float)
        self.x = L - np.asarray(params.mass.x_from_aft, float)   # from nose tip

        idx = list(params.mass.propellant_indices)
        self.m_dry = m.copy()
        self.m_dry[idx] = 0.0
        self.m_prop0 = np.zeros_like(m)
        self.m_prop0[idx] = m[idx]

        self.prop_total = float(self.m_prop0.sum())
        self.mdot = mdot
        self.burn_time = self.prop_total / mdot
        self.nozzle_exit_x = L                                     # from nose tip

    def propellant_remaining(self, t: float) -> float:
        return max(self.prop_total - self.mdot * t, 0.0)

    def at(self, prop_remaining: float):
        """Return (mass, x_cg from nose, Iyy about CG) for the given propellant left."""
        frac = prop_remaining / self.prop_total if self.prop_total > 0 else 0.0
        mi = self.m_dry + frac * self.m_prop0
        m = mi.sum()
        x_cg = (mi * self.x).sum() / m
        Iyy = (mi * (self.x - x_cg) ** 2).sum()
        return m, x_cg, Iyy
