"""
dynamics.py - 2D (east-up plane) rigid-body equations of motion.

Frame: flat, Earth-fixed, rotating frame at the launch site.
    x = east of the launch point (m), h = altitude above MSL (m)
State vector:
    s = [x, h, vx, vh, theta, q]
    theta = pitch angle of the body axis above the east horizon (rad)
            (pi/2 = vertical, < pi/2 = leaning east)
    q     = d(theta)/dt (rad/s), + nose toward vertical-then-west

Body unit vectors in the plane:
    e_b = ( cos theta, sin theta)   along the body, toward the nose
    n_b = (-sin theta, cos theta)   body normal (e_b rotated +90 deg)

Angle of attack: alpha = theta - gamma_air, gamma_air = direction of the
air-relative velocity. alpha > 0 means the nose is above the velocity
vector, which produces a normal force along +n_b.

Forces: thrust (along e_b, optional misalignment), axial drag (-e_b),
normal force (+n_b), gravity, Earth Coriolis.
Moments about the CG: normal force acting at the CP, Barrowman pitch
damping, jet damping, thrust misalignment.
"""
import math

import numpy as np

from aero import Aerodynamics
from atmosphere import atmosphere
from mass_props import MassProperties
from propulsion import Engine

V_MIN = 1.0   # m/s, below this the aero angles are undefined and aero moments are ignored


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class RocketModel:
    def __init__(self, params):
        self.p = params
        self.engine = Engine(params.propulsion)
        self.massprops = MassProperties(params, self.engine.mdot)
        self.aero = Aerodynamics(params)

        L = params.launch
        env = params.environment
        lat = math.radians(L.latitude_deg)
        self.lat = lat

        # Gravity at the launch latitude (Somigliana; includes centrifugal effect)
        if env.latitude_gravity:
            s2 = math.sin(lat) ** 2
            self.g_surface = 9.7803253359 * (1 + 0.00193185265241 * s2) / math.sqrt(1 - 0.00669437999013 * s2)
        else:
            self.g_surface = 9.80665
        self.Re = env.earth_radius

        # Coriolis in the east-up plane: a = -2 Omega x v with Omega = Omega(0, cos L, sin L) in ENU
        #   a_east = -2 Omega cos(L) v_up       (westward drift while climbing)
        #   a_up   = +2 Omega cos(L) v_east     (Eotvos term)
        #   a_north = -2 Omega sin(L) v_east     -> out of plane, dropped for 2D
        self.two_omega_cosL = 2.0 * env.earth_rate * math.cos(lat) if env.include_earth_coriolis else 0.0

        # Launch rail
        el = math.radians(L.elevation_deg)
        self.theta0 = el if L.azimuth == "east" else math.pi - el
        self.rail_dir = (math.cos(self.theta0), math.sin(self.theta0))
        self.x0, self.h0 = 0.0, L.site_altitude
        self.rail_length = L.rail_length

    # ------------------------------------------------------------------
    def initial_state(self) -> np.ndarray:
        return np.array([self.x0, self.h0, 0.0, 0.0, self.theta0, 0.0])

    def gravity(self, h: float) -> float:
        return self.g_surface * (self.Re / (self.Re + h)) ** 2

    def on_rail(self, s) -> bool:
        along = (s[0] - self.x0) * self.rail_dir[0] + (s[1] - self.h0) * self.rail_dir[1]
        return along < self.rail_length

    # ------------------------------------------------------------------
    def derivatives(self, t: float, s, gust, want_diag: bool = False):
        """Return ds/dt (and a diagnostics dict if want_diag)."""
        x, h, vx, vh, theta, q = s
        p = self.p

        # Mass properties and propulsion
        prop = self.massprops.propellant_remaining(t)
        burning = t < self.massprops.burn_time
        m, x_cg, Iyy = self.massprops.at(prop)
        atm = atmosphere(h)
        T = self.engine.thrust(atm.p, burning)

        # Body axes
        ct, st = math.cos(theta), math.sin(theta)
        eb = (ct, st)
        nb = (-st, ct)

        # Air-relative velocity (steady wind in Earth frame + body-axis gusts)
        wx = gust.wind_east + gust.u_g * eb[0] + gust.w_g * nb[0]
        wh = gust.wind_up + gust.u_g * eb[1] + gust.w_g * nb[1]
        vax, vah = vx - wx, vh - wh
        V = math.hypot(vax, vah)
        mach = V / atm.a
        qbar = 0.5 * atm.rho * V * V
        S = self.aero.S_ref

        if V > V_MIN:
            gamma_a = math.atan2(vah, vax)
            alpha = _wrap(theta - gamma_a)
        else:
            gamma_a = theta
            alpha = 0.0

        Re = atm.rho * V * self.aero.L / atm.mu
        cd = self.aero.cd0(mach, Re, burning)
        A_force = qbar * S * cd                         # axial drag, along -e_b
        N_force = qbar * S * self.aero.CNa * math.sin(alpha)   # normal force, along +n_b
        x_cp = self.aero.Xcp

        # Thrust with optional misalignment
        dlt = self.engine.misalignment
        T_ax, T_n = T * math.cos(dlt), T * math.sin(dlt)

        g = self.gravity(h)

        if self.on_rail(s):
            # Constrained to the rail: 1-D motion, no rotation
            F_along = T_ax - A_force - m * g * self.rail_dir[1]
            v_along = vx * self.rail_dir[0] + vh * self.rail_dir[1]
            a_along = F_along / m
            if v_along <= 0.0 and a_along < 0.0:      # rocket sits on the pad until thrust > weight
                a_along = 0.0
            ax, ah = a_along * self.rail_dir[0], a_along * self.rail_dir[1]
            dtheta, dq = 0.0, 0.0
            M_aero = M_damp = M_jet = M_thr = 0.0
        else:
            Fx = (T_ax - A_force) * eb[0] + (T_n + N_force) * nb[0]
            Fh = (T_ax - A_force) * eb[1] + (T_n + N_force) * nb[1]
            ax = Fx / m - self.two_omega_cosL * vh
            ah = Fh / m - g + self.two_omega_cosL * vx

            # Pitch moments about the CG (+ = increases theta)
            M_aero = -N_force * (x_cp - x_cg)
            if V > V_MIN:
                q_air = q - gust.q_g
                M_damp = -qbar * S * self.aero.damping_sum(x_cg) * q_air / V
            else:
                M_damp = 0.0
            l_exit = self.massprops.nozzle_exit_x - x_cg
            M_jet = (-self.engine.mdot * l_exit ** 2 * q
                     if (burning and p.environment.include_jet_damping) else 0.0)
            M_thr = -T_n * l_exit
            dtheta = q
            dq = (M_aero + M_damp + M_jet + M_thr) / Iyy

        ds = np.array([vx, vh, ax, ah, dtheta, dq])
        if not want_diag:
            return ds

        diag = dict(mass=m, x_cg=x_cg, Iyy=Iyy, x_cp=x_cp,
                    static_margin=(x_cp - x_cg) / self.aero.d_ref,
                    thrust=T, drag=A_force, normal=N_force, cd=cd,
                    alpha=alpha, gamma=gamma_a, airspeed=V, mach=mach, qbar=qbar,
                    rho=atm.rho, M_aero=M_aero, M_damp=M_damp, M_jet=M_jet,
                    prop=prop, accel_x=ax, accel_h=ah)
        return ds, diag
