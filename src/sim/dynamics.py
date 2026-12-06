"""
dynamics.py - 2D (east-up plane) nonlinear longitudinal rigid-body equations of motion.

Every equation is from the course materials; see docs/EOM_and_Disturbances.pdf.

Body axes (aircraft convention, W07-L01 slide 4):
    x_b along the rocket axis toward the nose
    z_b perpendicular to it, in the east-up plane, on the "lower" side
        x_b = ( cos theta,  sin theta)   in (east, up)
        z_b = ( sin theta, -cos theta)
    theta = pitch angle of x_b above the east horizon (pi/2 = vertical).

State vector  s = [x, h, u, w, theta, q]
    x : east of the launch point (m)          h : altitude above MSL (m)
    u, w : inertial (Earth-relative) velocity on x_b, z_b (m/s)
    theta : pitch angle (rad)                 q : pitch rate (rad/s)

Nonlinear longitudinal EOMs (W07-L01 slide 4 with p = r = phi = 0):
    X = m (u_dot + q w + g sin theta)      ->  u_dot = X/m - q w - g sin theta
    Z = m (w_dot - q u - g cos theta)      ->  w_dot = Z/m + q u + g cos theta
    M = Iyy q_dot                          ->  q_dot = M / Iyy
    q = theta_dot
Position (rotate body velocity to east-up):
    x_dot = u cos theta + w sin theta,   h_dot = u sin theta - w cos theta
Rotating Earth: W05-L02 slide 18 (h_I_dot = H h_B_dot + omega x h) applied twice gives
the Coriolis acceleration -2 Omega x v, Omega = Omega (0, cos L, sin L) in (E, N, U):
    a_east = -2 Omega cos L * h_dot,     a_up = +2 Omega cos L * x_dot
(the north component is out of plane and dropped, as the clarification allows).
Gravity: g = mu / (R + h)^2 (W11-L02 slide 37, round-Earth gravity model).

Gusts (W13-L01 "Deterministic Gusts", Project Tips slide 3): the aero forces use
the air-relative states u_a = u - u_g, w_a = w - w_g, q_a = q - q_g.
"""
import math

import numpy as np

from aero import Aerodynamics
from atmosphere import atmosphere
from mass_props import MassProperties
from propulsion import Engine

V_MIN = 1.0   # m/s, below this alpha is undefined and the aero moments are switched off


class RocketModel:
    def __init__(self, params):
        self.p = params
        self.engine = Engine(params.propulsion)
        self.massprops = MassProperties(params, self.engine.mdot)
        self.aero = Aerodynamics(params)

        L = params.launch
        env = params.environment
        self.lat = math.radians(L.latitude_deg)
        self.mu = env.earth_mu
        self.Re = env.earth_radius
        self.two_omega_cosL = (2.0 * env.earth_rate * math.cos(self.lat)
                               if env.include_earth_coriolis else 0.0)

        el = math.radians(L.elevation_deg)
        self.theta0 = el if L.azimuth == "east" else math.pi - el
        self.rail_dir = (math.cos(self.theta0), math.sin(self.theta0))
        self.x0, self.h0 = 0.0, L.site_altitude
        self.rail_length = L.rail_length

    # ------------------------------------------------------------------
    def initial_state(self) -> np.ndarray:
        return np.array([self.x0, self.h0, 0.0, 0.0, self.theta0, 0.0])

    def gravity(self, h: float) -> float:
        r = self.Re + h
        return self.mu / (r * r)

    def on_rail(self, s) -> bool:
        along = (s[0] - self.x0) * self.rail_dir[0] + (s[1] - self.h0) * self.rail_dir[1]
        return along < self.rail_length

    @staticmethod
    def earth_velocity(s):
        """(x_dot, h_dot) from the body velocities."""
        _, _, u, w, th, _ = s
        ct, st = math.cos(th), math.sin(th)
        return u * ct + w * st, u * st - w * ct

    # ------------------------------------------------------------------
    def derivatives(self, t: float, s, gust, want_diag: bool = False):
        x, h, u, w, theta, q = s
        p = self.p
        ct, st = math.cos(theta), math.sin(theta)
        xdot, hdot = u * ct + w * st, u * st - w * ct

        # Mass properties and propulsion (Project Tips slides 11-12)
        prop = self.massprops.propellant_remaining(t)
        burning = t < self.massprops.burn_time
        m, x_cg, Iyy = self.massprops.at(prop)
        atm = atmosphere(h)
        T = self.engine.thrust(atm.p, burning)
        g = self.gravity(h)

        # Air-relative states (gusts subtracted). A steady Earth-frame wind, if any,
        # is rotated into body axes and added to the body gusts.
        ug = gust.u_g + gust.wind_east * ct + gust.wind_up * st
        wg = gust.w_g + gust.wind_east * st - gust.wind_up * ct
        ua, wa, qa = u - ug, w - wg, q - gust.q_g
        V = math.hypot(ua, wa)
        alpha = math.atan2(wa, ua) if V > V_MIN else 0.0
        mach = V / atm.a
        qbar = 0.5 * atm.rho * V * V                    # W11-L01: Q = 1/2 rho v^2
        S = self.aero.S_ref

        # Aerodynamic forces in body axes
        Re_num = atm.rho * V * self.aero.L / atm.mu
        cd = self.aero.cd0(mach, Re_num, burning)
        A_force = qbar * S * cd                         # W11-L01: D = C_D A rho v^2 / 2 (axial)
        N_force = qbar * S * self.aero.CNa * alpha      # Barrowman: C_N = C_N_alpha * alpha
        X_aero = -A_force
        Z_aero = -N_force                               # +alpha -> force toward -z_b

        dlt = self.engine.misalignment
        X_T, Z_T = T * math.cos(dlt), -T * math.sin(dlt)

        # Coriolis acceleration (east, up) projected on body axes
        a_ce = -self.two_omega_cosL * hdot
        a_cu = +self.two_omega_cosL * xdot
        a_cx = a_ce * ct + a_cu * st
        a_cz = a_ce * st - a_cu * ct

        if self.on_rail(s):
            # On the rail: motion only along x_b, no rotation, cannot slide back
            u_dot = (X_T + X_aero) / m - g * st + a_cx
            if u <= 0.0 and u_dot < 0.0:
                u_dot = 0.0
            w_dot, q_dot, theta_dot = 0.0, 0.0, 0.0
            M_alpha = M_damp = M_jet = M_thr = 0.0
        else:
            # W07-L01 slide 4 (p = r = phi = 0) + Coriolis
            u_dot = (X_T + X_aero) / m - q * w - g * st + a_cx
            w_dot = (Z_T + Z_aero) / m + q * u + g * ct + a_cz

            # Pitch moment about the CG (+ = nose up)
            M_alpha = -N_force * (self.aero.Xcp - x_cg)          # static (C_m_alpha)
            if V > V_MIN:                                          # damping (C_m_q), uses q_a
                M_damp = -qbar * S * self.aero.damping_sum(x_cg) * qa / V
            else:
                M_damp = 0.0
            l_exit = self.massprops.nozzle_exit_x - x_cg
            M_jet = (-self.engine.mdot * l_exit ** 2 * q
                     if (burning and p.environment.include_jet_damping) else 0.0)
            M_thr = Z_T * l_exit                                   # misalignment force at the nozzle exit
            q_dot = (M_alpha + M_damp + M_jet + M_thr) / Iyy
            theta_dot = q

        ds = np.array([xdot, hdot, u_dot, w_dot, theta_dot, q_dot])
        if not want_diag:
            return ds

        gamma = math.atan2(hdot, xdot) if math.hypot(xdot, hdot) > 1e-9 else theta
        diag = dict(mass=m, x_cg=x_cg, Iyy=Iyy, x_cp=self.aero.Xcp,
                    static_margin=(self.aero.Xcp - x_cg) / self.aero.d_ref,
                    thrust=T, drag=A_force, normal=N_force, cd=cd,
                    alpha=alpha, gamma=gamma, airspeed=V, mach=mach, qbar=qbar,
                    rho=atm.rho, M_aero=M_alpha, M_damp=M_damp, M_jet=M_jet,
                    prop=prop, xdot=xdot, hdot=hdot,
                    u_g=gust.u_g, w_g=gust.w_g, q_g=gust.q_g)
        return ds, diag
