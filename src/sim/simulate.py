"""
simulate.py - runs one flight and returns a SimResult.

Usage:
    from params import RocketParams
    from simulate import run_simulation
    res = run_simulation(RocketParams())

For Monte Carlo later: call run_simulation() in a loop with a perturbed
params.copy(), a Disturbance object, and a numpy Generator (rng). Every
run is independent; nothing is stored globally.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from disturbances import FlightCondition, NoDisturbance
from dynamics import RocketModel

DIAG_KEYS = ["mass", "x_cg", "Iyy", "x_cp", "static_margin", "thrust", "drag", "normal",
             "cd", "alpha", "gamma", "airspeed", "mach", "qbar", "rho",
             "M_aero", "M_damp", "M_jet", "prop", "xdot", "hdot", "u_g", "w_g", "q_g"]


@dataclass
class SimResult:
    t: np.ndarray
    state: np.ndarray                     # columns: x, h, u, w, theta, q (u, w on body axes)
    diag: dict                            # time histories of DIAG_KEYS
    events: dict = field(default_factory=dict)

    # convenient accessors
    @property
    def x(self): return self.state[:, 0]
    @property
    def h(self): return self.state[:, 1]
    @property
    def u(self): return self.state[:, 2]
    @property
    def w(self): return self.state[:, 3]
    @property
    def vx(self): return self.diag["xdot"]
    @property
    def vh(self): return self.diag["hdot"]
    @property
    def theta(self): return self.state[:, 4]
    @property
    def q(self): return self.state[:, 5]


def _rk4(f, t, s, dt, gust):
    k1 = f(t, s, gust)
    k2 = f(t + 0.5 * dt, s + 0.5 * dt * k1, gust)
    k3 = f(t + 0.5 * dt, s + 0.5 * dt * k2, gust)
    k4 = f(t + dt, s + dt * k3, gust)
    return s + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _interp(f0, f1, y0, y1, target):
    """Linear interpolation of f where y crosses target."""
    a = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
    return f0 + a * (f1 - f0)


def run_simulation(params, disturbance=None, rng=None, verbose=False) -> SimResult:
    model = RocketModel(params)
    sim = params.sim
    dist = disturbance if disturbance is not None else NoDisturbance()
    dist.reset(rng)

    t = 0.0
    s = model.initial_state()
    t_burn = model.massprops.burn_time
    target = sim.target_altitude
    L_vehicle = params.geometry.total_length

    events = {"reached_target": False, "burnout_time": t_burn}
    ts, states, diags = [], [], {k: [] for k in DIAG_KEYS}

    def record(t_, s_, gust_, d=None):
        if d is None:
            _, d = model.derivatives(t_, s_, gust_, want_diag=True)
        ts.append(t_)
        states.append(s_.copy())
        for k in DIAG_KEYS:
            diags[k].append(d[k])
        return d

    h_site = model.h0
    gust = dist.step(0.0, sim.dt, FlightCondition(0.0, s[1], 0.0, 0.0, 1.2, s[4], L_vehicle, 0.0))
    last = record(t, s, gust)
    left_rail = False
    step = 0

    while t < sim.t_max:
        # Land exactly on burnout so the thrust cut-off is not smeared over a step
        dt = sim.dt
        if t < t_burn < t + dt:
            dt = t_burn - t

        cond = FlightCondition(t, s[1], last["airspeed"], last["mach"], last["rho"], s[4], L_vehicle,
                               s[1] - h_site)
        gust = dist.step(t, dt, cond)
        s_new = _rk4(model.derivatives, t, s, dt, gust)
        t_new = t + dt
        step += 1

        # ---- events --------------------------------------------------------
        if not left_rail and not model.on_rail(s_new):
            left_rail = True
            events["rail_exit_time"] = t_new
            events["rail_exit_speed"] = math.hypot(s_new[2], s_new[3])

        if abs(t_new - t_burn) < 1e-9:
            events["burnout_altitude"] = s_new[1]
            events["burnout_speed"] = math.hypot(s_new[2], s_new[3])
            events["burnout_x"] = s_new[0]

        if not events["reached_target"] and s[1] < target <= s_new[1]:
            events["reached_target"] = True
            events["target_time"] = _interp(t, t_new, s[1], s_new[1], target)
            events["target_x"] = _interp(s[0], s_new[0], s[1], s_new[1], target)
            events["target_speed"] = _interp(math.hypot(s[2], s[3]), math.hypot(s_new[2], s_new[3]),
                                             s[1], s_new[1], target)

        hd0 = model.earth_velocity(s)[1]
        hd1 = model.earth_velocity(s_new)[1]
        apogee = left_rail and hd0 > 0.0 >= hd1
        if apogee:
            events["apogee_time"] = _interp(t, t_new, hd0, hd1, 0.0)
            events["apogee_altitude"] = _interp(s[1], s_new[1], hd0, hd1, 0.0)
            events["apogee_x"] = _interp(s[0], s_new[0], hd0, hd1, 0.0)

        impact = left_rail and s_new[1] < model.h0
        t, s = t_new, s_new

        # Flight condition for the next gust update is refreshed EVERY step, independent
        # of how often results are stored (record_every only thins the output).
        _, last = model.derivatives(t, s, gust, want_diag=True)
        if step % sim.record_every == 0 or apogee or impact:
            record(t, s, gust, last)

        if (apogee and sim.stop_at == "apogee") or impact:
            if impact:
                events["impact_time"] = t
                events["impact_x"] = s[0]
            break

        if not np.all(np.isfinite(s)):
            events["error"] = "non-finite state"
            break

    res = SimResult(np.array(ts), np.array(states),
                    {k: np.array(v) for k, v in diags.items()}, events)
    if verbose:
        print_summary(res)
    return res


def print_summary(res: SimResult):
    e = res.events
    print("--- Flight summary -------------------------------------------")
    if "rail_exit_time" in e:
        print(f"Rail exit          : t = {e['rail_exit_time']:.2f} s, V = {e['rail_exit_speed']:.1f} m/s")
    print(f"Burnout            : t = {e['burnout_time']:.2f} s, "
          f"h = {e.get('burnout_altitude', float('nan'))/1e3:.2f} km, "
          f"V = {e.get('burnout_speed', float('nan')):.0f} m/s")
    print(f"Max Mach           : {res.diag['mach'].max():.2f}")
    print(f"Max dynamic press. : {res.diag['qbar'].max()/1e3:.1f} kPa")
    print(f"Max |alpha|        : {np.degrees(np.abs(res.diag['alpha'][1:])).max():.2f} deg")
    if "apogee_altitude" in e:
        print(f"Apogee             : {e['apogee_altitude']/1e3:.2f} km at t = {e['apogee_time']:.1f} s, "
              f"x = {e['apogee_x']:.0f} m")
    if e["reached_target"]:
        print(f"Reached 35 km      : YES at t = {e['target_time']:.1f} s, "
              f"x = {e['target_x']:.1f} m east of launch ({e['target_speed']:.0f} m/s)")
    else:
        print("Reached 35 km      : NO")
    if "error" in e:
        print("ERROR:", e["error"])
