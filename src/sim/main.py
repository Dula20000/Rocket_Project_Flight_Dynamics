"""
main.py - nominal (no turbulence, no Monte Carlo) TREL rocket flight.

    python main.py              # run, print summary, save and show plots
    python main.py --no-show    # save plots without opening windows
    python main.py --elev 85    # change the launch-rail elevation (deg)
    python main.py --turb 1.5 --seed 3   # Dryden turbulence, sigma_gust = 1.5 m/s
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from dynamics import RocketModel
from params import RocketParams
from simulate import run_simulation, print_summary
from disturbances import DrydenTurbulence


def vehicle_report(params):
    m = RocketModel(params)
    e, a, mp = m.engine, m.aero, m.massprops
    g = params.geometry
    print("--- Vehicle ---------------------------------------------------")
    print(f"Length {g.total_length:.2f} m, ref. diameter {g.body_diameter:.2f} m, "
          f"fin semispan {g.fin_semispan:.3f} m")
    print("--- Engine ----------------------------------------------------")
    print(f"Area ratio {e.area_ratio:.3f}, exit Mach {e.Me:.3f}, Ve {e.Ve:.0f} m/s, "
          f"pc {e.pc/1e5:.1f} bar")
    print(f"mdot {e.mdot:.3f} kg/s (throat check {e.mdot_throat:.3f}), Isp_SL {e.isp_sl:.1f} s")
    print(f"Propellant {mp.prop_total:.1f} kg -> burn time {mp.burn_time:.2f} s")
    print("--- Barrowman aerodynamics -----------------------------------")
    for name, cn, x in a.components:
        print(f"  {name:9s} CNa = {cn:7.3f} /rad   X = {x:6.3f} m from nose")
    print(f"  total     CNa = {a.CNa:7.3f} /rad   Xcp = {a.Xcp:6.3f} m from nose")
    for label, prop in (("liftoff", mp.prop_total), ("burnout", 0.0)):
        mass, xcg, Iyy = mp.at(prop)
        sm = (a.Xcp - xcg) / a.d_ref
        print(f"  {label}: m = {mass:.1f} kg, Xcg = {xcg:.3f} m, Iyy = {Iyy:.0f} kg m^2, "
              f"static margin = {sm:+.2f} cal{'  <-- UNSTABLE' if sm < 0 else ''}")
    print()


def make_plots(res, show=True, fname="trel_nominal.png"):
    t, d = res.t, res.diag
    fig, ax = plt.subplots(4, 3, figsize=(15, 14))
    ax = ax.ravel()

    ax[0].plot(t, res.h / 1e3); ax[0].axhline(35, ls="--", c="r")
    ax[0].set(xlabel="t [s]", ylabel="altitude [km MSL]", title="Altitude")

    ax[1].plot(res.x, res.h / 1e3); ax[1].axhline(35, ls="--", c="r")
    ax[1].set(xlabel="east of launch [m]", ylabel="altitude [km]", title="Trajectory")

    ax[2].plot(t, d["airspeed"], label="airspeed [m/s]")
    ax2 = ax[2].twinx(); ax2.plot(t, d["mach"], "C1"); ax2.set_ylabel("Mach", color="C1")
    ax[2].set(xlabel="t [s]", ylabel="airspeed [m/s]", title="Speed / Mach")

    ax[3].plot(t, np.degrees(res.theta), label=r"pitch $\theta$")
    ax[3].plot(t, np.degrees(d["gamma"]), "--", label=r"flight path $\gamma$")
    ax[3].set(xlabel="t [s]", ylabel="deg", title="Attitude"); ax[3].legend()

    ax[4].plot(t, np.degrees(d["alpha"]))
    ax[4].set(xlabel="t [s]", ylabel=r"$\alpha$ [deg]", title="Angle of attack")

    ax[5].plot(t, np.degrees(res.q))
    ax[5].set(xlabel="t [s]", ylabel="q [deg/s]", title="Pitch rate")

    ax[6].plot(t, d["x_cg"], label="Xcg"); ax[6].plot(t, d["x_cp"], label="Xcp")
    ax6 = ax[6].twinx(); ax6.plot(t, d["static_margin"], "C2"); ax6.set_ylabel("static margin [cal]", color="C2")
    ax[6].set(xlabel="t [s]", ylabel="m from nose", title="CG / CP"); ax[6].legend(loc="upper left")

    ax[7].plot(t, d["mass"], label="mass [kg]")
    ax7 = ax[7].twinx(); ax7.plot(t, d["Iyy"], "C3"); ax7.set_ylabel(r"$I_{yy}$ [kg m$^2$]", color="C3")
    ax[7].set(xlabel="t [s]", ylabel="kg", title="Mass properties")

    ax[8].plot(t, d["thrust"] / 1e3, label="thrust [kN]")
    ax[8].plot(t, d["drag"] / 1e3, label="drag [kN]")
    ax[8].plot(t, d["qbar"] / 1e4, label=r"$\bar q$ [10 kPa]")
    ax[8].set(xlabel="t [s]", title="Forces"); ax[8].legend()

    ax[9].plot(t, d["u_g"], label="$u_g$"); ax[9].plot(t, d["w_g"], label="$w_g$")
    ax[9].set(xlabel="t [s]", ylabel="m/s", title="Gust velocities (body axes)"); ax[9].legend()
    ax[10].plot(t, np.degrees(d["q_g"]))
    ax[10].set(xlabel="t [s]", ylabel="deg/s", title="Pitch-rate gust $q_g$")
    ax[11].plot(t, d["hdot"], label=r"$\dot h$"); ax[11].plot(t, d["xdot"], label=r"$\dot x$")
    ax[11].set(xlabel="t [s]", ylabel="m/s", title="Earth-frame velocity"); ax[11].legend()

    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print(f"Plots saved to {fname}")
    if show:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elev", type=float, default=None, help="rail elevation, deg")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--turb", type=float, default=None, help="Dryden sigma_gust, m/s (off if omitted)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    p = RocketParams()
    if args.elev is not None:
        p.launch.elevation_deg = args.elev

    vehicle_report(p)
    if args.turb is not None:
        dist = DrydenTurbulence(args.turb, p.turbulence.b_pitch)
        res = run_simulation(p, dist, np.random.default_rng(args.seed))
        fname = "trel_turbulence.png"
    else:
        res = run_simulation(p)
        fname = "trel_nominal.png"
    print_summary(res)
    make_plots(res, show=not args.no_show, fname=fname)
