"""
trajectories.py - Monte Carlo trajectory and ground-track figure.

    python trajectories.py --n 100 --workers 12

Re-runs the first N Monte Carlo cases of results.py (same seeds, so they are the same runs)
and keeps the whole path. The simulation is 2D east-up, so the ground track lies on the
line due east/west of the launch site (north offset = 0); it is drawn in longitude with the
launch site at DKR-Texas Memorial Stadium.
"""
import argparse
import math
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from disturbances import DrydenTurbulence
from montecarlo import dispersed_params
from params import RocketParams
from simulate import run_simulation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
LEVELS = (1.0, 3.0, 6.0)
NAMES = {1.0: "light", 3.0: "moderate", 6.0: "severe"}
R_EARTH = 6378137.0


def one_path(args):
    k, seed, sigma = args
    rng = np.random.default_rng([seed, k])          # same stream as montecarlo.one_run
    p = dispersed_params(rng, sigma)
    p.sim.record_every = 20                         # every 0.1 s is plenty for a plot
    r = run_simulation(p, DrydenTurbulence(sigma, p.turbulence.b_pitch), rng)
    return r.x.copy(), r.h.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    base = RocketParams()
    nom = run_simulation(base)
    lat0, lon0 = base.launch.latitude_deg, base.launch.longitude_deg
    m_per_deg_lon = math.pi / 180 * R_EARTH * math.cos(math.radians(lat0))

    paths = {}
    with Pool(a.workers) as pool:
        for s in LEVELS:
            paths[s] = pool.map(one_path, [(k, a.seed, s) for k in range(a.n)])

    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.1], hspace=0.35, wspace=0.22)
    xmin = min(min(x.min() for x, _ in v) for v in paths.values())
    xmax = max(max(x.max() for x, _ in v) for v in paths.values())
    pad = 0.05 * (xmax - xmin)
    for j, s in enumerate(LEVELS):
        ax = fig.add_subplot(gs[0, j])
        xa = []
        for x, h in paths[s]:
            ax.plot(x / 1e3, h / 1e3, color="C0", lw=0.6, alpha=0.25)
            i = int(np.argmax(h)); xa.append(x[i])
            ax.plot(x[i] / 1e3, h[i] / 1e3, ".", color="C3", ms=3)
        ax.plot(nom.x / 1e3, nom.h / 1e3, "k", lw=2, label="nominal (calm)")
        ax.axhline(35, color="r", ls="--", lw=1, label="35 km target")
        ax.plot([], [], color="C0", label=f"{a.n} MC runs"); ax.plot([], [], ".", color="C3", label="apogee")
        ax.set(xlim=((xmin - pad) / 1e3, (xmax + pad) / 1e3), ylim=(0, 37),
               xlabel="east of launch site [km]", ylabel="altitude [km MSL]" if j == 0 else None,
               title=rf"$\sigma_{{gust}}$ = {s:g} m/s ({NAMES[s]})")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(loc="lower right", fontsize=9)

        # ground track strip (2D sim: north offset is zero)
        g = fig.add_subplot(gs[1, j])
        for x, _ in paths[s]:
            g.plot(lon0 + x / m_per_deg_lon, np.full_like(x, lat0), color="C0", lw=0.6, alpha=0.2)
        xa = np.array(xa)
        jitter = np.random.default_rng(0).uniform(-0.0006, 0.0006, xa.size)
        g.scatter(lon0 + xa / m_per_deg_lon, lat0 + jitter, s=8, color="C3", zorder=3,
                  label="apogee ground point")
        lo, hi = np.percentile(xa, [2.5, 97.5])
        g.axvspan(lon0 + lo / m_per_deg_lon, lon0 + hi / m_per_deg_lon, color="C3", alpha=0.1,
                  label="95% bounds")
        g.plot(lon0, lat0, "k*", ms=14, label="launch: DKR stadium")
        g.set(xlim=(lon0 + (xmin - pad) / m_per_deg_lon, lon0 + (xmax + pad) / m_per_deg_lon),
              ylim=(lat0 - 0.004, lat0 + 0.004), xlabel="longitude [deg]",
              ylabel="latitude [deg]" if j == 0 else None, title="Ground track (2D: due east/west; dots spread N-S only for visibility)", )
        g.ticklabel_format(useOffset=False)
        g.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        g.grid(alpha=0.3)
        if j == 0:
            g.legend(loc="upper left", fontsize=8, ncol=2)

    fig.suptitle("TREL Monte Carlo trajectories: altitude vs. downrange and ground track", fontsize=14)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fig_c_trajectories.png")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print("saved", os.path.abspath(path))


if __name__ == "__main__":
    main()
