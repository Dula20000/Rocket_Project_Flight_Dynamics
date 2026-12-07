"""
map_levels.py - one map per turbulence level with every Monte Carlo trajectory on it.

    python map_levels.py --n 100 --workers 12

Top panel: OpenStreetMap of Austin with each run's ground track, coloured by altitude,
ending at its apogee point. The sim is 2D (east-up), so every track really lies on the
east-west line through the stadium; each run is drawn on its own row (a small north-south
display offset) so the individual tracks can be seen.
Bottom panel: the same runs as altitude vs. longitude, on the same horizontal axis.
Map data (c) OpenStreetMap contributors.
"""
import argparse
import math
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from map_track import basemap, draw, merc_y, OUT, R_EARTH
from params import RocketParams
from simulate import run_simulation
from trajectories import LEVELS, NAMES, one_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    base = RocketParams()
    lat0, lon0 = base.launch.latitude_deg, base.launch.longitude_deg
    mlon = math.pi / 180 * R_EARTH * math.cos(math.radians(lat0))
    nom = run_simulation(base)

    with Pool(a.workers) as pool:
        paths = {s: pool.map(one_path, [(k, a.seed, s) for k in range(a.n)]) for s in LEVELS}

    allx = np.concatenate([np.concatenate([x for x, _ in v]) for v in paths.values()])
    lon_lim = (lon0 + (allx.min() - 1200) / mlon, lon0 + (allx.max() + 1200) / mlon)
    half_lat = 0.024
    lat_lim = (lat0 - half_lat, lat0 + half_lat)
    img, ext = basemap(lon_lim[0], lon_lim[1], lat_lim[0], lat_lim[1], 13)
    norm = plt.Normalize(0, 27)
    cmap = plt.get_cmap("viridis")

    for s in LEVELS:
        runs = paths[s]
        fig = plt.figure(figsize=(15, 11))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.24)
        ax = fig.add_subplot(gs[0])
        draw(ax, img, ext, lon_lim, lat_lim)
        order = np.argsort([x[int(np.argmax(h))] for x, h in runs])      # rows sorted by apogee east
        rows = np.linspace(-0.016, 0.016, len(runs))
        xa = []
        for row, k in zip(rows, order):
            x, h = runs[k]
            lon = lon0 + x / mlon
            y = np.full_like(lon, merc_y(lat0 + row))
            seg = np.stack([np.column_stack([lon[:-1], y[:-1]]), np.column_stack([lon[1:], y[1:]])], axis=1)
            lc = LineCollection(seg, cmap=cmap, norm=norm, lw=0.9, alpha=0.6)
            lc.set_array(h[:-1] / 1e3)
            ax.add_collection(lc)
            i = int(np.argmax(h)); xa.append(x[i])
            ax.plot(lon[i], y[i], "o", ms=3.5, color="red", mec="k", mew=0.3, zorder=4)
        xa = np.array(xa)
        lo, hi = np.percentile(xa, [2.5, 97.5])
        for v, st in ((xa.mean(), "-"), (lo, "--"), (hi, "--")):
            ax.axvline(lon0 + v / mlon, color="k", ls=st, lw=1.3)
        ax.plot(lon0, merc_y(lat0), "*", color="gold", mec="k", ms=22, zorder=6)
        ax.plot([], [], "o", color="red", mec="k", label="apogee")
        ax.plot([], [], "k-", label=f"mean apogee position: {xa.mean()/1e3:.2f} km east")
        ax.plot([], [], "k--", label=f"95% bounds: [{lo/1e3:.2f}, {hi/1e3:.2f}] km")
        ax.plot([], [], "*", color="gold", mec="k", ms=14, label="launch: DKR stadium")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=4, fontsize=9, framealpha=0.95)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01, fraction=0.025)
        cb.set_label("altitude along track [km]")
        ax.set_title(rf"$\sigma_{{gust}}$ = {s:g} m/s ({NAMES[s]}): {len(runs)} Monte Carlo ground tracks. "
                     "2D sim: all tracks are really on the stadium's east-west line;\neach run gets "
                     "its own row (north-south offset for display only), sorted by apogee position.",
                     fontsize=11)
        ax.text(0.995, 0.005, "Map data © OpenStreetMap contributors", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, bbox=dict(fc="white", alpha=0.7, lw=0))

        ax2 = fig.add_subplot(gs[1])
        for x, h in runs:
            ax2.plot(lon0 + x / mlon, h / 1e3, color="C0", lw=0.6, alpha=0.3)
            i = int(np.argmax(h)); ax2.plot(lon0 + x[i] / mlon, h[i] / 1e3, ".", color="red", ms=3)
        ax2.plot(lon0 + nom.x / mlon, nom.h / 1e3, "k", lw=2, label="nominal (calm)")
        ax2.axhline(35, color="r", ls="--", lw=1, label="35 km target")
        ax2.axvline(lon0, color="goldenrod", lw=1.5, label="stadium longitude")
        ax2.set(xlim=lon_lim, ylim=(0, 37), xlabel="longitude [deg]", ylabel="altitude [km MSL]",
                title="Same runs: altitude profile over the map's longitude axis")
        ax2.ticklabel_format(axis="x", useOffset=False)
        ax2.legend(loc="lower right", fontsize=9); ax2.grid(alpha=0.3)
        # line the profile up under the map (map axes is narrowed by the colorbar)
        p1, p2 = ax.get_position(), ax2.get_position()
        ax2.set_position([p1.x0, p2.y0, p1.width, p2.height])

        path = os.path.join(OUT, f"fig_c_map_{NAMES[s]}.png")
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("saved", os.path.abspath(path))


if __name__ == "__main__":
    main()
