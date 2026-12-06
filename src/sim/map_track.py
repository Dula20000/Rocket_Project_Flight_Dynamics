"""
map_track.py - ground track and apogee points on an OpenStreetMap background of Austin.

    python map_track.py --n 100 --workers 12

Needs internet once to download OSM tiles (cached in results/map_tiles/).
Map data (c) OpenStreetMap contributors.
"""
import argparse
import io
import math
import os
import time
import urllib.request
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from PIL import Image

from params import RocketParams
from simulate import run_simulation
from trajectories import LEVELS, NAMES, one_path

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
CACHE = os.path.join(OUT, "map_tiles")
R_EARTH = 6378137.0
UA = "TREL-course-project-plot/1.0 (python urllib)"


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_to_lonlat(x, y, z):
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def get_tile(z, x, y):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{z}_{x}_{y}.png")
    if not os.path.exists(f):
        req = urllib.request.Request(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            open(f, "wb").write(r.read())
        time.sleep(0.2)
    return Image.open(f).convert("RGB")


def basemap(lon_min, lon_max, lat_min, lat_max, z):
    """Stitch tiles; return image and its (lon_min, lon_max, lat_min, lat_max) extent."""
    x0, y0 = lonlat_to_tile(lon_min, lat_max, z)
    x1, y1 = lonlat_to_tile(lon_max, lat_min, z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(get_tile(z, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    w_lon, n_lat = tile_to_lonlat(tx0, ty0, z)
    e_lon, s_lat = tile_to_lonlat(tx1 + 1, ty1 + 1, z)
    return np.asarray(img), (w_lon, e_lon, s_lat, n_lat)


def merc_y(lat):
    """Latitude -> Mercator y so the stitched tiles are not stretched."""
    return np.degrees(np.arcsinh(np.tan(np.radians(lat))))


def draw(ax, img, ext, lon_lim, lat_lim):
    w, e, s, n = ext
    ax.imshow(img, extent=(w, e, merc_y(s), merc_y(n)), origin="upper", interpolation="lanczos")
    ax.set_xlim(*lon_lim); ax.set_ylim(merc_y(lat_lim[0]), merc_y(lat_lim[1]))
    yt = np.linspace(lat_lim[0], lat_lim[1], 5)
    ax.set_yticks(merc_y(yt)); ax.set_yticklabels([f"{v:.3f}" for v in yt])
    ax.set_xlabel("longitude [deg]"); ax.set_ylabel("latitude [deg]")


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
        apo = {}
        for s in LEVELS:
            paths = pool.map(one_path, [(k, a.seed, s) for k in range(a.n)])
            apo[s] = np.array([x[int(np.argmax(h))] for x, h in paths])

    allx = np.concatenate(list(apo.values()))
    lon_lim = (lon0 + (allx.min() - 1500) / mlon, lon0 + (allx.max() + 1500) / mlon)
    half_lat = 0.022
    lat_lim = (lat0 - half_lat, lat0 + half_lat)
    img, ext = basemap(lon_lim[0], lon_lim[1], lat_lim[0], lat_lim[1], 13)

    fig = plt.figure(figsize=(16, 12.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1.35, 1], wspace=0.15, hspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    draw(ax, img, ext, lon_lim, lat_lim)
    colors = {1.0: "#1f77b4", 3.0: "#ff7f0e", 6.0: "#d62728"}
    offs = {1.0: 0.007, 3.0: 0.0, 6.0: -0.007}   # N-S offsets only so the three sets don't overlap
    for s in LEVELS:
        xa = apo[s]
        lo, hi = np.percentile(xa, [2.5, 97.5])
        y = merc_y(lat0 + offs[s])
        ax.plot([lon0 + lo / mlon, lon0 + hi / mlon], [y, y], color=colors[s], lw=8, alpha=0.35,
                solid_capstyle="butt")
        ax.scatter(lon0 + xa / mlon, np.full(xa.size, y), s=14, color=colors[s], edgecolor="k", lw=0.3,
                   zorder=4, label=rf"$\sigma_{{gust}}$ = {s:g} m/s ({NAMES[s]}): apogee points, 95% band")
        ax.plot(lon0 + xa.mean() / mlon, y, "|", color="k", ms=18, mew=2.5, zorder=5)
    ax.plot([lon0, lon0 + nom.x.max() / mlon], [merc_y(lat0)] * 2, "k--", lw=1.2,
            label="nominal ground track (due east)")
    ax.plot(lon0 + nom.events["apogee_x"] / mlon, merc_y(lat0), "kD", ms=8, label="nominal apogee")
    ax.plot(lon0, merc_y(lat0), "*", color="gold", mec="k", ms=22, zorder=6,
            label="launch: DKR-Texas Memorial Stadium")
    for s in LEVELS:
        ax.text(lon_lim[0] + 0.002, merc_y(lat0 + offs[s]), f"{NAMES[s]}\n{s:g} m/s", va="center",
                fontsize=9, weight="bold", color=colors[s], bbox=dict(fc="white", alpha=0.85, lw=0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9, framealpha=0.95)
    ax.set_title("Apogee ground points over Austin, 100 Monte Carlo runs per level\n"
                 "(2D sim: every point is due east/west of the stadium; the three rows are shifted north-south "
                 "only so they do not overlap; black | = mean, shaded bar = 95% bounds)", fontsize=11)
    ax.text(0.995, 0.005, "Map data © OpenStreetMap contributors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, bbox=dict(fc="white", alpha=0.7, lw=0))

    # close-up of the stadium
    ax2 = fig.add_subplot(gs[1, 0])
    d = 0.006
    img2, ext2 = basemap(lon0 - d, lon0 + d, lat0 - d, lat0 + d, 16)
    draw(ax2, img2, ext2, (lon0 - d, lon0 + d), (lat0 - d, lat0 + d))
    ax2.plot(lon0, merc_y(lat0), "*", color="gold", mec="k", ms=22)
    ax2.annotate("", xy=(lon0 + d * 0.9, merc_y(lat0)), xytext=(lon0, merc_y(lat0)),
                 arrowprops=dict(arrowstyle="->", lw=2))
    ax2.text(lon0 + d * 0.45, merc_y(lat0 + d * 0.08), f"rail {base.launch.elevation_deg:.0f}°, "
             "toward east", ha="center", fontsize=9, bbox=dict(fc="white", alpha=0.8, lw=0))
    ax2.set_title("Launch site: 50-yard line, DKR stadium", fontsize=11)
    ax2.text(0.99, 0.01, "© OpenStreetMap contributors", transform=ax2.transAxes, ha="right",
             va="bottom", fontsize=7, bbox=dict(fc="white", alpha=0.7, lw=0))

    # numbers
    ax3 = fig.add_subplot(gs[1, 1]); ax3.axis("off")
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    lines = ["East position at apogee (relative to stadium)", ""]
    for s in LEVELS:
        xa = apo[s]; lo, hi = np.percentile(xa, [2.5, 97.5])
        lines.append(f"{NAMES[s]:>8} ({s:g} m/s): mean {xa.mean()/1e3:5.2f} km, 95% [{lo/1e3:5.2f}, {hi/1e3:5.2f}] km")
    lines += ["", f"Nominal (calm): {nom.events['apogee_x']/1e3:.2f} km east, "
              f"{nom.events['apogee_altitude']/1e3:.2f} km MSL",
              f"(N = {a.n} per level here; the 500-run statistics are in summary.md)"]
    ax3.text(0.02, 0.75, "\n".join(lines), va="top", family="monospace", fontsize=10.5)

    path = os.path.join(OUT, "fig_c_map.png")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print("saved", os.path.abspath(path))


if __name__ == "__main__":
    main()
