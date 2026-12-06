"""
results.py - every figure and table for the report, written to ../../results/.

    python results.py --n 500 --workers 8           # full set (about 15 min)
    python results.py --n 40 --workers 8 --quick    # smoke test

(a) Turbulence model check     : fig_a_turbulence.png
(b) Parametric turbulence level: fig_b_schedule.png
(c) Monte Carlo per level      : fig_c_mc_sigma<level>.png, fig_c_convergence.png,
                                 fig_c_levels.png, summary.csv, summary.md
Nominal flight                 : fig_nominal.png
"""
import argparse
import csv
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from disturbances import DrydenTurbulence, FlightCondition, dryden_scales, FT
from main import make_plots
from montecarlo import one_run
from params import RocketParams
from simulate import run_simulation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
LEVELS = (1.0, 3.0, 6.0)      # sigma_gust, m/s: light / moderate / severe (ASSUMED values)
NAMES = {1.0: "light", 3.0: "moderate", 6.0: "severe"}


def ci95(v):
    v = v[np.isfinite(v)]
    return v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5), v.std(ddof=1)


# ----------------------------------------------------------------------------- (a)
def fig_turbulence(path):
    """Run the gust generator alone at fixed V and altitude and compare with the targets."""
    V, h_agl, dt, T = 300.0, 5000.0, 0.005, 600.0
    sig = 3.0
    Lu, Lw, su, sw = dryden_scales(h_agl, sig)
    g = DrydenTurbulence(sig, 8.0)
    g.reset(np.random.default_rng(7))
    n = int(T / dt)
    ug, wg, qg = np.empty(n), np.empty(n), np.empty(n)
    cond = FlightCondition(0.0, h_agl, V, 0.9, 0.7, 1.5, 8.0, h_agl)
    for k in range(n):
        gg = g.step(k * dt, dt, cond)
        ug[k], wg[k], qg[k] = gg.u_g, gg.w_g, gg.q_g

    lags = np.arange(0, int(3 * Lw / V / dt))
    def acf(x):
        x = x - x.mean()
        return np.array([np.dot(x[:n - l], x[l:]) / np.dot(x, x) for l in lags])

    tau = lags * dt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = np.arange(n) * dt
    m = t < 30
    ax[0].plot(t[m], ug[m], label="$u_g$"); ax[0].plot(t[m], wg[m], label="$w_g$")
    ax[0].set(xlabel="t [s]", ylabel="m/s", title=f"Gust samples (V = {V:.0f} m/s, h > 2000 ft, "
              rf"$\sigma_{{gust}}$ = {sig} m/s)")
    ax[0].legend()
    ax[1].plot(tau, acf(ug), label="$u_g$ sample")
    ax[1].plot(tau, acf(wg), "--", label="$w_g$ sample")
    ax[1].plot(tau, np.exp(-V * tau / Lw), "k:", lw=2, label=r"target $e^{-V\tau/L}$")
    ax[1].set(xlabel=r"lag $\tau$ [s]", ylabel="autocorrelation", title="Correlation time L/V")
    ax[1].legend()
    ax[2].bar(["$u_g$", "$w_g$"], [ug.std(), wg.std()], color="C0", label="sample std")
    ax[2].scatter(["$u_g$", "$w_g$"], [su, sw], color="k", zorder=3, label=r"target $\sigma$")
    ax[2].set(ylabel="m/s", title=rf"Std: sample {ug.std():.2f}, {wg.std():.2f} vs target {su:.2f}")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return dict(u_std=ug.std(), w_std=wg.std(), target=sw, qg_std=qg.std())


# ----------------------------------------------------------------------------- (b)
def fig_schedule(path, nominal):
    h_ft = np.linspace(10, 3000, 400)
    vals = np.array([dryden_scales(hf * FT, 1.0) for hf in h_ft])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(h_ft, vals[:, 0], label="$L_u = L_v$"); ax[0].plot(h_ft, vals[:, 1], label="$L_w$")
    ax[0].set(xlabel="height above ground [ft]", ylabel="length scale [m]",
              title="Dryden length scales (W13-L01)")
    ax[0].legend()
    ax[1].plot(h_ft, vals[:, 2], label=r"$\sigma_u/\sigma_{gust}$")
    ax[1].plot(h_ft, vals[:, 3], label=r"$\sigma_w/\sigma_{gust}$")
    ax[1].set(xlabel="height above ground [ft]", ylabel="ratio", title="Intensity ratios (W13-L01)")
    ax[1].legend()
    t, V = nominal.t, nominal.diag["airspeed"]
    agl = nominal.h - nominal.h[0]
    Lw = np.array([dryden_scales(a, 1.0)[1] for a in agl])
    ok = V > 1
    ax[2].semilogy(t[ok], Lw[ok] / V[ok])
    ax[2].set(xlabel="t [s]", ylabel="L_w / V [s]", title="Gust time constant along the nominal flight")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- (c)
def run_level(sigma, n, workers, seed):
    with Pool(workers) as pool:
        out = np.array(pool.map(one_run, [(k, seed, sigma) for k in range(n)]))
    return out   # columns: x_apogee, h_apogee, reached, x_35km


def fig_level(path, sigma, out):
    x, h = out[:, 0], out[:, 1] / 1e3
    mx, lx, ux, _ = ci95(x)
    mh, lh, uh, _ = ci95(h)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for a, v, m_, l_, u_, lab in ((ax[0], x, mx, lx, ux, "east of launch site at apogee [m]"),
                                  (ax[1], h, mh, lh, uh, "apogee altitude [km MSL]")):
        a.hist(v, bins=35, color="C0", alpha=0.85)
        a.axvline(m_, color="k", lw=2, label=f"mean {m_:.4g}")
        a.axvline(l_, color="C3", ls="--", label=f"95%: [{l_:.4g}, {u_:.4g}]")
        a.axvline(u_, color="C3", ls="--")
        a.set(xlabel=lab, ylabel="runs"); a.legend(fontsize=9)
    ax[2].scatter(x, h, s=6, alpha=0.5)
    ax[2].axvline(mx, color="k", lw=1); ax[2].axhline(mh, color="k", lw=1)
    ax[2].set(xlabel="east at apogee [m]", ylabel="apogee [km]", title="Joint distribution")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(rf"Monte Carlo, $\sigma_{{gust}}$ = {sigma} m/s ({NAMES.get(sigma, '')}), N = {len(x)}, "
                 f"P(35 km) = {out[:, 2].mean():.3f}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_convergence(path, outs):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for sigma, out in outs.items():
        for a, v in ((ax[0], out[:, 0]), (ax[1], out[:, 1] / 1e3)):
            N = np.arange(1, len(v) + 1)
            mean = np.cumsum(v) / N
            sd = np.array([v[:k].std(ddof=1) if k > 1 else 0.0 for k in N])
            se = sd / np.sqrt(N)
            a.plot(N, mean, label=rf"$\sigma_{{gust}}$ = {sigma}")
            a.fill_between(N, mean - 2 * se, mean + 2 * se, alpha=0.2)
    ax[0].set(xlabel="runs N", ylabel="running mean [m]", title="East at apogee: mean +/- 2 SE (W13-L02)")
    ax[1].set(xlabel="runs N", ylabel="running mean [km]", title="Apogee altitude: mean +/- 2 SE")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_levels(path, rows):
    s = [r["sigma"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, key, lab in ((ax[0], "x", "east at apogee [m]"), (ax[1], "h", "apogee altitude [km]")):
        m = np.array([r[key + "_mean"] for r in rows])
        lo = np.array([r[key + "_lo"] for r in rows]); hi = np.array([r[key + "_hi"] for r in rows])
        a.errorbar(s, m, yerr=[m - lo, hi - m], fmt="o-", capsize=6)
        a.set(xlabel=r"$\sigma_{gust}$ [m/s]", ylabel=lab, title="mean with 95% bounds")
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="write to results/quick")
    a = ap.parse_args()
    out_dir = os.path.join(OUT, "quick") if a.quick else OUT
    os.makedirs(out_dir, exist_ok=True)

    nominal = run_simulation(RocketParams())
    make_plots(nominal, show=False, fname=os.path.join(out_dir, "fig_nominal.png"))
    ta = fig_turbulence(os.path.join(out_dir, "fig_a_turbulence.png"))
    print("(a) gust std u, w:", round(ta["u_std"], 3), round(ta["w_std"], 3), "target", ta["target"])
    fig_schedule(os.path.join(out_dir, "fig_b_schedule.png"), nominal)

    rows, outs = [], {}
    for sigma in LEVELS:
        out = run_level(sigma, a.n, a.workers, a.seed)
        outs[sigma] = out
        np.save(os.path.join(out_dir, f"mc_sigma{sigma:g}.npy"), out)
        fig_level(os.path.join(out_dir, f"fig_c_mc_sigma{sigma:g}.png"), sigma, out)
        mx, lx, ux, sx = ci95(out[:, 0]); mh, lh, uh, sh = ci95(out[:, 1] / 1e3)
        p = out[:, 2].mean()
        rows.append(dict(sigma=sigma, level=NAMES[sigma], N=a.n, p35=p, p35_se=np.sqrt(p * (1 - p) / a.n),
                         x_mean=mx, x_lo=lx, x_hi=ux, x_std=sx, h_mean=mh, h_lo=lh, h_hi=uh, h_std=sh))
        print(f"sigma {sigma}: P35 {p:.3f}, x {mx:.0f} [{lx:.0f}, {ux:.0f}] m, "
              f"h {mh:.2f} [{lh:.2f}, {uh:.2f}] km")
    fig_convergence(os.path.join(out_dir, "fig_c_convergence.png"), outs)
    fig_levels(os.path.join(out_dir, "fig_c_levels.png"), rows)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    e = nominal.events
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(f"Nominal (calm): apogee {e['apogee_altitude']/1e3:.2f} km MSL at {e['apogee_x']:.0f} m east, "
                f"burnout {e['burnout_altitude']/1e3:.2f} km / {e['burnout_speed']:.0f} m/s\n\n")
        f.write("| sigma_gust [m/s] | level | N | P(35 km) | east at apogee mean [m] | 95% bounds [m] | "
                "apogee mean [km] | 95% bounds [km] |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['sigma']:g} | {r['level']} | {r['N']} | {r['p35']:.3f} | {r['x_mean']:.0f} | "
                    f"[{r['x_lo']:.0f}, {r['x_hi']:.0f}] | {r['h_mean']:.2f} | "
                    f"[{r['h_lo']:.2f}, {r['h_hi']:.2f}] |\n")
    print("wrote", os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
