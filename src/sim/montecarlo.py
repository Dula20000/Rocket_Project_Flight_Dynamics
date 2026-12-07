"""
montecarlo.py - Monte Carlo runs with Dryden turbulence and the given tolerances.

    python montecarlo.py --n 200 --sigma 1.5 --workers 8

Dispersions (Term Project handout, Option 2):
  * every mass   +/- 0.1 kg  (uniform, W13-L02: "Uniform ... useful for dimensioning tolerances")
  * every mass location +/- 2 mm (uniform)
  * every dimension of Figure 1 +/- 2 mm (uniform)
  * an independent turbulence realisation per run
Outputs (professor's 12/4 update): histograms of the lateral (east) position and of the
altitude at apogee, each with the mean and the 95 % bounds (2.5 / 97.5 percentiles), plus the
probability of reaching 35 km.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from disturbances import DrydenTurbulence
from params import RocketParams
from simulate import run_simulation

TOL_MASS = 0.1      # kg
TOL_LEN = 0.002     # m


def dispersed_params(rng, sigma):
    p = RocketParams().copy()
    n = p.mass.mass.size
    dm = rng.uniform(-TOL_MASS, TOL_MASS, n)
    dm[p.mass.mass == 0.0] = 0.0          # the 0 kg table entry stays 0 (no clipping bias)
    p.mass.mass = p.mass.mass + dm
    p.mass.x_from_aft = p.mass.x_from_aft + rng.uniform(-TOL_LEN, TOL_LEN, n)
    g = p.geometry
    for name in ("nose_length", "body_length", "aft_length", "body_diameter",
                 "boattail_length", "boattail_aft_diameter", "fin_root_chord",
                 "fin_tip_chord", "fin_span_projected", "fin_root_le_from_body_aft"):
        setattr(g, name, getattr(g, name) + rng.uniform(-TOL_LEN, TOL_LEN))
    p.turbulence.sigma_gust = sigma
    return p


def one_run(args):
    k, seed, sigma = args
    rng = np.random.default_rng([seed, k])
    p = dispersed_params(rng, sigma)
    res = run_simulation(p, DrydenTurbulence(sigma, p.turbulence.b_pitch), rng)
    e = res.events
    return (e.get("apogee_x", np.nan), e.get("apogee_altitude", np.nan),
            float(e["reached_target"]), e.get("target_x", np.nan))


def stats(v):
    v = v[np.isfinite(v)]
    return v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sigma", type=float, default=1.5, help="Dryden sigma_gust, m/s")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="mc_apogee.png")
    a = ap.parse_args()

    jobs = [(k, a.seed, a.sigma) for k in range(a.n)]
    with Pool(a.workers) as pool:
        out = np.array(pool.map(one_run, jobs))
    x_ap, h_ap, hit, x35 = out.T
    np.savez("mc_results.npz", x_apogee=x_ap, h_apogee=h_ap, reached=hit, x_35km=x35,
             sigma_gust=a.sigma, n=a.n)

    mx, lx, ux = stats(x_ap)
    mh, lh, uh = stats(h_ap)
    p_hit = hit.mean()
    se = np.sqrt(p_hit * (1 - p_hit) / a.n)
    print(f"N = {a.n}, sigma_gust = {a.sigma} m/s")
    print(f"P(reach 35 km) = {p_hit:.3f} (std. error {se:.3f})")
    print(f"East position at apogee : mean {mx:.0f} m, 95% [{lx:.0f}, {ux:.0f}] m")
    print(f"Apogee altitude (MSL)   : mean {mh/1e3:.2f} km, 95% [{lh/1e3:.2f}, {uh/1e3:.2f}] km")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for axi, v, m_, l_, u_, lab in ((ax[0], x_ap, mx, lx, ux, "east of launch site at apogee [m]"),
                                    (ax[1], h_ap / 1e3, mh / 1e3, lh / 1e3, uh / 1e3, "apogee altitude [km MSL]")):
        axi.hist(v[np.isfinite(v)], bins=30, color="C0", alpha=0.8)
        axi.axvline(m_, color="k", lw=2, label=f"mean {m_:.4g}")
        axi.axvline(l_, color="C3", ls="--", label=f"95% [{l_:.4g}, {u_:.4g}]")
        axi.axvline(u_, color="C3", ls="--")
        axi.set(xlabel=lab, ylabel="runs"); axi.legend(); axi.grid(alpha=0.3)
    fig.suptitle(f"Monte Carlo, N = {a.n}, Dryden sigma_gust = {a.sigma} m/s, P(35 km) = {p_hit:.2f}")
    fig.tight_layout(); fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
