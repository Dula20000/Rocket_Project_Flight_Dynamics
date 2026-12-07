# Updates log

ASE 367K Term Project, Option 2 (TREL rocket, Acme Rocket Company). Due Monday 2026-12-07, 11:59 pm.

This file records what was added to the repository on 2026-12-06, why, and every decision made along the way.
The full equation set, with a slide reference for every equation, is in
[`docs/EOM_and_Disturbances.pdf`](docs/EOM_and_Disturbances.pdf) (built by `docs/make_eom_pdf.py`).

**Ground rule used throughout:** every equation comes from the course slides, the project handout, the
professor's clarifications or `Project_extra_info.txt`. Anything that does not is marked as an
**assumption** here, in the PDF (red flags) and in the code comments (`ASSUMED`).

---

## 1. Summary of the work

| Step | What was done | Commit |
|---|---|---|
| 1 | Merged the `Taseen` branch into `main`; extracted Taseen's simulation from `Flight_D_Project.zip` into `src/sim/` | 58221c7 |
| 2 | Fixed issues in Taseen's dynamics, rewrote the EOMs in the course's body-axis form, added Dryden turbulence and Monte Carlo, wrote the EOM PDF | 41f96cb |
| 3 | Added `results.py`: turbulence check, Dryden altitude schedule, Monte Carlo at three gust levels, apogee histograms | d8a987b |
| 4 | Added Monte Carlo trajectory and ground-track figure (`trajectories.py`) | d67fff3 |
| 5 | Added map of apogee points over Austin with an OpenStreetMap background (`map_track.py`) | 65f961c |
| 6 | Full code review; fixed two bugs; one map per turbulence level with every trajectory (`map_levels.py`); results section added to the PDF | f54eb2a |

---

## 2. Fixes to Taseen's dynamics

1. **Propellant locations and masses.** Changed to the values in `Project_extra_info.txt`: fuel 70 kg at
   2.3 m and oxidizer 120 kg at 4.2 m from the aft end (table indices 6 and 12), 190 kg in total. With the
   correct locations the rocket is **statically stable for the whole burn** (static margin goes from +0.51 to
   +0.19 calibers).
2. **Nozzle / thrust data.** Uses the updated nozzle data: mdot = 7.148 kg/s, Isp = 221.1 s, burn time
   26.58 s. Thrust follows Project Tips slides 11-12, T = mdot V_e + (P_e - P_a) A_e.
3. **EOM form.** The equations were in an Earth-fixed frame. They were rewritten in the **body-axis form of
   W07-L01 slide 4** (the same longitudinal equations as the airplane, with p = r = phi = 0) so the gust
   terms of W13-L01 and Project Tips slide 3 drop straight in. State: `[x, h, u, w, theta, q]`.
   An independent cross-check against the old Earth-frame version agrees to 0.1 m in apogee.
4. **Gravity.** Taseen's Somigliana gravity formula is not in the course, so it was replaced with
   g = mu / (R + h)^2 from W11-L02 slide 37.
5. **Jet damping.** The variable-mass jet-damping moment is not in the slides; it is kept in the code as a
   switch (`include_jet_damping`) but is **OFF**.
6. **Pitch damping.** All Barrowman components (nose, body, fins) are summed, following the clarification
   that the derivatives should come from the lifting-surface locations (`damping_components = "all"`).
7. **Launch rail.** On the rail only u_dot is integrated, clipped at zero so the rocket cannot slide back.
8. **Apogee detection** uses the sign change of h_dot.

---

## 3. Equations of motion used (all in the PDF with sources)

Body axes, 2D east-up plane (the clarification asks for 2D):

- u_dot = X/m - q w - g sin(theta) + a_cx
- w_dot = Z/m + q u + g cos(theta) + a_cz
- q_dot = M / Iyy
- theta_dot = q
- x_dot = u cos(theta) + w sin(theta)
- h_dot = u sin(theta) - w cos(theta)

Sources:
- **EOMs:** W07-L01 slide 4.
- **Coriolis:** W05-L02 slide 18, giving a_E = -2 Omega cos(L) h_dot and a_U = +2 Omega cos(L) x_dot. The
  direction was checked: it pushes the rocket the right way.
- **Gravity:** W11-L02 slide 37.
- **Aerodynamics:**
  - Normal force: Barrowman C_N_alpha and center of pressure, W11-L01 slide 11.
  - Drag: D = C_D A rho V^2 / 2.
- **Pitch moment:** M = -q_bar S C_N_alpha alpha (X_cp - X_cg) - q_bar S Sum C_N_alpha,i (X_i - X_cg)^2 q_a / V.
- **Gusts:** subtracted from the body velocities (W13-L01, Project Tips slide 3): u_a = u - u_g,
  w_a = w - w_g, q_a = q - q_g.
- **Integrator:** fixed-step RK4, dt = 0.005 s. Gusts are sampled once per step and held. Apogee is unchanged
  at dt = 0.001 s.

**Is the sim linearized?** No. The rocket EOMs are the full nonlinear equations. Only the *turbulence
generator* is linear: Dryden is a linear filter driven by white noise, as on the slides. Its outputs feed
into the nonlinear EOMs.

---

## 4. Disturbances (turbulence) added

New file `src/sim/disturbances.py`.

- **Dryden / Ornstein-Uhlenbeck gusts (u_g, w_g):** exact discrete update
  x(t+h) = e^(-a h) x(t) + sigma sqrt(1 - e^(-2 a h)) N(0,1), with a = V / L.
- **Pitch-rate gust q_g** (Project Tips slide 9), with b = 8 m (the rocket length, per the clarification).
  Exact discrete form:
  q_g(t+h) = e^(-c h) q_g - (pi / 4b) (1 - e^(-c h)) / (c h) (w_g(t) - w_g(t-h)), with c = pi V / 4b.
- **Dryden altitude schedule (W13-L01)**, with h the height above ground in ft:
  - h <= 1000 ft: L_w = h, L_u = h / (0.177 + 0.000823 h)^1.2, sigma_u = sigma_w / (0.177 + 0.000823 h)^0.4.
  - h >= 2000 ft: L = 1750 ft and sigma_u = sigma_w.
  - In between: linear interpolation.
  - A 10 ft floor keeps L > 0 on the pad.
- **Statistics check:** sampled sigma of 2.89 and 3.10 m/s against a target of 3.0 m/s, and the
  autocorrelation follows e^(-V tau / L) as it should.

---

## 5. Monte Carlo (task c)

New files `src/sim/montecarlo.py` and `src/sim/results.py`.

- **Tolerances (from the handout):**
  - Every mass is dispersed by +/- 0.1 kg.
  - Every mass location and every Figure 1 dimension is dispersed by +/- 2 mm.
  - All tolerances use uniform distributions (W13-L02: uniform is the one for dimensioning tolerances).
- **Turbulence:** an independent realization for every run.
- **Reproducibility:** run k uses `default_rng([2026, k])`. The trajectory and map figures re-run the same
  seeds, so they show exactly the same runs as the statistics.
- **Outputs (professor's 12/4 update):**
  - Histograms of the east position and of the altitude at apogee, each with the mean and 95 % bounds
    (2.5 / 97.5 percentiles).
  - The probability of reaching 35 km.

---

## 6. Results (500 runs per level)

Nominal, calm air: **apogee 26.63 km MSL, 4.94 km east of the stadium**; burnout at 9.64 km and 728 m/s.

| Turbulence level | East at apogee: mean [95 %] | Apogee: mean [95 %] | P(reach 35 km) |
|---|---|---|---|
| Light (sigma = 1 m/s) | 4.96 km [3.94, 5.90] | 26.62 km [26.42, 26.82] | 0 |
| Moderate (sigma = 3 m/s) | 4.98 km [1.98, 7.74] | 26.58 km [26.02, 26.97] | 0 |
| Severe (sigma = 6 m/s) | 4.98 km [-1.09, 10.25] | 26.43 km [25.13, 27.09] | 0 |

The rocket does not reach 35 km at any turbulence level. Turbulence mostly spreads where the apogee lands
east-west; it hardly changes how high the rocket goes.

### Figures (in `results/`)

| File | Shows |
|---|---|
| `fig_nominal.png` | Nominal flight: altitude, speed, Mach, angle of attack, static margin, etc. |
| `fig_a_turbulence.png` | A sample turbulence time history (u_g, w_g, q_g) |
| `fig_b_schedule.png` | Dryden length scales and intensities vs. altitude |
| `fig_c_mc_sigma1/3/6.png` | Apogee histograms (east position and altitude) for each level |
| `fig_c_convergence.png` | Monte Carlo convergence of the mean and bounds |
| `fig_c_levels.png` | The three levels compared |
| `fig_c_trajectories.png` | Altitude vs. downrange for 100 runs per level, plus ground track |
| `fig_c_map.png` | Apogee ground points of all three levels over Austin (OpenStreetMap) |
| `fig_c_map_light.png`, `fig_c_map_moderate.png`, `fig_c_map_severe.png` | One map per level, with every run's ground track colored by altitude, the apogee points, the mean and 95 % bounds, and the altitude profile underneath |

`summary.md` / `summary.csv` hold the table above; `mc_sigma*.npy` hold the raw Monte Carlo results.

---

## 7. Bugs found in the final code review (fixed in f54eb2a)

1. **Stale gust airspeed when `record_every > 1`.** The gust filter took its airspeed from the last
   *recorded* step, not the last computed step. The trajectory runs, which save only every 20th step, were
   therefore slightly different from the Monte Carlo runs. Fixed in `simulate.py`: the diagnostics are now
   refreshed every step. Results no longer depend on `record_every`.
2. **Bias on the 0 kg mass entry.** The +/- 0.1 kg dispersion could push the 0 kg table entry negative, and
   clipping it to zero made its average mass positive. That entry now stays at exactly 0 kg.
3. **PDF text corrections:**
   - the sign of the local angle of attack;
   - the q_g filter numbers (c h = 0.34 per step, damping rate 0.84 1/s);
   - a note that the M_alpha_dot term is not modelled;
   - a cross-check section and a results section.

Both bugs changed the results only slightly; the table in section 6 is from after the fixes.

---

## 8. Decisions and assumptions (not given in the course materials)

| Item | Decision | Why |
|---|---|---|
| Plane of motion | 2D east-up | The clarification asks for 2D |
| Launch site | DKR-Texas Memorial Stadium, 50-yard line (30.2837 N, 97.7326 W), 150 m MSL | The handout names the stadium; the altitude is approximate |
| Launch rail | 87 deg above horizontal, toward east, 10 m long | No value is given anywhere |
| Turbulence levels | sigma_gust = 1, 3, 6 m/s (light, moderate, severe) | The course gives no number for sigma_gust |
| Pitch-gust length b | 8 m (rocket length) | From the clarification |
| Rocket length | 8.0 m = 1.2 nose + 6.0 body + 0.8 aft section, assumed to include the nozzle | Not stated |
| Fin geometry | Root chord 0.8 m, tip chord 0.7 m, root leading edge 1.2 m ahead of the aft joint, sweep 0.1 m, boattail 0.4 m | Read from Figure 1, which does not label them; **needs team confirmation**. The fins give about 90 % of C_N_alpha, so this moves the center of pressure |
| Atmosphere | U.S. Standard Atmosphere 1976 | Project Tips slide 11 says to use "a standard atmosphere"; the slides print only an exponential density with no pressure |
| Drag coefficient | Barrowman-report component build-up (skin friction, base, fin edge, nose wave drag); about 0.3 subsonic and 0.5 near Mach 1.2 | The clarification allows "Cd informed by the Barrowman method"; the formulas themselves are not on the slides. **This is the largest single driver of apogee** |
| C_N_alpha and X_cp | Held constant, with no Mach correction | |
| Mass model | Point masses only; the shell's own distributed inertia is not added | |
| Constants | mu = 3.986004418e14 m^3/s^2, R = 6378137 m, Omega = 7.2921e-5 rad/s | The slides give the formulas, not the numbers |
| Centrifugal term | Neglected (about 0.03 m/s^2). The vertical Coriolis term is kept | |
| Jet damping | Off | Not in the slides |
| M_alpha_dot | Not modelled | Barrowman gives no alpha_dot derivative |
| Exact O-U update | The formula printed on Project Tips slide 10 appears to be missing a 2a factor (it does not reduce to the slide 8 Euler form and has the wrong units). We use the version that keeps the stationary variance sigma^2 | **Confirm with the TA** |
| Monte Carlo distributions | Uniform | W13-L02 recommends uniform for dimensioning tolerances |
| Monte Carlo size | 500 runs per level; 100 per level for the trajectory and map figures | The convergence plot shows the statistics have settled by 500 runs |

---

## 9. Open items for the team

- Confirm the fin dimensions in Figure 1 (which of 1.2, 0.8 and 0.7 m is which).
- Confirm the rail angle and length, or choose final values.
- Decide whether the 8.0 m length includes the nozzle.
- Confirm the Project Tips slide 10 O-U formula with the TA.
- Optionally sweep C_D in the Monte Carlo (`cd_scale`), since drag drives the apogee most.

---

## 10. How to reproduce

```bash
cd src/sim
python main.py --turb 3 --seed 1                        # one flight with turbulence
python results.py                                       # all figures and summary (3 x 500 runs)
python trajectories.py --n 100 --workers 8
python map_track.py --n 100 --workers 8                 # needs internet once for map tiles
python map_levels.py --n 100 --workers 8
cd ../../docs && python make_eom_pdf.py                 # rebuild the EOM PDF
```

Needs `numpy`, `matplotlib` and `Pillow`. Map data (c) OpenStreetMap contributors.
