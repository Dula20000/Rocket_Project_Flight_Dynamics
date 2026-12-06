# TREL Rocket Flight Dynamics: Simulation Notes

> **Update (2026-12-06):** the code now lives in `src/sim/`. The equations, their slide sources and the
> assumptions are documented in `docs/EOM_and_Disturbances.pdf` (built by `docs/make_eom_pdf.py`), which
> supersedes sections 2-4 below. Main changes: propellant entries fixed to the professor's values
> (70 kg fuel at 2.3 m, 120 kg oxidizer at 4.2 m; the rocket is now stable for the whole burn), body-axis
> EOMs from W07-L01 slide 4, g = mu/r^2, Dryden O-U turbulence in `disturbances.py`, and `montecarlo.py`
> for the apogee histograms. Run `python main.py --turb 1.5` and `python montecarlo.py --n 200`.

ASE 367K Term Project, Option 2 (Acme Rocket Company). Due Monday 2026-12-07, 11:59 pm.

This file documents the nominal 2D dynamics code in this folder. It covers the physics model, every assumption, the inputs that may be wrong or are missing, the results so far, and the work that is left.

**Scope of the current code:** deterministic flight dynamics only. There is no turbulence and no Monte Carlo yet; hooks for both are in place.

---

## 1. Quick start

```bash
python main.py              # vehicle report + flight summary + trel_nominal.png
python main.py --no-show    # save the plot without opening a window
python main.py --elev 85    # change the rail elevation (deg above horizontal)
```

The code needs `numpy` and `matplotlib`. One run takes about 2 s.

| File | Purpose |
|---|---|
| `params.py` | All inputs as dataclasses. Assumed values are tagged `ASSUMED` in comments. |
| `atmosphere.py` | U.S. Standard Atmosphere 1976 (0–86 km): T, p, ρ, a, μ |
| `propulsion.py` | Nozzle solution and altitude-dependent thrust |
| `mass_props.py` | Mass, CG and I_yy from the point-mass table as propellant drains |
| `aero.py` | Barrowman C_Nα and CP, pitch damping, zero-lift drag build-up |
| `disturbances.py` | Wind and gust interface. **The turbulence work goes here.** |
| `dynamics.py` | Equations of motion (state derivative) |
| `simulate.py` | Fixed-step RK4 driver, event detection, `SimResult` |
| `main.py` | Entry point: report, run, plots |

---

## 2. Model

### 2.1 Frame and state

- The frame is flat, Earth-fixed and rotating, with its origin at the launch site (DKR–Texas Memorial Stadium, 50-yard line, 30.2837° N).
- Motion is 2D in the **east–up vertical plane**, as required by the clarification.
- `x` is distance east of the launch point (m). `h` is altitude above MSL (m).
- State vector: `s = [x, h, vx, vh, θ, q]`.
  - θ is the pitch angle of the body axis above the east horizon. θ = 90° is vertical; θ < 90° leans east.
  - q = dθ/dt.
- Body unit vectors are `e_b = (cos θ, sin θ)` (toward the nose) and `n_b = (−sin θ, cos θ)` (e_b rotated +90°).
- Angle of attack is `α = θ − γ_air`, where γ_air is the direction of the air-relative velocity.
- All axial positions (CG, CP, components) are measured **from the nose tip**. The mass table, which is given from the aft end, is converted using x_nose = 8.0 − x_aft.

### 2.2 Translational equations

$$
m\,\dot{\mathbf v} = (T\cos\delta - A)\,\mathbf e_b + (T\sin\delta + N)\,\mathbf n_b - m g(h)\,\hat{\mathbf h} + m\,\mathbf a_{cor}
$$

- **Thrust:** $T(h) = \dot m V_e + (p_e - p_a(h))A_e$. The thrust misalignment δ is 0 by default and exists as a Monte Carlo hook.
- **Axial drag:** $A = \bar q S_{ref} C_{D0}(M, Re, \text{motor on/off})$.
- **Normal force:** $N = \bar q S_{ref} C_{N\alpha}\sin\alpha$. Using sin α instead of α keeps the force bounded at large α.
- **Gravity:** Somigliana normal gravity at the launch latitude, which includes the centrifugal term, scaled by an inverse square with altitude.
- **Earth Coriolis**, $-2\boldsymbol\Omega\times\mathbf v$ with Ω = Ω(0, cos L, sin L) in ENU:
  - $a_x = -2\Omega\cos L\,v_h$ (westward drift while climbing; this is the term the clarification asks for)
  - $a_h = +2\Omega\cos L\,v_x$ (Eötvös term, small)
  - The north component $-2\Omega\sin L\,v_x$ points out of the plane and is dropped for 2D.
- **Launch rail:** while the distance along the rail is less than the rail length, motion is 1-D along the rail with no rotation. The rocket cannot slide backward.

### 2.3 Rotational equation

$$
I_{yy}\,\dot q = \underbrace{-N\,(X_{cp}-X_{cg})}_{\text{static}}
\;\underbrace{-\,\bar q S_{ref}\Big[\textstyle\sum_i C_{N\alpha,i}(X_i - X_{cg})^2\Big]\frac{q - q_g}{V}}_{\text{aero pitch damping}}
\;\underbrace{-\,\dot m\,(X_{exit}-X_{cg})^2 q}_{\text{jet damping}}
\;\underbrace{-\,T\sin\delta\,(X_{exit}-X_{cg})}_{\text{misalignment}}
$$

- **Pitch damping** follows Barrowman's thesis §3.41: each component sees a local angle of attack of q·d/V. This is equivalent to $C_{mq} = -2\sum C_{N\alpha,i} d_i^2 / L_{ref}^2$. By default only the fins contribute (Barrowman eq. 3-115); setting `damping_components="all"` includes every component.
- **Jet damping** is the variable-mass Coriolis term. It is switchable via `include_jet_damping`. See note 4.10 on how it relates to the "Coriolis effect" mentioned in the clarification.
- **I_yy** is recomputed every evaluation as $\sum m_i (x_i - x_{cg})^2$ over the point masses.

### 2.4 Aerodynamics (Barrowman, lecture W11-L01 slide 11)

| Component | C_Nα [/rad] | X from nose [m] |
|---|---|---|
| Nose (ogive, X = 0.466 L_N) | 2.000 | 0.559 |
| Boattail (0.40 → 0.25 m over 0.4 m) | −1.219 | 7.385 |
| 4 fins (with body interference) | 8.560 | 6.237 |
| **Total** | **9.341** | **X_cp = 4.871** |

The reference area is the body cross-section (d = 0.4 m, S = 0.1257 m²). C_Nα and X_cp are **constant**: they do not vary with Mach or α.

**Zero-lift drag** is a simplified build-up following Barrowman's thesis chapter 4. Its parts are:
- Turbulent skin friction with a roughness limit and a compressibility correction.
- Base drag, where the plume fills the nozzle-exit area while the motor burns.
- Drag from the fins' rounded leading edges and blunt trailing edges.
- Nose wave drag, taken from the tangent-ogive curve on lecture W11-L01 slide 7 and scaled by (4/fineness)².

This gives C_D0 of roughly 0.29 subsonic, a peak of about 0.53 near M 1.2, and about 0.46 at M 2.

### 2.5 Propulsion (updated nozzle parameters)

| Quantity | Value |
|---|---|
| Area ratio (D_e = 15.4 cm, D_t = 8.1 cm) | 3.615 |
| Exit Mach (γ = 1.23) | 2.584 |
| Exit velocity | 2168 m/s |
| Chamber pressure | 21.3 bar |
| Mass flow (from T_SL / V_e) | 7.148 kg/s; the choked-throat check agrees |
| Isp (sea level) | 221.1 s |
| Burn time (170 kg propellant) | 23.78 s |

All of these fall inside the professor's hints (ṁ between 5 and 10 kg/s, Isp between 200 and 250 s).

### 2.6 Mass properties

| | Mass [kg] | X_cg from nose [m] | I_yy [kg·m²] | Static margin [cal] |
|---|---|---|---|---|
| Liftoff | 439.0 | 4.668 | 1393 | **+0.51** |
| Burnout | 269.0 | 5.347 | 1056 | **−1.19 (unstable)** |

The LOX and RP-1 entries drain at the same fractional rate, so the mixture ratio stays fixed.

### 2.7 Numerics

- The integrator is fixed-step RK4 with dt = 0.005 s.
- The step is shortened so that one step ends exactly at burnout, which keeps the thrust cutoff from smearing across a step.
- Gusts are sampled **once per step** and held constant over the four RK4 stages (sample-and-hold). This matches the O-U update formulas in the Project Tips.
- Events are found by linear interpolation between steps: rail exit, burnout, the 35 km crossing (time, x, speed), apogee, and impact.
- Below an airspeed of 1 m/s, α is set to 0 and the aero moments are switched off.
- A run stops at apogee by default; `stop_at="impact"` continues to the ground.

---

## 3. Assumptions

| # | Assumption | Where | Why / source |
|---|---|---|---|
| A1 | Overall length is 8.0 m (1.2 nose + 6.0 body + 0.8 aft section) | `Geometry` | Read from Figure 1. This is consistent with the mass table running to 7.6 m from the aft end. |
| A2 | Fin root chord 0.8 m, tip chord 0.7 m, root leading edge 1.2 m forward of the body/aft-section joint | `Geometry` | Read from Figure 1, which is **not to scale** |
| A3 | Fin sweep X_R = 0.1 m, meaning the trailing edges are aligned | `fin_sweep_le` | Guess; not dimensioned in the figure |
| A4 | Fin semispan = (0.8·√2 − 0.4)/2 = 0.366 m | `fin_semispan` | Clarification: multiply 0.8 m by √2 to get the tip-to-tip span |
| A5 | Boattail is a cone from 0.40 to 0.25 m over 0.4 m; the rest of the aft section is nozzle | `boattail_length` | Guess |
| A6 | Ogive nose | `nose_shape` | The figure looks like an ogive |
| A7 | Fin thickness 1 cm and surface roughness 20 µm | `Geometry` | Guess; affects drag only |
| A8 | **Propellant is table entries 12 and 14: 120 kg LOX at 4.2 m and 50 kg RP-1 at 4.9 m from the aft end** | `propellant_indices` | Inferred from O/F = 2.4, which is typical for LOX/RP-1. **Not given in the project statement.** |
| A9 | The whole mass of each propellant entry burns; no tank structure stays behind | `mass_props.py` | Simplification |
| A10 | All masses are point masses; I_yy comes from the point masses only | `mass_props.py` | Allowed by the clarification |
| A11 | Steady chamber: constant ṁ, V_e and p_e; instant start and cutoff; 100 % nozzle efficiency | `propulsion.py` | Project Tips slide 11 and the clarification |
| A12 | Launch site altitude 150 m MSL | `Launch.site_altitude` | Approximate field elevation |
| A13 | Rail elevation 87°, tilted east; rail length 10 m | `Launch` | Guess; needed so the pitch dynamics are excited |
| A14 | The 35 km target is measured **above MSL** | `SimSettings.target_altitude` | Not specified |
| A15 | Flat Earth with altitude-varying gravity and Earth Coriolis in the plane | `dynamics.py` | Adequate for ≤ 50 km altitude and a few km of downrange |
| A16 | C_Nα and X_cp are constant (subsonic Barrowman), with no Mach correction | `aero.py` | The lecture equations are subsonic |
| A17 | Pitch damping comes from the fins only | `AeroOptions.damping_components` | Barrowman eq. 3-115 |
| A18 | Axial force = zero-lift drag (C_A ≈ C_D0); no induced drag beyond the normal force | `dynamics.py` | Valid for small α |

---

## 4. Potentially wrong or missing information

These are the items most likely to change the answer. They are listed roughly from most to least important.

1. **Propellant location (A8): this decides stability.** With the assumed tanks forward of the dry CG, the CG moves aft by 0.68 m during the burn and passes the CP about 10 s after liftoff. The nominal run then tumbles at about 14 s, reaches a maximum of Mach 1.18, and peaks at about **4.9 km**. If the propellant is actually aft of the dry CG, the rocket gets *more* stable as it burns. **The team needs to confirm which table entries are LOX and RP-1.**
2. **Liftoff static margin is only +0.51 cal**, even before the propellant question. Typical sounding-rocket designs use 1–2 cal. Barrowman also leaves out body lift at angle of attack, which moves the CP forward and makes the real margin smaller still.
3. **Drag model uncertainty decides the 35 km question.** In a diagnostic run with the CP moved 1 m aft (stable for the whole flight):
   - apogee is about **20.2 km** with the drag model, against **47.5 km** with no drag;
   - burnout comes at 7.7 km and 639 m/s;
   - the maximum is Mach 2.07 and 111 kPa dynamic pressure.

   So whether the rocket reaches 35 km depends heavily on C_D. The fin leading-edge term is driven by the guessed 1 cm thickness (A7) and is a large share of the supersonic drag. Use `cd_scale` to study sensitivity.
4. **Fin geometry (A2–A4).** The fins supply about 90 % of C_Nα. The figure is low-resolution and not to scale; small reading errors shift the CP a lot.
5. **Boattail term (A5).** It contributes −1.22 to C_Nα and pulls the CP forward. Some codes skip it or treat it differently. Setting `include_boattail_lift=False` moves X_cp to about 5.16 m, but the burnout CG is still behind that.
6. **No supersonic correction to C_Nα.** Fin lift changes above Mach 1; supersonic thin-airfoil theory gives about +20 % at M 2.5. The nose and body CP also move with Mach. This matters once the vehicle is stable and goes supersonic.
7. **I_yy is from point masses only (A10).** This probably underestimates the inertia of the distributed shell, which affects pitch frequency and gust response.
8. **The 35 km reference (A14)** could be MSL or above the launch site; the difference is 150 m.
9. **Launch rail angle and length (A13)** are invented, and the rail angle directly sets the downrange position at 35 km. The team should pick and justify values. The rail angle could also be a Monte Carlo variable.
10. **"Coriolis effect" in the clarification.** It most likely means the Earth Coriolis term, which is implemented. In variable-mass rocket dynamics the same phrase also refers to jet damping, which is implemented too. Both have on/off switches.
11. **Latitude:** the code uses 30.2837° N; the clarification says 30.28°. The difference is negligible.
12. **Gust sign convention:** in this code `w_g` is positive along `n_b`, which is the **opposite** of aircraft body +z (down). Gust models built from the Project Tips equations must flip the sign (see `disturbances.py`).

---

## 5. Verification done

| Check | Result |
|---|---|
| Nozzle numbers against the professor's hints | ṁ = 7.15 kg/s (5–10 ✓), Isp = 221 s (200–250 ✓), choked-throat ṁ agrees |
| Coriolis direction (vertical launch, no wind) | Drifts about 155 m **west** by apogee ✓ (the sign of −2Ω cos L v_h is correct) |
| Weathercocking (vertical launch, 10 m/s wind toward east) | Rocket pitches toward the **west**, into the wind ✓ |
| Stable configuration (CP moved 1 m aft) | α stays below 0.5° during the burn and grows only near apogee, where V is small ✓ |
| Drag coefficient magnitude | C_D0 of about 0.3–0.5, typical for sounding rockets ✓ |

**Not yet done:** a time-step convergence study (dt = 0.005 against 0.001) and a comparison with OpenRocket or RASAero for the same geometry.

---

## 6. What is left

### Must do (required by the assignment)

- [ ] **Resolve the propellant location and stability issue** (section 4, items 1–2) with the team. If the rocket really is unstable, that is itself a finding for the report.
- [ ] **(a) Turbulence model.** Implement it as a `Disturbance` subclass in `disturbances.py`:
  - u_g and w_g as Ornstein–Uhlenbeck processes, using the exact exponential update from Project Tips slide 10, which stays stable as V grows;
  - q_g as a filter on the rate of change of w_g, using the vehicle length (8 m) as the length scale `b`, per the clarification;
  - return `Gust(u_g, w_g, q_g)` from `step()`; mind the w_g sign (4.12).
- [ ] **(b) Parametric turbulence level.** σ_u, σ_w, L_u and L_w as functions of altitude and airspeed (for example a MIL-STD-1797 / Dryden altitude schedule with a light / moderate / severe intensity parameter). `FlightCondition` already supplies altitude, airspeed, Mach and density.
- [ ] **(c) Monte Carlo.** The README has a template loop. Things to disperse:
  - every mass ±0.1 kg and every location ±2 mm;
  - every dimension ±2 mm (fin chords, semispan, lengths);
  - any uncertain parameters chosen by the team (`cd_scale`, `cna_scale`, `cp_shift`, `thrust_misalignment`, rail angle, γ, T_c);
  - the turbulence random seed, via `rng`.
- [ ] **Outputs required by the clarification:**
  - the probability of reaching 35 km (`res.events["reached_target"]`);
  - the east–west location at 35 km (`res.events["target_x"]`) as a mean with a 95 % (2σ) bound, relative to the launch site.
- [ ] **(d) Report,** at most 10 pages.

### Should do (model fidelity)

- [ ] Time-step convergence check, and a check that results don't depend on dt once gusts are added.
- [ ] Mach-dependent C_Nα and CP (at least for the fins), or a table from OpenRocket or RASAero.
- [ ] Review the drag model, or replace it with a C_D(M) table from OpenRocket or RASAero for this geometry.
- [ ] Add distributed shell inertia to I_yy (for example, a thin cylinder for the body tube).
- [ ] Decide whether to keep jet damping and Eötvös (both small) and document the choice in the report.
- [ ] Optionally add a steady wind profile (for example a jet-stream shape like lecture W11-L02 slide 11) through `Gust.wind_east`.

### Nice to have

- [ ] Run the Monte Carlo in parallel (`multiprocessing`); each run is independent and takes about 2 s.
- [ ] Unit tests: atmosphere against US76 tables, nozzle values, mass properties against a hand calculation, a Barrowman example from the references.
- [ ] Save results as CSV or `.npz` so the report figures can be regenerated.
