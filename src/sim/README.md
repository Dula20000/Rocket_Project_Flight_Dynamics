# TREL rocket 2D flight dynamics (ASE 367K term project, Option 2)

Nominal flight only: no turbulence and no Monte Carlo yet, but both have hooks.

Run with `python main.py` (needs numpy and matplotlib). Use `--no-show` to only save the plot and `--elev 85` to change the rail angle.

## Files

| File | Contents |
|---|---|
| `params.py` | Every input as dataclasses (geometry, mass table, propellant, nozzle, launch, physics switches, aero scale factors, integrator settings). Assumed values are marked `ASSUMED`. |
| `atmosphere.py` | US Standard Atmosphere 1976 (T, p, rho, a, mu). |
| `propulsion.py` | Nozzle solution (exit Mach, Ve, pc, mdot) and `T(h) = mdot Ve + (pe - pa) Ae`. |
| `mass_props.py` | Mass, CG and Iyy from the point-mass table as LOX/RP-1 drain. |
| `aero.py` | Barrowman C_Na and CP (nose, boattail, fins), fin pitch damping, zero-lift drag build-up. |
| `disturbances.py` | Wind and gust interface: the only file the turbulence work needs to touch. |
| `dynamics.py` | Equations of motion in the 2D east-up plane: rail phase, thrust, drag, normal force, gravity, Earth Coriolis, aero moment, pitch damping and jet damping. |
| `simulate.py` | Fixed-step RK4 driver and events (rail exit, burnout, 35 km crossing, apogee, impact), returning a `SimResult`. |
| `main.py` | Vehicle report, nominal run and plots. |

## Adding turbulence

Subclass `Disturbance` in `disturbances.py`:

- `reset(rng)` stores the random generator and zeroes the filter states.
- `step(t, dt, cond)` advances the O-U and gust filters by `dt` and returns `Gust(u_g, w_g, q_g, wind_east, wind_up)`.

`cond` gives you the altitude, airspeed, Mach and density, plus the vehicle length to use as `b` for the q gust. The gust is held constant over each RK4 step. Pay attention to the sign convention for `w_g` noted in the file.

## Adding Monte Carlo

```python
rng = np.random.default_rng(seed)
for k in range(N):
    p = RocketParams().copy()
    p.mass.mass += rng.uniform(-0.1, 0.1, p.mass.mass.size)
    p.mass.x_from_aft += rng.uniform(-0.002, 0.002, p.mass.mass.size)
    p.geometry.fin_root_chord += rng.uniform(-0.002, 0.002)
    # ... other tolerances, cd_scale, thrust_misalignment, etc.
    res = run_simulation(p, MyTurbulence(), rng)
    hit = res.events["reached_target"]; x35 = res.events.get("target_x")
```

Each run is independent and writes no global state, so the runs can also be parallelized.
