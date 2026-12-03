# Rocket Project — ASE 367K Flight Dynamics (Fall 2026)

Team term project for **ASE 367K Flight Dynamics**, UT Austin (Dept. of Aerospace Engineering & Engineering Mechanics).
We are doing **Option 2 – Acme Rocket Company**: a Monte Carlo study of how atmospheric turbulence affects the trajectory of the TREL rocket.

**Due:** Monday 2026-12-07, 11:59 pm via Canvas
**Assignment handout:** [`docs/ASE 367K-15720 Term Project.pdf`](docs/ASE%20367K-15720%20Term%20Project.pdf)

## Tasks

- [ ] **(a)** Build an atmospheric turbulence model from the information provided by Dr. Andrew Kendall.
- [ ] **(b)** Develop a parametric scheme for turbulence level as a function of **altitude and flight speed**.
- [ ] **(c)** Run Monte Carlo simulations (**rotating Earth**) to determine **whether and where** the rocket reaches **35 km altitude** when launched from the **half-line of Darrell K Royal–Texas Memorial Stadium**.
- [ ] **(d)** Write a report (**max 10 pages**) documenting the details and findings.

## Vehicle data (TREL rocket)

**Dimensions** (from Figure 1 of the handout; tolerance ±2 mm on every dimension):

| Feature | Value |
|---|---|
| Nose section length | 1.2 m |
| Body length | 6 m |
| Body diameter | 0.4 m |
| Fins | 4 fins; 0.8 m span, 0.8 m tip chord, 1.2 m root chord (read from figure; check against the handout) |
| Fin/aft dimensions | 0.7 m and 0.8 m (from figure) |
| Nozzle exit diameter | 0.25 m |

**Mass distribution** (measured from the aft end; location tolerance ±2 mm, mass tolerance ±0.1 kg):

| Location (m) | 0 | 0.3 | 0.7 | 1.1 | 1.2 | 2.2 | 2.3 | 2.9 | 3.1 | 3.3 | 3.4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mass (kg) | 0 | 20 | 25 | 25 | 20 | 25 | 70 | 1 | 10 | 15 | 1 |

| Location (m) | 4 | 4.2 | 4.3 | 4.9 | 6 | 6.5 | 6.7 | 6.9 | 7.1 | 7.6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mass (kg) | 20 | 120 | 1 | 50 | 5 | 1 | 5 | 5 | 10 | 10 |

Total listed mass: **439 kg**.

**Propulsion:**
- Sea-level static thrust: **15.5 kN**
- Nozzle optimized for perfect expansion at sea level
- Throat-to-exit area ratio: **25**

**Monte Carlo uncertainties:** ±2 mm on dimensions and mass locations, ±0.1 kg on each mass, plus turbulence.

## Repository layout

```
src/        Simulation code (dynamics, turbulence model, Monte Carlo driver)
data/       Input data (vehicle properties, atmosphere tables, turbulence parameters)
results/    Generated plots and Monte Carlo outputs
docs/       Assignment handout, references, and the final report
```

## Team

- Momid6
- Taseen05
- emibarcenas
