"""Build docs/EOM_and_Disturbances.pdf: every equation the simulation uses, with its course source.

    cd docs && python make_eom_pdf.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..", "src", "sim")
sys.path.insert(0, SIM)

from pdfdoc import Doc  # noqa: E402
from params import RocketParams  # noqa: E402
from dynamics import RocketModel  # noqa: E402
from simulate import run_simulation  # noqa: E402
from disturbances import DrydenTurbulence  # noqa: E402

p = RocketParams()
mdl = RocketModel(p)
E, A, MP = mdl.engine, mdl.aero, mdl.massprops
m0, xcg0, I0 = MP.at(MP.prop_total)
m1, xcg1, I1 = MP.at(0.0)
nom = run_simulation(p)
tur = run_simulation(p, DrydenTurbulence(p.turbulence.sigma_gust, p.turbulence.b_pitch),
                     np.random.default_rng(1))
mc_path = os.path.join(SIM, "mc_results.npz")
mc = np.load(mc_path) if os.path.exists(mc_path) else None

d = Doc(os.path.join(HERE, "EOM_and_Disturbances.pdf"),
        "ASE 367K Term Project, Option 2: TREL rocket EOMs and disturbances")

d.title("TREL Rocket: Equations of Motion and Disturbance Model",
        "ASE 367K Term Project, Option 2. Every equation used by src/sim, with its course source.")

d.p("The simulation integrates the full nonlinear 2D longitudinal rigid-body equations of the course "
    "(W07-L01 slide 4 with p = r = phi = 0) in the east-up plane at 30.28 deg N, with a rotating Earth, "
    "round-Earth gravity, a variable-mass rocket, Barrowman aerodynamics and Dryden turbulence entering "
    "as u - u_g, w - w_g, q - q_g. The linearized aircraft model (Project Tips slides 4-5) has the same "
    "structure; it is listed in Section 9 only for reference and is not what we integrate.")
d.p("Colour key: brown italic lines give the source of each equation. Red lines mark anything that is an "
    "assumption or is not printed in the course materials.", size=9, color="0.3")

d.h2("Sources used")
d.table([
    ("Tag", "Document"),
    ("[TP]", "ASE 367K Term Project handout, Option 2 (Figure 1, mass table, tolerances)"),
    ("[CL]", "Professor's clarifications (Project_extra_info.txt): nozzle data, fins, gusts, propellant, outputs"),
    ("[W05-L02]", "Lecture W05-L02, slide 18: vector derivative in a rotating frame"),
    ("[W07-L01]", "Lecture W07-L01, slide 4: nonlinear longitudinal equations of motion"),
    ("[W11-L01]", "Lecture W11-L01: Barrowman equations (slide 11), drag and dynamic pressure (slides 12-13), "
                  "aerodynamic force parameters (slide 28)"),
    ("[W11-L02]", "Lecture W11-L02, slide 37: round-Earth gravity model"),
    ("[W13-L01]", "Gust and Turbulence Modelling (Kendall): gusts subtracted from u,w,q; Dryden PSDs; discrete "
                  "Dryden filter; altitude schedule of L and sigma"),
    ("[W13-L02]", "Intro to Monte Carlo, ODE and SDE simulation (Kendall): uniform tolerances, Euler-Maruyama"),
    ("[PT]", "Final Project Tips (Kendall, W15-L01): slides 3-5 gusts in the EOMs, 8-9 gust filters, "
             "10 numerical stability, 11-12 rocket thrust"),
], [0.0, 0.85], size=8.4)

# ---------------------------------------------------------------- 1
d.h1("1. Frames and state vector")
d.p("Earth-fixed frame at the launch site (rotating with the Earth): x is east of the launch point, h is the "
    "altitude above mean sea level. Body axes follow the aircraft convention of W07-L01: x_b along the rocket "
    "axis toward the nose and z_b normal to it in the east-up plane, on the lower side. The pitch angle theta "
    "is measured from the east horizon to x_b (theta = 90 deg is vertical).")
d.eq(r"$\hat{x}_b = (\cos\theta,\ \sin\theta),\qquad \hat{z}_b = (\sin\theta,\ -\cos\theta)\qquad"
     r"\mathrm{in\ (east,\ up)}$")
d.eq(r"$\mathbf{s} = [\,x,\ h,\ u,\ w,\ \theta,\ q\,]^T$")
d.p("u and w are the Earth-relative velocity components on x_b and z_b; q is the pitch rate.")
d.flag("2D east-up plane only, as the clarification asks [CL]. Positions are flat-Earth east/up "
       "coordinates; Earth curvature enters only through g(h).")

# ---------------------------------------------------------------- 2
d.h1("2. Nonlinear longitudinal equations of motion")
d.p("W07-L01 slide 4 gives the body-axis force and moment equations:")
d.eq(r"$X = m(\dot u + qw - rv + g\sin\theta),\qquad Z = m(\dot w + pv - qu - g\cos\theta\cos\phi)$")
d.eq(r"$M = I_{yy}\dot q - I_{xz}(r^2 - p^2) - (I_{zz} - I_{xx})pr,\qquad q = \dot\theta\cos\phi + "
     r"\dot\psi\cos\theta\sin\phi$")
d.src("[W07-L01] slide 4")
d.p("For the 2D longitudinal problem p = r = v = phi = 0, so they reduce to the equations we integrate "
    "(the a_c terms are the Coriolis accelerations of Section 4):")
d.eq(r"$\dot u = \frac{X}{m} - q\,w - g\sin\theta + a_{c,x}$", "(2.1)")
d.eq(r"$\dot w = \frac{Z}{m} + q\,u + g\cos\theta + a_{c,z}$", "(2.2)")
d.eq(r"$\dot q = \frac{M}{I_{yy}},\qquad \dot\theta = q$", "(2.3)")
d.p("Position follows from rotating the body velocity into the east-up frame (W11-L02 slides 34-35, "
    "position rate = velocity):")
d.eq(r"$\dot x = u\cos\theta + w\sin\theta,\qquad \dot h = u\sin\theta - w\cos\theta$", "(2.4)")
d.p("X, Z, M are the thrust and aerodynamic forces and moment (Sections 5 and 7). Mass m and I_yy change with "
    "time as propellant burns (Section 6); the clarification asks for exactly this [CL]. We use F = m dv/dt "
    "with the instantaneous m, and the momentum flux of the exhaust is in the thrust T.")
d.flag("Variable-mass jet damping (-mdot l^2 q) is not in the course slides. It exists in the code as a switch "
       "(include_jet_damping) and is OFF by default.")
d.h2("Launch rail")
d.p("While the distance travelled along the rail is below the rail length, w = q = 0, theta is fixed and only "
    "(2.1) is integrated, with u_dot clipped at 0 so the rocket cannot slide back.")
d.flag(f"Rail elevation {p.launch.elevation_deg:.0f} deg toward east and rail length "
       f"{p.launch.rail_length:.0f} m are team choices; no value is given. The launch site altitude "
       f"{p.launch.site_altitude:.0f} m MSL is also assumed.")

# ---------------------------------------------------------------- 3
d.h1("3. Gravity")
d.eq(r"$g(h) = \frac{\mu}{r^2},\qquad r = R + h$", "(3.1)")
d.src("[W11-L02] slide 37 (round-Earth gravity model: -mu/r^3 r)")
d.p("In body axes gravity gives the -g sin(theta) and +g cos(theta) terms already in (2.1)-(2.2).")
d.flag(f"Numerical constants mu = {p.environment.earth_mu:.6e} m^3/s^2 and R = {p.environment.earth_radius:.0f} m "
       "are standard values; the slides give the formula but not the numbers. (Taseen's version used "
       "Somigliana gravity, which is not in the course and was replaced.)")

# ---------------------------------------------------------------- 4
d.h1("4. Rotating Earth: Coriolis acceleration")
d.p("W05-L02 slide 18 gives the derivative of a vector expressed in a rotating frame:")
d.eq(r"$\dot{\mathbf{h}}_I = \mathbf{H}^I_B\,\dot{\mathbf{h}}_B + \boldsymbol{\omega}_I\times\mathbf{h}_I$")
d.src("[W05-L02] slide 18")
d.p("Applying it to the position and then to the velocity of the rocket in the Earth frame (which rotates at "
    "Omega) gives the acceleration seen in the Earth frame:")
d.eq(r"$\mathbf{a}_{rel} = \frac{\mathbf{F}}{m} - 2\,\boldsymbol{\Omega}\times\mathbf{v}_{rel}"
     r" - \boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf{r})$", "(4.1)")
d.p("With Omega = Omega (0, cos L, sin L) in (east, north, up) and v = (x_dot, 0, h_dot):")
d.eq(r"$a_{c,E} = -2\Omega\cos L\ \dot h,\qquad a_{c,U} = +2\Omega\cos L\ \dot x$", "(4.2)")
d.eq(r"$a_{c,N} = -2\Omega\sin L\ \dot x\quad(\mathrm{out\ of\ plane,\ dropped})$")
d.eq(r"$a_{c,x} = a_{c,E}\cos\theta + a_{c,U}\sin\theta,\qquad a_{c,z} = a_{c,E}\sin\theta - a_{c,U}\cos\theta$",
     "(4.3)")
d.p("a_c,E is the lateral force from the vertical velocity that the clarification asks for [CL]. Dropping "
    "a_c,N follows the clarification (out-of-plane Coriolis can be neglected in 2D). L = 30.28 deg N.")
d.flag("Omega = 7.2921e-5 rad/s is a standard value (not printed in the slides). The centrifugal term "
       "Omega x (Omega x r) is about 0.03 m/s^2 and is neglected. The vertical Coriolis term a_c,U "
       "(Eotvos) is kept because it is in the same plane; it is small.")

# ---------------------------------------------------------------- 5
d.h1("5. Propulsion")
d.eq(r"$T(h) = \dot m V_e + (P_e - P_a(h))A_e$", "(5.1)")
d.src("[PT] slide 11")
d.p("Steady chamber: mdot, V_e and P_e are constant [PT slide 11]. The nozzle relations of [PT] slide 12 "
    "(NASA Rocket Thrust Summary) with the updated nozzle data of [CL] (D_e = 15.4 cm, D_t = 8.1 cm, gamma = 1.23, "
    "M = 23 g/mol, T_t = 2800 K, P_e = 101325 Pa, T(0) = 15.5 kN):")
d.eq(r"$\frac{A_e}{A^*} = \left(\frac{\gamma+1}{2}\right)^{-\frac{\gamma+1}{2(\gamma-1)}}"
     r"\frac{\left(1+\frac{\gamma-1}{2}M_e^2\right)^{\frac{\gamma+1}{2(\gamma-1)}}}{M_e}$", "(5.2)")
d.eq(r"$\frac{T_e}{T_t} = \left(1+\frac{\gamma-1}{2}M_e^2\right)^{-1},\quad"
     r"\frac{p_e}{p_t} = \left(1+\frac{\gamma-1}{2}M_e^2\right)^{-\frac{\gamma}{\gamma-1}},\quad"
     r"V_e = M_e\sqrt{\gamma R T_e}$", "(5.3)")
d.eq(r"$\dot m = \frac{T(0)}{V_e}\ \ (P_e = P_a(0)),\qquad \mathrm{check:}\ \ "
     r"\dot m = \frac{A^* p_t}{\sqrt{T_t}}\sqrt{\frac{\gamma}{R}}\left(\frac{\gamma+1}{2}\right)"
     r"^{-\frac{\gamma+1}{2(\gamma-1)}}$", "(5.4)")
d.src("[PT] slide 12; data from [CL]")
d.table([
    ("Quantity", "Value", "Note"),
    ("Area ratio A_e/A*", f"{E.area_ratio:.3f}", "[CL] gives 3.615"),
    ("Exit Mach M_e", f"{E.Me:.3f}", "supersonic root of (5.2)"),
    ("Exit velocity V_e", f"{E.Ve:.0f} m/s", ""),
    ("Chamber pressure p_t", f"{E.pc/1e5:.1f} bar", ""),
    ("Mass flow mdot", f"{E.mdot:.3f} kg/s", f"throat check {E.mdot_throat:.3f}; hint 5-10 kg/s"),
    ("Isp (sea level)", f"{E.isp_sl:.1f} s", "hint 200-250 s"),
    ("Propellant / burn time", f"{MP.prop_total:.0f} kg / {MP.burn_time:.2f} s", "70 kg fuel + 120 kg oxidizer [CL]"),
], [0.0, 2.2, 3.6])
d.flag("P_a(h) needs a standard atmosphere [PT slide 11 says 'a standard atmosphere model gives you the "
       "altitude dependent pressure']. The slides print only rho = 1.225 e^(-h/9042) (W11-L01 slide 28), "
       "which has no pressure, temperature or speed of sound. The code therefore uses the U.S. Standard "
       "Atmosphere 1976 (outside the slides) for P_a, rho, a, and Sutherland's law for viscosity (used only "
       "in the skin-friction drag).")

# ---------------------------------------------------------------- 6
d.h1("6. Mass, CG and pitch inertia")
d.p("Each entry of the mass table [TP] is a point mass, as the clarification allows [CL]. Positions are "
    "converted from 'distance from the aft end' to 'distance from the nose tip' (X = 8.0 m - x_aft). The fuel "
    "(70 kg at 2.3 m) and oxidizer (120 kg at 4.2 m) drain at the same fractional rate [CL]:")
d.eq(r"$m_i(t) = m_{i,dry} + \left(1 - \frac{\dot m\,t}{m_{prop}}\right)m_{i,prop},\qquad m = \sum m_i$", "(6.1)")
d.eq(r"$X_{cg} = \frac{\sum m_i X_i}{m},\qquad I_{yy} = \sum m_i\,(X_i - X_{cg})^2$", "(6.2)")
d.table([
    ("", "Mass", "X_cg from nose", "I_yy", "Static margin (X_cp - X_cg)/d"),
    ("Liftoff", f"{m0:.1f} kg", f"{xcg0:.3f} m", f"{I0:.0f} kg m^2", f"{(A.Xcp-xcg0)/A.d_ref:+.2f} cal"),
    ("Burnout", f"{m1:.1f} kg", f"{xcg1:.3f} m", f"{I1:.0f} kg m^2", f"{(A.Xcp-xcg1)/A.d_ref:+.2f} cal"),
], [0.0, 1.0, 2.0, 3.3, 4.6])
d.flag("Point masses only: the shell's own distributed inertia is not added. Overall length 8.0 m "
       "(1.2 nose + 6.0 body + 0.8 aft section) is read from Figure 1; whether the 8.0 m includes the "
       "nozzle is not stated.")

# ---------------------------------------------------------------- 7
d.h1("7. Aerodynamics")
d.h2("7.1 Air-relative states (gusts enter here)")
d.eq(r"$u_a = u - u_g,\qquad w_a = w - w_g,\qquad q_a = q - q_g$", "(7.1)")
d.eq(r"$V = \sqrt{u_a^2 + w_a^2},\qquad \alpha = \tan^{-1}(w_a/u_a),\qquad"
     r"\bar q = \frac{1}{2}\rho V^2,\qquad \mathcal{M} = V/a$", "(7.2)")
d.src("[W13-L01] 'gusts modify u,v,w,p,q,r ... by subtracting u_g ... r_g'; [PT] slide 3; "
      "[W11-L01] slides 13, 28")
d.h2("7.2 Barrowman normal-force slope and centre of pressure")
d.eq(r"$(C_N)_N = 2,\qquad X_N = 0.466\,L_N\ \ (\mathrm{ogive})$", "(7.3)")
d.eq(r"$(C_N)_T = 2\left[\left(\frac{d_R}{d}\right)^2 - \left(\frac{d_F}{d}\right)^2\right],\qquad"
     r"X_T = X_P + \frac{L_T}{3}\left[1 + \frac{1 - d_F/d_R}{1 - (d_F/d_R)^2}\right]$", "(7.4)")
d.eq(r"$(C_N)_F = \left[1 + \frac{R}{S+R}\right]\frac{4N\left(\frac{S}{d}\right)^2}"
     r"{1 + \sqrt{1 + \left(\frac{2L_F}{C_R + C_T}\right)^2}}$", "(7.5)")
d.eq(r"$X_F = X_B + \frac{X_R}{3}\frac{C_R + 2C_T}{C_R + C_T} + \frac{1}{6}\left[(C_R + C_T)"
     r" - \frac{C_R C_T}{C_R + C_T}\right]$", "(7.6)")
d.eq(r"$C_{N_\alpha} = (C_N)_N + (C_N)_T + (C_N)_F,\qquad \bar X = X_{cp} = "
     r"\frac{(C_N)_N X_N + (C_N)_T X_T + (C_N)_F X_F}{C_{N_\alpha}}$", "(7.7)")
d.src("[W11-L01] slide 11 (Barrowman equations)")
rows = [("Component", "C_N_alpha [1/rad]", "X from nose [m]")]
for name, cn, x in A.components:
    rows.append((name, f"{cn:.3f}", f"{x:.3f}"))
rows.append(("Total", f"{A.CNa:.3f}", f"X_cp = {A.Xcp:.3f}"))
d.table(rows, [0.0, 2.0, 4.0])
d.p("Reference area S = pi d^2/4 with d = 0.4 m. Fin semispan S = (0.8 sqrt(2) - 0.4)/2 = "
    f"{p.geometry.fin_semispan:.3f} m from the clarification that 0.8 m is drawn at 45 deg [CL].")
d.flag("Fin root chord 0.8 m, tip chord 0.7 m, root leading edge 1.2 m ahead of the body/aft-section joint, "
       "sweep X_R = 0.1 m and boattail length 0.4 m are readings of Figure 1, which is not dimensioned for "
       "them; they need team confirmation. C_N_alpha and X_cp are held constant (no Mach correction).")
d.h2("7.3 Forces")
d.eq(r"$X_{aero} = -\bar q\,S\,C_D(\mathcal{M}),\qquad Z_{aero} = -\bar q\,S\,C_{N_\alpha}\,\alpha$", "(7.8)")
d.eq(r"$X = T\cos\delta + X_{aero},\qquad Z = -T\sin\delta + Z_{aero}\qquad(\delta = 0\ \mathrm{nominal})$", "(7.9)")
d.src("[W11-L01] slide 12: D = C_D(M, alpha) A rho v^2 / 2; Barrowman C_N = C_N_alpha alpha")
d.flag("C_D(M, Re) is a zero-lift component build-up (skin friction, base drag, fin edge drag, nose wave drag) "
       "after Barrowman's report, which Project Tips slide 11 links and the clarification allows ('Cd informed "
       "by the Barrowman method or other documents'). The individual drag formulas are NOT printed on the "
       "slides. C_D is about 0.3 subsonic and 0.5 near Mach 1.2. Axial force is taken as the zero-lift drag "
       "(small alpha). delta (thrust misalignment) is a Monte Carlo hook, 0 by default.")
d.h2("7.4 Pitching moment and the stability derivatives")
d.p("The clarification asks to derive all stability derivatives from the locations of the lifting surfaces "
    "relative to the CG and from I_yy [CL]. Each component i (C_N_alpha,i at X_i) produces a normal force at "
    "its own location. Its local angle of attack is alpha plus the rotation-induced q_a (X_i - X_cg)/V (a nose-up rate moves the tail down, raising its local alpha), so "
    "summing the moments about the CG gives:")
d.eq(r"$M = -\bar q S C_{N_\alpha}\,\alpha\,(X_{cp} - X_{cg})\ -\ \bar q S\left[\sum_i C_{N_\alpha,i}"
     r"(X_i - X_{cg})^2\right]\frac{q_a}{V}$", "(7.10)")
d.eq(r"$C_{m_\alpha} = -C_{N_\alpha}\frac{X_{cp} - X_{cg}}{d},\qquad"
     r"C_{m_q} = -\frac{2}{d^2}\sum_i C_{N_\alpha,i}(X_i - X_{cg})^2\quad(\mathrm{per}\ qd/2V)$", "(7.11)")
d.p("A positive static margin (X_cp > X_cg) gives C_m_alpha < 0 (weathercock stability, [W11-L01] static "
    "margin slides). Pitch damping uses q_a = q - q_g, so the pitch gust acts through C_m_q exactly as in "
    "the [PT] slide 4 moment equation.")
d.flag("This damping derivation is our own derivation from the clarification's instruction; the slides do not "
       "print a rocket C_m_q formula. All three Barrowman components are summed (damping_components='all'). "
       "The M_alpha_dot term of PT slide 4 is not modelled (Barrowman gives no alpha_dot derivative).")

# ---------------------------------------------------------------- 8
d.h1("8. Turbulence (disturbance) model")
d.h2("8.1 Dryden spectra")
d.eq(r"$\Phi_u(\Omega) = \sigma_u^2\frac{2L_u}{\pi}\frac{1}{1 + (L_u\Omega)^2},\qquad"
     r"\Phi_w(\Omega) = \sigma_w^2\frac{L_w}{\pi}\frac{1 + 3(L_w\Omega)^2}{[1 + (L_w\Omega)^2]^2}$", "(8.1)")
d.src("[W13-L01] Dryden turbulence slide; Omega = omega / V")
d.p("Following [W13-L01] ('an even more simplified filtering scheme found in MIL-F-8785C'), each of u_g and "
    "w_g is generated as a first-order Ornstein-Uhlenbeck process.")
d.h2("8.2 Discrete gust updates")
d.p("Euler-Maruyama form given in the slides (time step h, independent N(0,1) draws):")
d.eq(r"$u_g(t+h) = \left(1 - \frac{V h}{L_u}\right)u_g(t) + \sigma_u\sqrt{\frac{2Vh}{L_u}}\,N(0,1)$", "(8.2)")
d.eq(r"$w_g(t+h) = \left(1 - \frac{V h}{L_w}\right)w_g(t) + \sigma_w\sqrt{\frac{2Vh}{L_w}}\,N(0,1)$", "(8.3)")
d.src("[W13-L01] discrete Dryden filter; [PT] slide 8")
d.p("The rocket speed reaches about 700 m/s, so Vh/L grows and (8.2)-(8.3) can go unstable; [PT] slide 10 "
    "says to use the exact linear solution instead. The code uses:")
d.eq(r"$u_g(t+h) = e^{-\frac{V}{L_u}h}\,u_g(t) + \sigma_u\sqrt{1 - e^{-2\frac{V}{L_u}h}}\ N(0,1)$"
     r"$\quad(\mathrm{same\ for}\ w_g)$", "(8.4)")
d.src("[PT] slide 10 (exact exponential solution)")
d.flag("The exact formula printed on PT slide 10 is sigma_u sqrt[(1 - e^(-2Vh/L)) / (2V/L)] N(0,1). That "
       "expression does not reduce to the slide 8 Euler form for small h (it gives variance sigma^2 h instead "
       "of sigma^2 2Vh/L) and has units of m. Equation (8.4) is the version that keeps the stationary "
       "variance sigma^2 and reduces to (8.2) for small h. Please double-check this reading with the TA.")
d.p("Pitch-rate gust: a filter on the rate of change of w_g, with length scale b = rocket length = 8 m [CL]:")
d.eq(r"$q_g(t+h) = \left(1 - \frac{\pi V}{4b}h\right)q_g(t) - \frac{\pi}{4b}\left(w_g(t) - w_g(t-h)\right)$",
     "(8.5)")
d.src("[PT] slide 9; b = vehicle length from [CL]; w_g(t-h) = 0 on the first step")
d.p("With c = pi V / 4b, the code applies the same exact-solution idea as [PT] slide 10:")
d.eq(r"$q_g(t+h) = e^{-ch}q_g(t) - \frac{\pi}{4b}\,\frac{1 - e^{-ch}}{ch}\,\left(w_g(t) - w_g(t-h)\right)$",
     "(8.6)")
d.flag("(8.6) is our exact discretization of the slide 9 filter (it assumes w_g changes linearly over a step); "
       "it reduces to (8.5) for small ch. At V = 700 m/s, ch = 0.34 per 5 ms step, so the plain Euler form "
       "would be noticeably off.")
d.h2("8.3 Turbulence level versus altitude and speed (task b)")
d.p("Altitude schedule from [W13-L01] (h is height above ground in feet):")
d.eq(r"$h \leq 1000\,\mathrm{ft}:\ L_w = h,\quad L_u = \frac{h}{(0.177 + 0.000823h)^{1.2}},\quad"
     r"\sigma_w = \sigma_{gust},\quad \sigma_u = \frac{\sigma_w}{(0.177 + 0.000823h)^{0.4}}$", "(8.7)")
d.eq(r"$h \geq 2000\,\mathrm{ft}:\ L_u = L_w = 1750\,\mathrm{ft},\qquad \sigma_u = \sigma_w = \sigma_{gust}$",
     "(8.8)")
d.p("Between 1000 and 2000 ft the slide says to interpolate; the code interpolates linearly in h. Flight "
    "speed enters through V in every update (8.4)-(8.6): the gust time constant is L/V, so the faster the "
    "rocket, the faster it sees the turbulence change.")
d.src("[W13-L01] last Dryden slide")
d.flag(f"sigma_gust (the turbulence intensity) has NO numeric value anywhere in the course materials. It is a "
       f"free parameter, default {p.turbulence.sigma_gust} m/s, to be swept or sampled in the Monte Carlo. "
       "Above 2000 ft the schedule keeps sigma and L constant all the way to apogee; the effect fades only "
       "because rho, and with it q_bar, drops. A 10 ft floor on h keeps L > 0 on the pad.")
d.h2("8.4 Where the gusts enter")
d.p("Gusts are sampled once per time step and held constant over the four RK4 stages. They change the "
    "aerodynamic forces and moment only, through u_a, w_a, alpha and q_a in (7.1)-(7.10). The inertial states "
    "u, w, q, theta, x, h are not modified directly, as on [PT] slides 3-4.")

# ---------------------------------------------------------------- 9
d.h1("9. Relation to the linearized (airplane) model")
d.p("[PT] slides 4-5 and the Eq. 6.17 form in [W13-L01] linearize the same equations about a trim "
    "condition u_1, with gusts as a second input:")
d.eq(r"$\Delta\dot u = \frac{\Delta X}{m} - g\cos\theta_1\Delta\theta,\qquad"
     r"u_1\Delta\dot\alpha = \frac{\Delta Z}{m} + u_1\Delta q - g\sin\theta_1\Delta\theta,\qquad"
     r"\Delta\dot q = \frac{\Delta M}{I_{yy}}$", "(9.1)")
d.eq(r"$\frac{\Delta M}{I_{yy}} = (M_u + M_{T_u})\Delta u_a + (M_\alpha + M_{T_\alpha})\Delta\alpha_a"
     r" + M_q\Delta q_a + M_{\dot\alpha}\Delta\dot\alpha_a,\quad \Delta\alpha_a = \Delta\alpha - \frac{w_g}{u_1}$",
     "(9.2)")
d.src("[PT] slides 3-5")
d.p("A rocket has no trim point: speed, mass, I_yy, rho and Mach change through the whole flight. So the "
    "simulation integrates the nonlinear equations (2.1)-(2.4) directly, with the same gust entry "
    "(u - u_g, alpha - w_g/V, q - q_g). Linearizing (7.10) about alpha = 0 gives back M_alpha and M_q of (9.2) "
    "with M_alpha = q_bar S d C_m_alpha / I_yy and M_q = q_bar S d^2 C_m_q / (2 V I_yy).")

# ---------------------------------------------------------------- 10
d.h1("10. Numerical integration")
d.bullets([
    "Classical 4th-order Runge-Kutta, fixed step h = 5 ms; the step is shortened to land exactly on burnout "
    "([W13-L02]: Euler error and stability; Runge-Kutta for better convergence).",
    "Gusts use the exact exponential updates (8.4), (8.6), which are stable for any V h / L ([PT] slide 10).",
    "[PT] slide 10 also suggests a semi-exact pitch-damping update when damping is fast. Here the damping "
    "rate q_bar S d^2 |C_m_q| / (2 V I_yy) is at most about 0.84 1/s, far below 1/h = 200 1/s, so RK4 is stable "
    "without it.",
    "Convergence check (nominal, no gusts): h = 5 ms and h = 1 ms give apogees within 0.1 m.",
    "Independent check: the original Earth-frame (vx, vh) formulation and the body-axis (u, w) EOMs give the "
    "same calm-air apogee to 0.1 m (26605.7 m vs 26605.7 m apogee, 4940.4 m vs 4940.5 m east) with the same inputs.",
    "Coriolis check: a vertical launch drifts 217 m WEST by apogee with Coriolis on and 0 m with it off, "
    "the direction -2 Omega x v predicts for a climbing rocket.",
    "The gust generator is refreshed with the current airspeed every step, independent of how often output "
    "is stored.",
    "Events (rail exit, burnout, 35 km crossing, apogee where h_dot = 0, impact) are found by linear "
    "interpolation between steps. Runs stop at apogee by default.",
])

# ---------------------------------------------------------------- 11
d.h1("11. Changes made to the previous (Taseen) code")
d.table([
    ("Item", "Before", "Now", "Why"),
    ("Propellant entries", "120 kg at 4.2 m + 50 kg at 4.9 m (guessed)",
     "70 kg fuel at 2.3 m + 120 kg oxidizer at 4.2 m", "Given in [CL]"),
    ("Stability", "Margin +0.51 -> -1.19 cal; tumbled at ~14 s",
     f"Margin {(A.Xcp-xcg0)/A.d_ref:+.2f} -> {(A.Xcp-xcg1)/A.d_ref:+.2f} cal; stable", "follows from the fix above"),
    ("EOM form", "Earth-frame vx, vh", "Body axes u, w (W07-L01 slide 4)", "match the course EOMs"),
    ("Gravity", "Somigliana + inverse square", "mu/r^2", "[W11-L02] slide 37"),
    ("Pitch damping", "fins only", "all lifting components", "[CL] stability-derivative instruction"),
    ("Jet damping", "on", "off (switch kept)", "not in the slides"),
    ("Turbulence", "interface only", "Dryden O-U u_g, w_g + q_g filter", "[W13-L01], [PT] 8-10"),
    ("Monte Carlo", "template only", "montecarlo.py with tolerances and apogee histograms", "[TP], [CL] 12/4"),
], [0.0, 1.35, 3.25, 5.15], size=8.0)

# ---------------------------------------------------------------- 12
d.h1("12. Current results")
e, et = nom.events, tur.events
d.table([
    ("Case", "Burnout h / V", "Max Mach", "Apogee", "East at apogee", "35 km?"),
    ("Nominal, calm", f"{e['burnout_altitude']/1e3:.2f} km / {e['burnout_speed']:.0f} m/s",
     f"{nom.diag['mach'].max():.2f}", f"{e['apogee_altitude']/1e3:.2f} km", f"{e['apogee_x']:.0f} m",
     "yes" if e["reached_target"] else "no"),
    (f"Dryden, sigma_gust = {p.turbulence.sigma_gust} m/s, seed 1",
     f"{et['burnout_altitude']/1e3:.2f} km / {et['burnout_speed']:.0f} m/s",
     f"{tur.diag['mach'].max():.2f}", f"{et['apogee_altitude']/1e3:.2f} km", f"{et['apogee_x']:.0f} m",
     "yes" if et["reached_target"] else "no"),
], [0.0, 1.75, 3.25, 4.0, 4.9, 5.95], size=8.2)
levels = [(1.0, "light"), (3.0, "moderate"), (6.0, "severe")]
RES = os.path.join(HERE, "..", "results")
if all(os.path.exists(os.path.join(RES, f"mc_sigma{s:g}.npy")) for s, _ in levels):
    rows = [("sigma_gust", "N", "P(35 km)", "East at apogee: mean [95%]", "Apogee: mean [95%]")]
    for s, nm in levels:
        o = np.load(os.path.join(RES, f"mc_sigma{s:g}.npy"))
        x, hh = o[:, 0], o[:, 1] / 1e3
        rows.append((f"{s:g} m/s ({nm})", str(len(o)), f"{o[:, 2].mean():.3f}",
                     f"{x.mean()/1e3:.2f} km [{np.percentile(x, 2.5)/1e3:.2f}, {np.percentile(x, 97.5)/1e3:.2f}]",
                     f"{hh.mean():.2f} km [{np.percentile(hh, 2.5):.2f}, {np.percentile(hh, 97.5):.2f}]"))
    d.p("Monte Carlo with the handout tolerances (masses +/-0.1 kg, positions and dimensions +/-2 mm, uniform) "
        "and an independent turbulence realisation per run. The three sigma_gust values are assumed levels.")
    d.table(rows, [0.0, 1.45, 1.9, 2.7, 4.75], size=8.2)
    for f in ("fig_c_mc_sigma3.png", "fig_c_trajectories.png", "fig_c_map_moderate.png"):
        if os.path.exists(os.path.join(RES, f)):
            d.image(os.path.join(RES, f), 6.7)
elif mc is not None:
    xa, ha = mc["x_apogee"], mc["h_apogee"]
    d.p(f"Monte Carlo (N = {int(mc['n'])}, tolerances of [TP], sigma_gust = {float(mc['sigma_gust'])} m/s): "
        f"P(reach 35 km) = {mc['reached'].mean():.2f}. East position at apogee: mean {xa.mean():.0f} m, 95 % "
        f"[{np.percentile(xa, 2.5):.0f}, {np.percentile(xa, 97.5):.0f}] m. Apogee altitude: mean "
        f"{ha.mean()/1e3:.2f} km, 95 % [{np.percentile(ha, 2.5)/1e3:.2f}, {np.percentile(ha, 97.5)/1e3:.2f}] km.")
    img = os.path.join(SIM, "mc_apogee.png")
    if os.path.exists(img):
        d.image(img, 6.7)
d.p("With the given nozzle data and this drag model the rocket does not reach 35 km. The professor's 12/4 "
    "update anticipates this and asks for the apogee histograms instead.")

# ---------------------------------------------------------------- 13
d.h1("13. Open items that need the team")
d.bullets([
    "Figure 1 labels: which of 1.2 m, 0.8 m and 0.7 m are the fin root chord, tip chord and leading-edge "
    "position. Nothing in the materials says; the fins supply about 90 % of C_N_alpha, so this moves X_cp.",
    "Launch rail angle and length: no value is given anywhere (87 deg toward east, 10 m used).",
    "Whether the 8.0 m length includes the nozzle: not stated (assumed yes).",
    "sigma_gust: no number is given; pick a light / moderate / severe set and report each.",
    "The PT slide 10 exact O-U formula (see 8.2): confirm the reading.",
    "Drag coefficient: the build-up is the largest single driver of apogee; consider a C_D sweep in the "
    "Monte Carlo (cd_scale).",
])

d.close()
print("wrote EOM_and_Disturbances.pdf")
