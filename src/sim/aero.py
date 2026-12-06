"""
aero.py - aerodynamic coefficients for the TREL rocket.

Normal force and center of pressure: Barrowman's equations as given in
lecture W11-L01 (slide 11). All C_N_alpha values are per radian and use
the body cross-section as the reference area. All positions are measured
from the nose tip.

Pitch damping: Barrowman thesis section 3.41. Each lifting component at
distance d from the CG sees a local angle of attack q*d/V, which gives

    M_damp = -qbar * S_ref * sum_i( CNa_i * d_i^2 ) * q / V
    (equivalently C_mq = -2 * sum_i CNa_i d_i^2 / L_ref^2)

Zero-lift drag: simplified component build-up after Barrowman thesis
chapter 4: skin friction, base drag, fin leading/trailing-edge drag and
nose wave drag. It is an estimate; replace cd0() with a table or CFD data
if the team gets better numbers.
"""
import math


class Aerodynamics:
    def __init__(self, params):
        g = params.geometry
        o = params.aero
        self.opts = o
        self.S_ref = g.ref_area
        self.d_ref = g.body_diameter
        self.L = g.total_length
        d = g.body_diameter

        comps = []   # (name, CNa, X from nose)

        # --- Nose -----------------------------------------------------------
        xn = 0.466 * g.nose_length if g.nose_shape == "ogive" else 0.666 * g.nose_length
        comps.append(("nose", 2.0, xn))

        # --- Boattail (transition 0.4 m -> 0.25 m) --------------------------
        if o.include_boattail_lift:
            dF, dR, LT, XP = d, g.boattail_aft_diameter, g.boattail_length, g.boattail_start_from_nose
            cn_t = 2.0 * ((dR / d) ** 2 - (dF / d) ** 2)
            r = dF / dR
            x_t = XP + LT / 3.0 * (1.0 + (1.0 - r) / (1.0 - r ** 2))
            comps.append(("boattail", cn_t, x_t))

        # --- Fins -----------------------------------------------------------
        CR, CT, S, XR, N = g.fin_root_chord, g.fin_tip_chord, g.fin_semispan, g.fin_sweep_le, g.n_fins
        R = d / 2.0
        XB = g.fin_root_le_from_nose
        LF = math.sqrt(S ** 2 + (XR + CT / 2.0 - CR / 2.0) ** 2)      # mid-chord line length
        interference = 1.0 + R / (S + R)
        cn_f = interference * (4.0 * N * (S / d) ** 2) / (1.0 + math.sqrt(1.0 + (2.0 * LF / (CR + CT)) ** 2))
        x_f = (XB + XR / 3.0 * (CR + 2.0 * CT) / (CR + CT)
               + (1.0 / 6.0) * ((CR + CT) - CR * CT / (CR + CT)))
        comps.append(("fins", cn_f, x_f))

        self.components = comps
        self.CNa = o.cna_scale * sum(c[1] for c in comps)
        self.Xcp = sum(c[1] * c[2] for c in comps) / sum(c[1] for c in comps) + o.cp_shift

        if o.damping_components == "fins":
            self._damp = [(cn_f, x_f)]
        else:
            self._damp = [(c[1], c[2]) for c in comps]

        # --- Geometry needed for drag --------------------------------------
        self.fineness = self.L / d
        r_aft = g.boattail_aft_diameter / 2.0
        slant = math.sqrt(g.boattail_length ** 2 + (R - r_aft) ** 2)
        A_wet_nose = 0.75 * math.pi * d * g.nose_length   # ogive ~ between cone (0.5) and cylinder (1.0)
        A_wet_body = math.pi * d * g.body_length
        A_wet_bt = math.pi * (R + r_aft) * slant
        self.A_wet_body = A_wet_nose + A_wet_body + A_wet_bt
        self.fin_area = 0.5 * (CR + CT) * S                    # planform area of one fin
        self.A_wet_fins = 2.0 * N * self.fin_area
        self.fin_mac = (2.0 / 3.0) * (CR + CT - CR * CT / (CR + CT))
        self.t_fin = g.fin_thickness
        self.fin_frontal = N * S * g.fin_thickness              # LE (and TE) frontal area
        self.A_base = math.pi * r_aft ** 2
        self.roughness = g.surface_roughness
        self.nose_fineness = g.nose_length / d
        self.A_nozzle_exit = math.pi * params.propulsion.exit_diameter ** 2 / 4.0

    # ------------------------------------------------------------------ lift
    def damping_sum(self, x_cg: float) -> float:
        """sum_i CNa_i * (X_i - x_cg)^2  [m^2], used for the pitch-damping moment."""
        return self.opts.cna_scale * sum(cn * (x - x_cg) ** 2 for cn, x in self._damp)

    # ------------------------------------------------------------------ drag
    @staticmethod
    def _base_cd(M: float) -> float:
        return 0.12 + 0.13 * M * M if M < 1.0 else 0.25 / M

    def cd0(self, M: float, Re: float, motor_on: bool) -> float:
        """Zero-lift (axial) drag coefficient on S_ref."""
        S = self.S_ref

        # Skin friction: turbulent flat plate, roughness limit, compressibility
        Re = max(Re, 1e4)
        cf_turb = 1.0 / (3.46 * math.log10(Re) - 5.6) ** 2
        cf_rough = 0.032 * (self.roughness / self.L) ** 0.2
        cf = max(cf_turb, cf_rough)
        cf *= (1.0 - 0.1 * M * M) if M < 1.0 else 1.0 / (1.0 + 0.15 * M * M) ** 0.58
        cd_fric = cf * ((1.0 + 1.0 / (2.0 * self.fineness)) * self.A_wet_body
                        + (1.0 + 2.0 * self.t_fin / self.fin_mac) * self.A_wet_fins) / S

        # Base drag (plume covers the nozzle exit while burning)
        A_b = self.A_base - (self.A_nozzle_exit if motor_on else 0.0)
        cd_base = self._base_cd(M) * max(A_b, 0.0) / S

        # Fin leading edge (rounded) and trailing edge (blunt)
        if M < 0.9:
            cd_le = (1.0 - M * M) ** -0.417 - 1.0
        elif M < 1.0:
            cd_le = 1.0 - 1.785 * (M - 0.9)
        else:
            cd_le = 1.214 - 0.502 / M ** 2 + 0.1095 / M ** 4
        cd_fin_edges = (cd_le + self._base_cd(M)) * self.fin_frontal / S

        # Nose wave drag: tangent-ogive curve from lecture W11-L01 slide 7 (4:1 nose),
        # scaled by (4 / fineness)^2 since wave drag ~ (d/L)^2
        if M < 0.85:
            cdn = 0.0
        elif M < 1.1:
            cdn = 0.066 * (M - 0.85) / 0.25
        elif M < 1.5:
            cdn = 0.066
        else:
            cdn = 0.066 * math.sqrt(1.5 / M)
        cd_nose = cdn * (4.0 / self.nose_fineness) ** 2

        return self.opts.cd_scale * (cd_fric + cd_base + cd_fin_edges + cd_nose)
