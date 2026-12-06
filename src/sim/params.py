"""
params.py - every input to the TREL rocket simulation lives here.

All inputs are plain numbers in dataclasses so that a future Monte Carlo
driver can do:

    p = RocketParams()            # nominal vehicle
    p2 = p.copy()                 # independent copy
    p2.geometry.fin_root_chord += rng.uniform(-0.002, 0.002)
    p2.mass.mass[5] += rng.uniform(-0.1, 0.1)
    result = run_simulation(p2, ...)

Values marked ASSUMED are not given in the project statement and should
be confirmed by the team (or turned into Monte Carlo variables).

Units: SI throughout (m, kg, s, N, Pa, K, rad unless the name says _deg).
"""
from dataclasses import dataclass, field
import copy

import numpy as np


# --------------------------------------------------------------------------
# Geometry (Figure 1 of the project statement + clarification screenshot)
# --------------------------------------------------------------------------
@dataclass
class Geometry:
    # Axial layout, nose tip -> aft: 1.2 m nose, 6.0 m body, 0.8 m aft section
    nose_length: float = 1.2
    body_length: float = 6.0
    aft_length: float = 0.8              # boattail + nozzle section
    body_diameter: float = 0.4           # also the aerodynamic reference diameter
    nose_shape: str = "ogive"            # "ogive" or "cone" (sets Barrowman X_N)

    # Boattail: tapers 0.4 m -> 0.25 m inside the 0.8 m aft section
    boattail_length: float = 0.4         # ASSUMED (figure not to scale)
    boattail_aft_diameter: float = 0.25

    # Fins: 4 fins in an X (45 deg) layout
    n_fins: int = 4
    fin_root_chord: float = 0.8
    fin_tip_chord: float = 0.7
    fin_span_projected: float = 0.8      # tip-to-tip as drawn in the 45 deg view
    fin_root_le_from_body_aft: float = 1.2   # root LE is 1.2 m forward of body/aft-section joint
    fin_sweep_le: float = 0.1            # ASSUMED X_R: tip LE 0.1 m behind root LE (TEs aligned)
    fin_thickness: float = 0.01          # ASSUMED, used for drag only

    surface_roughness: float = 20e-6     # ASSUMED (painted metal), used for skin friction only

    # ---- derived quantities ------------------------------------------------
    @property
    def total_length(self) -> float:
        return self.nose_length + self.body_length + self.aft_length

    @property
    def ref_area(self) -> float:
        return np.pi * self.body_diameter ** 2 / 4.0

    @property
    def fin_tip_to_tip(self) -> float:
        # Clarification: multiply the 0.8 m by sqrt(2) for the true tip-to-tip span
        return self.fin_span_projected * np.sqrt(2.0)

    @property
    def fin_semispan(self) -> float:
        # Exposed span of ONE fin, measured from the body surface (Barrowman's S)
        return 0.5 * (self.fin_tip_to_tip - self.body_diameter)

    @property
    def fin_root_le_from_nose(self) -> float:
        # Barrowman's X_B
        return self.nose_length + self.body_length - self.fin_root_le_from_body_aft

    @property
    def boattail_start_from_nose(self) -> float:
        # Barrowman's X_P for the transition
        return self.nose_length + self.body_length


# --------------------------------------------------------------------------
# Mass distribution (table in the project statement, measured from the AFT end)
# --------------------------------------------------------------------------
_X_AFT = [0, 0.3, 0.7, 1.1, 1.2, 2.2, 2.3, 2.9, 3.1, 3.3, 3.4,
          4, 4.2, 4.3, 4.9, 6, 6.5, 6.7, 6.9, 7.1, 7.6]
_MASS = [0, 20, 25, 25, 20, 25, 70, 1, 10, 15, 1,
         20, 120, 1, 50, 5, 1, 5, 5, 10, 10]


@dataclass
class MassModel:
    x_from_aft: np.ndarray = field(default_factory=lambda: np.array(_X_AFT, float))
    mass: np.ndarray = field(default_factory=lambda: np.array(_MASS, float))
    # Entries of the table that are propellant and drain during the burn.
    # GIVEN (professor's propellant clarification, Project_extra_info.txt):
    #   fuel     = 70 kg at 2.3 m from the aft end  -> index 6
    #   oxidizer = 120 kg at 4.2 m from the aft end -> index 12
    # Both drain in proportion (fixed mixture ratio), as the clarification says.
    propellant_indices: tuple = (6, 12)


# --------------------------------------------------------------------------
# Propulsion (updated nozzle parameters from the clarification screenshot)
# --------------------------------------------------------------------------
@dataclass
class Propulsion:
    exit_diameter: float = 0.154
    throat_diameter: float = 0.081
    gamma: float = 1.23
    molecular_weight: float = 23.0       # g/mol
    chamber_temperature: float = 2800.0  # effective chamber temperature, K
    exit_pressure: float = 101325.0      # perfectly expanded at sea level
    sea_level_thrust: float = 15500.0
    nozzle_efficiency: float = 1.0       # multiplies exit velocity
    thrust_misalignment: float = 0.0     # rad, + tilts thrust toward the body +normal (MC hook)


# --------------------------------------------------------------------------
# Launch site and launch conditions
# --------------------------------------------------------------------------
@dataclass
class Launch:
    latitude_deg: float = 30.2837        # DKR-Texas Memorial Stadium, 50-yard line
    longitude_deg: float = -97.7326
    site_altitude: float = 150.0         # m above MSL, ASSUMED (approx. field elevation)
    elevation_deg: float = 87.0          # rail angle above horizontal, ASSUMED
    azimuth: str = "east"                # "east" -> tilts toward +x, "west" -> toward -x
    rail_length: float = 10.0            # m, ASSUMED


# --------------------------------------------------------------------------
# Physical environment switches
# --------------------------------------------------------------------------
@dataclass
class Environment:
    earth_rate: float = 7.2921159e-5     # rad/s, Earth rotation rate Omega (constant, not in slides)
    earth_radius: float = 6378137.0      # m, R in g = mu/(R+h)^2 (W11-L02 slide 37; value not in slides)
    earth_mu: float = 3.986004418e14     # m^3/s^2, mu in g = mu/r^2 (W11-L02 slide 37; value not in slides)
    include_earth_coriolis: bool = True  # -2 Omega x v (W05-L02 slide 18 rotating-frame derivative)
    # Variable-mass jet damping is NOT in the course slides -> off by default (kept as a switch only).
    include_jet_damping: bool = False


# --------------------------------------------------------------------------
# Aerodynamic model options (scale factors are convenient Monte Carlo hooks)
# --------------------------------------------------------------------------
@dataclass
class AeroOptions:
    include_boattail_lift: bool = True   # Barrowman transition term (negative C_N)
    # Pitch damping from every lifting component's local alpha = q*d/V (clarification:
    # "derive all the aerodynamic stability derivatives from the locations of lift
    # generating surfaces relative to the center of mass"). "fins" keeps only the fins.
    damping_components: str = "all"
    cd_scale: float = 1.0                # multiplies zero-lift drag coefficient
    cna_scale: float = 1.0               # multiplies total normal-force slope
    cp_shift: float = 0.0                # m, added to center of pressure (+ = aft)


# --------------------------------------------------------------------------
# Integrator / run settings
# --------------------------------------------------------------------------
@dataclass
class Turbulence:
    """Dryden / O-U turbulence (W13-L01 Dryden slides, Project Tips slides 8-10).

    sigma_gust is the turbulence level: sigma_w = sigma_gust. The course gives
    NO numeric value for it, so it is a free parameter (ASSUMED) to sweep or to
    sample in the Monte Carlo. Length scales L_u, L_v, L_w and the sigma_u/sigma_w
    ratio come from the W13-L01 altitude schedule.
    """
    sigma_gust: float = 1.5              # m/s, ASSUMED (no number in the course materials)
    b_pitch: float = 8.0                 # m, length scale b for the q gust = rocket length (clarification)
    enabled: bool = True


@dataclass
class SimSettings:
    dt: float = 0.005                    # s, fixed RK4 step (gusts are held over a step)
    t_max: float = 600.0                 # s, hard stop
    stop_at: str = "apogee"              # "apogee" or "impact"
    target_altitude: float = 35000.0     # m above MSL, crossing is recorded
    record_every: int = 1                # store every n-th step


@dataclass
class RocketParams:
    geometry: Geometry = field(default_factory=Geometry)
    mass: MassModel = field(default_factory=MassModel)
    propulsion: Propulsion = field(default_factory=Propulsion)
    launch: Launch = field(default_factory=Launch)
    environment: Environment = field(default_factory=Environment)
    aero: AeroOptions = field(default_factory=AeroOptions)
    turbulence: Turbulence = field(default_factory=Turbulence)
    sim: SimSettings = field(default_factory=SimSettings)

    def copy(self) -> "RocketParams":
        """Deep copy, so a dispersed Monte Carlo case never edits the nominal one."""
        return copy.deepcopy(self)
