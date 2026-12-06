"""
disturbances.py - interface for wind and turbulence.

This is the ONLY place the turbulence team needs to edit. The simulator
calls disturbance.step() once per time step and holds the returned Gust
constant across the RK4 stages of that step (sample-and-hold, which is
what the Euler-Maruyama / exact O-U updates in the Project Tips assume).

Sign conventions (2D east-up plane, see dynamics.py):
  wind_east, wind_up : steady wind in the Earth frame, m/s
  u_g : gust along the body axis, + toward the nose, m/s
  w_g : gust along the body normal n_b, m/s. n_b is the body axis rotated
        +90 deg (toward "up" when the rocket is horizontal and pointing east).
        This is OPPOSITE to aircraft body +z (down). If your gust model uses
        aircraft-style w_g (+ down), pass w_g = -w_g_aircraft.
  q_g : rotational gust, rad/s, + nose up (same sign as the rocket's q).
        The pitch-damping moment uses q_air = q - q_g.
"""
from dataclasses import dataclass


@dataclass
class Gust:
    wind_east: float = 0.0
    wind_up: float = 0.0
    u_g: float = 0.0
    w_g: float = 0.0
    q_g: float = 0.0


@dataclass
class FlightCondition:
    """What a disturbance model may need to know about the current flight state."""
    t: float
    altitude: float      # m above MSL
    airspeed: float      # m/s (air-relative, from the previous step)
    mach: float
    rho: float
    theta: float         # pitch angle from horizontal, rad
    vehicle_length: float  # m, length scale b for the q gust (clarification)


class Disturbance:
    """Base class. Subclass and override reset() / step()."""

    def reset(self, rng=None):
        """Called once at the start of every run. Store rng for Monte Carlo draws."""
        self.rng = rng

    def step(self, t: float, dt: float, cond: FlightCondition) -> Gust:
        return Gust()


class NoDisturbance(Disturbance):
    """Calm air: the nominal case."""
    pass


class ConstantWind(Disturbance):
    """Steady horizontal wind, useful for testing weathercocking. + = blowing toward east."""

    def __init__(self, wind_east: float = 0.0):
        self.wind_east = wind_east

    def step(self, t, dt, cond):
        return Gust(wind_east=self.wind_east)
