"""A crowd of double pendulums released almost identically, and how quickly they stop agreeing.

Real equations of motion for two rigid, weightless rods with a weight on each end, stepped with RK4. The first rod is 1 m
long with a 1 kg weight.
"""

from dataclasses import dataclass, replace

import numpy as np

from explore import knob

DT = 0.005


@dataclass(frozen=True)
class Settings:
    """Change these and the chaos starts sooner, later or not at all."""

    count: int = knob(40, 2, 100, "How many pendulums")
    spread: float = knob(0.29, 0.0, 5.0, "Difference between first and last (degrees)")
    angle_1: float = knob(126.0, 0.0, 180.0, "Starting angle, top rod (0 = hanging)")
    angle_2: float = knob(137.5, 0.0, 180.0, "Starting angle, bottom rod")
    length: float = knob(1.0, 0.2, 2.0, "Bottom rod's length (m)")
    mass: float = knob(1.0, 0.05, 5.0, "Bottom weight (kg)")
    gravity: float = knob(9.81, 1.0, 25.0, "Gravity (Earth 9.8, Moon 1.6)")
    friction: float = knob(0.0, 0.0, 1.0, "Friction")


def rhs(s: np.ndarray, p: Settings = Settings()) -> np.ndarray:
    """How each pendulum's (angle 1, angle 2, spin 1, spin 2) is changing."""
    a1, a2, w1, w2 = s.T
    d, g, m, length = a1 - a2, p.gravity, p.mass, p.length
    below = 2 + m - m * np.cos(2 * d)
    first = -g * (2 + m) * np.sin(a1) - m * g * np.sin(a1 - 2 * a2)
    first = first - 2 * np.sin(d) * m * (w2**2 * length + w1**2 * np.cos(d))
    second = (1 + m) * (w1**2 + g * np.cos(a1)) + w2**2 * length * m * np.cos(d)
    spin_up_1 = first / below - p.friction * w1
    spin_up_2 = 2 * np.sin(d) * second / (length * below) - p.friction * w2
    return np.c_[w1, w2, spin_up_1, spin_up_2]


def simulate(seconds: float = 7.4, settings: Settings = Settings()) -> np.ndarray:
    """(steps, count, 4). The top angles are spread evenly; everything else is identical."""
    start = np.array([np.radians(settings.angle_1), np.radians(settings.angle_2), 0.0, 0.0])
    s = start + np.outer(np.linspace(0, np.radians(settings.spread), settings.count), [1, 0, 0, 0])
    states = [s]
    for _ in range(int(seconds / DT)):
        k1 = rhs(s, settings)
        k2 = rhs(s + DT / 2 * k1, settings)
        k3 = rhs(s + DT / 2 * k2, settings)
        k4 = rhs(s + DT * k3, settings)
        s = s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        states.append(s)
    return np.array(states)


def tips(states: np.ndarray, length: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Where the middle joint and the end of each pendulum are: two arrays of (..., x and y)."""
    a1, a2 = states[..., 0], states[..., 1]
    joint = np.stack([np.sin(a1), -np.cos(a1)], -1)
    return joint, joint + length * np.stack([np.sin(a2), -np.cos(a2)], -1)


def energy(states: np.ndarray, p: Settings = Settings()) -> np.ndarray:
    """Should never change without friction: a good check that the physics is right."""
    a1, a2, w1, w2 = np.moveaxis(states, -1, 0)
    m, length = p.mass, p.length
    moving = (1 + m) / 2 * w1**2 + m / 2 * (length * w2) ** 2 + m * length * w1 * w2 * np.cos(a1 - a2)
    return moving - p.gravity * ((1 + m) * np.cos(a1) + m * length * np.cos(a2))


def growth(settings: Settings = Settings(), seconds: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Times, and the gap between two pendulums that start a billionth of a radian apart."""
    states = simulate(seconds, replace(settings, count=2, spread=float(np.degrees(1e-9))))
    return np.arange(len(states)) * DT, np.linalg.norm(states[:, 1] - states[:, 0], axis=1)


def growth_rate(settings: Settings = Settings()) -> float:
    """How fast a tiny gap grows, per second (the Lyapunov exponent). Clearly above zero means chaos."""
    time, gap = growth(settings)
    return float(np.polyfit(time, np.log(gap), 1)[0])
