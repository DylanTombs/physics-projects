"""Two galaxies fly past each other and gravity pulls their stars into long tails.

The idea is from Alar and Juri Toomre's 1972 paper "Galactic Bridges and Tails": treat each galaxy as one heavy core, and let
every star feel both cores but not the other stars. That makes 180,000 stars quick to simulate.
Units: gravity and the first core's mass are 1.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from explore import knob

SOFTENING2 = 0.03  # stops the pull blowing up right next to a core
DT = 0.008


@dataclass(frozen=True)
class Settings:
    """Change these and the galaxies come apart differently."""

    mass: float = knob(1.0, 0.05, 3.0, "Second galaxy's mass (first = 1)")
    speed: float = knob(1.0, 0.2, 3.0, "Approach speed")
    miss: float = knob(1.24, 0.0, 3.0, "How far off a head-on hit")
    tilt_1: float = knob(28.0, -180.0, 180.0, "First galaxy's tilt (degrees)")
    tilt_2: float = knob(-38.0, -180.0, 180.0, "Second galaxy's tilt (degrees)")


@dataclass(frozen=True)
class Snapshot:
    stars: np.ndarray  # (n, 3)
    cores: np.ndarray  # (2, 3)


@dataclass(frozen=True)
class Galaxies:
    stars: np.ndarray
    speeds: np.ndarray
    radius: np.ndarray  # how far each star started from its own core
    galaxy: np.ndarray  # 0 or 1
    masses: np.ndarray  # of the two cores
    cores: np.ndarray
    core_speeds: np.ndarray


def pull(gap: np.ndarray) -> np.ndarray:
    """Gravity along each gap."""
    return gap / ((gap**2).sum(-1, keepdims=True) + SOFTENING2) ** 1.5


def tilt(x_degrees: float, y_degrees: float) -> np.ndarray:
    a, b = np.radians([x_degrees, y_degrees])
    about_x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    about_y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return about_y @ about_x


def _disc(core, core_speed, mass, turn, count: int, rng):
    """Stars on circular orbits around one core, bunched into two spiral arms."""
    r = np.clip(rng.exponential(0.42, count), 0.05, 1.25)
    angle = rng.uniform(0, 2 * np.pi, count)
    angle = angle - 0.34 * np.sin(2 * (angle + 2.6 * np.log(r + 0.1)))
    speed = np.sqrt(mass * r**2 / (r**2 + SOFTENING2) ** 1.5)
    flat = np.c_[r * np.cos(angle), r * np.sin(angle), rng.normal(0, 0.02, count)]
    along = np.c_[-np.sin(angle), np.cos(angle), np.zeros(count)]
    return core + flat @ turn.T, core_speed + (along * speed[:, None]) @ turn.T, r


def make(stars_each: int = 90_000, seed: int = 4, settings: Settings = Settings()) -> Galaxies:
    rng = np.random.default_rng(seed)
    masses = np.array([1.0, settings.mass])
    share = np.array([[-masses[1]], [masses[0]]]) / masses.sum()  # keeps the balance point still
    cores = share * [3.24, settings.miss, 0]
    core_speeds = share * [-0.72 * settings.speed, 0.12 * settings.speed, 0]
    turns = (tilt(settings.tilt_1, 12), tilt(settings.tilt_2, 18))
    discs = [_disc(cores[k], core_speeds[k], masses[k], turns[k], stars_each, rng) for k in (0, 1)]
    stars, speeds, radius = (np.concatenate(part) for part in zip(*discs))
    return Galaxies(stars, speeds, radius, np.repeat([0, 1], stars_each), masses, cores, core_speeds)


def run(galaxies: Galaxies, steps: int = 830) -> Iterator[Snapshot]:
    """The start, then the state after every step."""
    stars, speeds, cores, core_speeds = galaxies.stars, galaxies.speeds, galaxies.cores, galaxies.core_speeds
    m1, m2 = galaxies.masses
    yield Snapshot(stars, cores)
    for _ in range(steps):
        speeds = speeds + DT * (m1 * pull(cores[0] - stars) + m2 * pull(cores[1] - stars))
        between = pull(cores[1] - cores[0])
        core_speeds = core_speeds + DT * np.array([m2 * between, -m1 * between])
        stars = stars + DT * speeds
        cores = cores + DT * core_speeds
        yield Snapshot(stars, cores)


def stolen(galaxies: Galaxies, now: Snapshot) -> tuple[float, float]:
    """Share of stars that ended up nearer the other galaxy, and share flung away from both."""
    away = np.linalg.norm(now.stars[:, None] - now.cores, axis=2)
    lost = away.min(1) > 1.6
    return float(((away.argmin(1) != galaxies.galaxy) & ~lost).mean()), float(lost.mean())
