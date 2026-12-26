"""Simulate two black holes spiralling together, and the gravitational wave they'd send us.

Orbiting masses lose energy to gravitational waves, so they fall closer and speed up. This follows that with Einstein's
equations expanded in powers of the orbital speed ("post-Newtonian", up to second order), which works until the holes nearly
touch. The last moment, when they become one hole that rings and settles, is a simple curve fitted to LIGO's published wave:
the full answer needs a supercomputer.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np

from explore import knob

from . import signal

SUN_KM = 1.47663  # G × the Sun's mass / c²
SUN_SECONDS = 4.92549e-6  # the same, / c³
MPC_KM = 3.0857e19
LIGHT_YEARS = 3.2616e6  # in one megaparsec
HUBBLE = 70 / 299_792  # redshift per megaparsec, close enough at these distances
TOUCH = 0.26  # (orbital speed / light speed)² where the ringing takes over
BLEND, SOFTEN = 1.9, 1.87  # how gently the pitch and the loudness hand over to the ringing
VIEW = 0.57  # we see this pair at an angle that makes it about half as loud as it could be
LENGTH = 1.2  # seconds before the merger to start from
WINDOW = (0.25, 0.455)  # where in the recording the signal is


@dataclass(frozen=True)
class Settings:
    """Change these and the wave changes. The defaults are LIGO's published best fit."""

    mass_1: float = knob(35.6, 5.0, 80.0, "First black hole (Suns)")
    mass_2: float = knob(30.6, 5.0, 80.0, "Second black hole (Suns)")
    distance: float = knob(1.4, 0.3, 5.0, "Distance from Earth (billion light years)")


@dataclass(frozen=True)
class Collision:
    time: np.ndarray  # seconds on Earth, 0 at the merger
    turns: np.ndarray  # angle of the orbit, radians
    apart: np.ndarray  # km between the holes, 0 once merged
    speed: np.ndarray  # how fast they circle each other, as a share of light speed
    pitch: np.ndarray  # of the wave, in Hz
    wave: np.ndarray  # stretch of space, complex: the real and imaginary parts are its two directions
    radii: tuple[float, float, float]  # km: each hole, and the one they make


def _speed_up(x: float, eta: float) -> float:
    """How fast x = (orbital speed / light speed)² grows. The first factor is Newton plus energy loss, the rest corrections."""
    corrections = (
        1
        - (743 / 336 + 11 / 4 * eta) * x
        + 4 * np.pi * x**1.5
        + (34103 / 18144 + 13661 / 2016 * eta + 59 / 18 * eta**2) * x**2
    )
    return 64 / 5 * eta * x**5 * corrections


def _spiral(eta: float, step: float, steps: int) -> np.ndarray:
    """x over time, worked out backwards from the moment they touch."""
    xs = [TOUCH]
    for _ in range(steps):
        x = xs[-1]
        k1 = _speed_up(x, eta)
        k2 = _speed_up(x - step / 2 * k1, eta)
        k3 = _speed_up(x - step / 2 * k2, eta)
        k4 = _speed_up(x - step * k3, eta)
        xs.append(x - step / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(xs[::-1])


def final_hole(eta: float) -> tuple[float, float]:
    """The new hole's mass (share of the total) and spin (0 to 1), from fits to supercomputer runs. No starting spin."""
    return 1 - 0.0572 * eta - 0.498 * eta**2, 2 * np.sqrt(3) * eta - 3.871 * eta**2 + 4.028 * eta**3


def simulate(settings: Settings = Settings()) -> Collision:
    total = settings.mass_1 + settings.mass_2
    eta = settings.mass_1 * settings.mass_2 / total**2
    mpc = settings.distance * 1e9 / LIGHT_YEARS
    stretch = 1 + HUBBLE * mpc  # the universe grows on the way here, which slows everything we see
    unit = total * SUN_SECONDS * stretch  # the natural clock tick of this pair, as seen from Earth

    fine = 4
    before = _spiral(eta, 1 / signal.RATE / fine / unit, int(LENGTH * signal.RATE) * fine)[::fine]
    after = np.arange(1, int(0.1 * signal.RATE)) / signal.RATE
    left, spin = final_hole(eta)
    ring = (1.5251 - 1.1568 * (1 - spin) ** 0.1292) / left / unit  # radians per second
    fade = 2 * (0.7 + 1.4187 * (1 - spin) ** -0.499) / ring  # seconds
    turning = np.r_[before**1.5 / unit, ring / 2 + (TOUCH**1.5 / unit - ring / 2) * np.exp(-after / (BLEND * fade))]
    turns = np.r_[0, np.cumsum((turning[1:] + turning[:-1]) / 2) / signal.RATE]
    loud = np.r_[before, TOUCH / np.cosh(after / fade / SOFTEN)]

    size = 4 * eta * total * SUN_KM * stretch / (mpc * stretch * MPC_KM) * VIEW
    time = (np.arange(len(turns)) - len(before) + 1) / signal.RATE
    # The last plunge is only drawn: they close in, and count as one hole once their edges meet
    closing = total * SUN_KM / TOUCH * np.exp(-after / fade)
    apart = np.r_[total * SUN_KM / before, np.where(closing > 2 * SUN_KM * total, closing, 0)]
    speed = np.r_[np.sqrt(before), np.full(len(after), np.sqrt(TOUCH))]
    radii = (2 * SUN_KM * settings.mass_1, 2 * SUN_KM * settings.mass_2, 2 * SUN_KM * total * left)
    return Collision(time, turns, apart, speed, turning / np.pi, size * loud * np.exp(-2j * turns), radii)


@dataclass(frozen=True)
class Match:
    """Your simulated wave laid over what LIGO recorded."""

    time: np.ndarray
    recorded: np.ndarray
    simulated: np.ndarray
    merge: float  # when it happened, on the recording's clock
    score: float  # 1 is identical, 0 is nothing alike


@cache
def _ligo():
    time, strain = signal.recording()
    clean = signal.cleaner(strain)
    return time, clean, clean(strain)


def compare(collision: Collision) -> Match:
    """Clean both the same way, then slide the simulated wave to the time and phase that fit best."""
    time, clean, recorded = _ligo()
    middle = int(np.searchsorted(time, 0.0))
    at = middle + np.arange(len(collision.time)) - int(np.searchsorted(collision.time, 0))
    wave = np.zeros(len(time), complex)
    wave[at] = collision.wave * np.clip((collision.time - collision.time[0]) / 0.2, 0, 1)
    wave = clean(wave.real) + 1j * clean(wave.imag)

    inside = (time > WINDOW[0]) & (time < WINDOW[1])
    alike = np.fft.ifft(np.fft.fft(recorded * inside) * np.conj(np.fft.fft(wave)))
    shifts = np.arange(int(0.38 * signal.RATE), int(0.45 * signal.RATE))  # the merger is somewhere in here
    shift = int(shifts[np.abs(alike[shifts]).argmax()])
    placed = (np.roll(wave, shift) * np.exp(1j * np.angle(alike[shift]))).real
    score = np.corrcoef(placed[inside], recorded[inside])[0, 1]
    return Match(
        time[inside], recorded[inside], placed[inside], float(time[middle] + shift / signal.RATE), float(score)
    )
