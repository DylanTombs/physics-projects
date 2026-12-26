"""Simulate Higgs bosons falling apart into four particles, and lay the result over CERN's real events.

Each simulated Higgs turns into two Z bosons, and each Z into two leptons (electrons or muons). The angles are random, the
energies follow Einstein's rules, and the detector blurs what it measures. That's a small version of what physicists do.
What's simplified: every angle is equally likely, and the background is read off the real data either side of the peak.
"""

from dataclasses import dataclass

import numpy as np

from explore import knob

from .find_higgs import events, masses

Z_MASS, Z_WIDTH = 91.19, 2.50  # GeV
BINS = np.arange(70, 182, 3.0)
WINDOW = (118.0, 130.0)  # left out when measuring the background


@dataclass(frozen=True)
class Settings:
    """Change these until the simulation looks like the data."""

    higgs_mass: float = knob(125.0, 100.0, 160.0, "Higgs mass (GeV)")
    higgs_events: float = knob(10.0, 0.0, 40.0, "How many Higgs events to expect")
    blur: float = knob(1.5, 0.0, 10.0, "Detector blur (% of each momentum)")
    min_momentum: float = knob(5.0, 5.0, 30.0, "Ignore particles slower than (GeV)")


def boost(momentum: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """See (energy, x, y, z) from something moving at `speed`, a share of light speed."""
    v2 = (speed**2).sum(1)
    gamma = 1 / np.sqrt(1 - v2)
    along = (speed * momentum[:, 1:]).sum(1)
    squeeze = np.divide(gamma - 1, v2, out=np.zeros_like(v2), where=v2 > 0)
    moved = momentum[:, 1:] + (squeeze * along + gamma * momentum[:, 0])[:, None] * speed
    return np.c_[gamma * (momentum[:, 0] + along), moved]


def _any_direction(count: int, rng) -> np.ndarray:
    up, around = rng.uniform(-1, 1, count), rng.uniform(0, 2 * np.pi, count)
    side = np.sqrt(1 - up**2)
    return np.c_[side * np.cos(around), side * np.sin(around), up]


def _split(parent: np.ndarray, mass: np.ndarray, m1, m2, rng) -> tuple[np.ndarray, np.ndarray]:
    """One particle falls apart into two, back to back, then both are carried along with it."""
    p = np.sqrt(np.maximum((mass**2 - (m1 + m2) ** 2) * (mass**2 - (m1 - m2) ** 2), 0)) / (2 * mass)
    way = _any_direction(len(parent), rng) * np.reshape(p, (-1, 1))
    speed = parent[:, 1:] / parent[:, :1]
    first, second = np.c_[np.sqrt(p**2 + m1**2), way], np.c_[np.sqrt(p**2 + m2**2), -way]
    return boost(first, speed), boost(second, speed)


def _z_masses(higgs: float, count: int, rng) -> np.ndarray:
    """A Higgs isn't heavy enough for two full Zs, so at least one comes out light."""
    kept, found = np.empty((0, 2)), 0
    while found < count:
        z1 = Z_MASS + Z_WIDTH / 2 * rng.standard_cauchy(4 * count)
        z2 = rng.uniform(12, 120, 4 * count)
        room = (higgs**2 - (z1 + z2) ** 2) * (higgs**2 - (z1 - z2) ** 2)
        good = (z1 > 40) & (z1 + z2 < higgs)
        chance = np.sqrt(np.where(good, room, 0)) / higgs**2
        kept = np.vstack([kept, np.c_[z1, z2][rng.uniform(0, 1, len(z1)) < chance]])
        found = len(kept)
    return kept[:count]


def decays(settings: Settings = Settings(), count: int = 20_000, seed: int = 0) -> np.ndarray:
    """(count, 4, 4): energy and momentum of the four leptons in each decay, as the detector would measure them."""
    rng = np.random.default_rng(seed)
    mass = np.full(count, settings.higgs_mass)
    sideways, around = rng.exponential(25, count), rng.uniform(0, 2 * np.pi, count)
    along = rng.normal(0, 120, count)
    p = np.c_[sideways * np.cos(around), sideways * np.sin(around), along]
    higgs = np.c_[np.sqrt(mass**2 + (p**2).sum(1)), p]
    z = _z_masses(settings.higgs_mass, count, rng)
    pair = _split(higgs, mass, z[:, 0], z[:, 1], rng)
    leptons = [lepton for zi, k in zip(pair, (0, 1)) for lepton in _split(zi, z[:, k], 0.0, 0.0, rng)]
    four = np.stack(leptons, 1)
    return four * (1 + settings.blur / 100 * rng.normal(size=(count, 4, 1)))


def seen(four: np.ndarray, min_momentum: float) -> np.ndarray:
    """Which decays the detector would keep: every lepton fast enough, and not too close to the beam."""
    sideways = np.hypot(four[..., 1], four[..., 2])
    eta = np.arcsinh(four[..., 3] / sideways)
    return ((sideways > min_momentum) & (np.abs(eta) < 2.4)).all(1)


def mass_of(four: np.ndarray) -> np.ndarray:
    total = four.sum(1)
    return np.sqrt(np.maximum(total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(1), 0))


def real_masses(min_momentum: float) -> np.ndarray:
    table = events()
    fast = (table[[f"pt{i}" for i in range(1, 5)]] > min_momentum).all(axis=1)
    return masses(table)[fast].to_numpy()


def background(real: np.ndarray) -> np.ndarray:
    """Events per bin you'd expect with no Higgs: the Z peak plus a flat part, measured away from the Higgs window."""
    middle = (BINS[1:] + BINS[:-1]) / 2
    flat_part = ((real > 100) & (real < 180) & ~((real > WINDOW[0]) & (real < WINDOW[1]))).sum()
    flat = flat_part / (80 - (WINDOW[1] - WINDOW[0])) * 3.0
    peak = np.exp(-(((middle - Z_MASS) / 3.6) ** 2) / 2)
    in_peak = max(((real > 80) & (real < 100)).sum() - flat * 20 / 3, 0)
    return flat + in_peak * peak / peak.sum()


@dataclass(frozen=True)
class Result:
    real: np.ndarray  # events per bin
    without: np.ndarray  # expected with no Higgs
    higgs: np.ndarray  # expected from the Higgs
    better: float  # how much better the data fits with your Higgs than without, in "sigma". Below 0 is worse


def compare(settings: Settings, four: np.ndarray) -> Result:
    real = real_masses(settings.min_momentum)
    counts, without = np.histogram(real, BINS)[0], background(real)
    # Expected events are counted at the lowest cut, so a tougher cut really loses some
    usual = max(seen(four, 5.0).sum(), 1)
    shape = np.histogram(mass_of(four[seen(four, settings.min_momentum)]), BINS)[0] / usual
    higgs = settings.higgs_events * shape
    gain = 2 * (counts * np.log1p(higgs / without) - higgs).sum()  # likelihood ratio
    return Result(counts, without, higgs, float(np.sign(gain) * np.sqrt(abs(gain))))
