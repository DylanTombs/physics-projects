"""Find two black holes colliding in LIGO's real recording.

GW150914 was the first gravitational wave ever detected, on 14 September 2015. This downloads the 32 seconds LIGO published
from its Hanford detector, removes the noise, and compares what's left with the published prediction from general relativity.
Data: Gravitational Wave Open Science Center (gwosc.org), CC BY 4.0.
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import butter, hilbert, savgol_filter, sosfiltfilt, welch

from film import download, ease

DATA = Path(__file__).parent / "data"
RECORDING = "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5"
PAPER = "https://gwosc.org/s/events/GW150914/P150914/{}.txt"
RATE = 4096  # samples per second
CLOCK_START = 1126259462.0  # GPS time that the paper's figures count from
MASS_1, MASS_2, FINAL_MASS = 35.6, 30.6, 63.1  # in Suns
REDSHIFT = 0.09  # the universe grew while the wave travelled, which stretched it
SUN_GM = 6.6743e-11 * 1.98847e30


@dataclass(frozen=True)
class Merger:
    """The moments around the collision. Times are in seconds, on the same clock as the paper's figures."""

    time: np.ndarray
    raw: np.ndarray
    clean: np.ndarray  # our clean-up
    predicted: np.ndarray  # the prediction, put through the same clean-up
    published: np.ndarray  # LIGO's own clean-up
    turns: np.ndarray  # angle of the orbit, radians
    speed: np.ndarray  # of the orbit, radians per second
    distance: np.ndarray  # between the holes, km
    merge: float


def recording() -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(download(RECORDING, DATA / "hanford.hdf5")) as f:
        strain, start = f["strain/Strain"][:], f["meta/GPSstart"][()]
    return start + np.arange(len(strain)) / RATE - CLOCK_START, strain


def paper(name: str) -> np.ndarray:
    return np.loadtxt(download(PAPER.format(name), DATA / f"{name}.txt"))


def cleaner(noise: np.ndarray):
    """Returns a function that flattens the detector's usual noise ("whitening") and keeps 35 to 350 Hz."""
    frequency, power = welch(noise, RATE, nperseg=4 * RATE, noverlap=2 * RATE)
    usual = np.sqrt(np.interp(np.fft.rfftfreq(len(noise), 1 / RATE), frequency, power) * RATE / 2)
    band = butter(4, [35, 350], "band", fs=RATE, output="sos")
    return lambda x: sosfiltfilt(band, np.fft.irfft(np.fft.rfft(x) / usual, len(x)))


def _orbit(time: np.ndarray, wave: np.ndarray, at: np.ndarray):
    """The orbit behind a wave. The wave repeats twice per orbit, and Kepler's law turns orbit speed into distance."""
    analytic = hilbert(wave)
    phase = np.unwrap(np.angle(analytic))
    merge = float(time[np.abs(analytic).argmax()])
    speed = np.interp(at, time, np.gradient(savgol_filter(phase, 201, 3), time) / 2)
    real_speed = np.maximum(speed * (1 + REDSHIFT), 20)
    kepler = (SUN_GM * (MASS_1 + MASS_2) / real_speed**2) ** (1 / 3) / 1000
    # Early on the measured speed wobbles, because the data starts there. An orbit that loses energy to gravitational waves
    # shrinks like (time left)^(1/4), so fit that to the steady part and use it for the beginning.
    shrink = lambda t, size, end: size * np.maximum(end - t, 1e-4) ** 0.25
    steady = (at > 0.29) & (at < 0.385)
    fit, _ = curve_fit(shrink, at[steady], kepler[steady], p0=(1500, merge + 0.005), bounds=((100, 0.40), (9000, 0.50)))
    late = ease(at, 0.35, 0.385)
    distance = np.where(at < 0.385, shrink(at, *fit) * (1 - late) + kepler * late, kepler)
    return np.interp(at, time, phase) / 2, speed, distance, merge


def load(start: float = 0.26, end: float = 0.455, points: int = 1600) -> Merger:
    time, strain = recording()
    clean = cleaner(strain)
    observed, theory = paper("fig1-observed-H"), paper("fig2-unfiltered-waveform-H")
    at = np.linspace(start, end, points)

    known = (time > theory[0, 0]) & (time < theory[-1, 0])
    wave = np.zeros(len(strain))
    fade_in = np.clip((time[known] - theory[0, 0]) / 0.02, 0, 1)
    wave[known] = np.interp(time[known], theory[:, 0], theory[:, 1]) * 1e-21 * fade_in

    turns, speed, distance, merge = _orbit(theory[:, 0], theory[:, 1], at)
    read = lambda values: np.interp(at, time, values)
    published = np.interp(at, observed[:, 0], observed[:, 1])
    return Merger(at, read(strain), read(clean(strain)), read(clean(wave)), published, turns, speed, distance, merge)


def main() -> None:
    import matplotlib.pyplot as plt

    from film import out_folder

    m = load()
    match = lambda a, b: np.corrcoef(a, b)[0, 1]
    print(f"our clean-up matches LIGO's: {match(m.clean, m.published):.2f} (1 is identical)")
    print(f"and matches Einstein's prediction: {match(m.clean, m.predicted):.2f}")
    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(m.time, m.raw, color="#666")
    axes[0].set_title("What the detector recorded")
    axes[1].plot(m.time, m.clean, color="#999", label="noise removed")
    axes[1].plot(m.time, m.predicted, color="#e02020", label="Einstein's prediction")
    axes[1].legend(loc="upper left")
    apart = m.time <= m.merge  # after that there is only one hole
    axes[2].plot(m.time[apart], m.distance[apart], color="#1f3fbf")
    axes[2].axvline(m.merge, color="#e02020", lw=1)
    axes[2].set(xlabel="seconds", ylabel="km apart")
    path = out_folder(__file__) / "signal.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
