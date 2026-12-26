"""python -m pendulums.render: draw the 40 pendulums as light. Slows down to nearly real speed as they split."""

import numpy as np
from matplotlib import colormaps

from film import FPS, HEIGHT, SCALE, WIDTH, bloom, develop, ease, out_folder, save_video, splat, title

from .simulate import DT, Settings, simulate, tips

SECONDS, COUNT = 3.3, 40
SHOWN = Settings(count=COUNT)
FIRST, LAST = 2.1, 7.35  # seconds of physics shown
FAST, SLOW = 2.3, 1.3  # playback speed while they agree, and once they split
TRAIL = 0.9  # seconds
ARM = 198 * SCALE  # pixels
COLOURS = colormaps["plasma"](np.linspace(0.12, 0.98, COUNT))[:, :3] ** 2.2


def clock(count: int) -> np.ndarray:
    """The physics time shown in each frame."""
    speed = FAST + (SLOW - FAST) * ease(np.linspace(0, 1, count), 0.15, 0.5)
    passed = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2)]
    return FIRST + passed / passed[-1] * (LAST - FIRST)


def at(path: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Read a path between its steps."""
    low = np.minimum(np.floor(steps).astype(int), len(path) - 2)
    part = (steps - low).reshape(-1, *[1] * (path.ndim - 1))
    return path[low] * (1 - part) + path[low + 1] * part


def pixels(xy: np.ndarray) -> np.ndarray:
    return np.array([WIDTH / 2, HEIGHT / 2]) + xy * [ARM, -ARM]


def rod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dots along every rod from a to b."""
    t = np.linspace(0, 1, int(ARM * 1.05))[:, None, None]
    return a * (1 - t) + b * t


def draw(joint: np.ndarray, end: np.ndarray, now: float) -> np.ndarray:
    first = max(0.0, now - TRAIL / DT)
    steps = np.linspace(first, now, int((now - first) * 5) + 2)
    trail = pixels(at(end, steps))
    age = ((steps - first) / (now - first)) ** 2
    hinge, middle, tip = (np.zeros((COUNT, 2)), at(joint, np.array([now]))[0], at(end, np.array([now]))[0])
    hinge, middle, tip = pixels(hinge), pixels(middle), pixels(tip)
    ball = tip + np.random.default_rng(0).normal(0, 3.2 * SCALE, (700, 1, 2))
    layers = [(trail, 0.55 * age), (rod(hinge, middle), 0.5), (rod(middle, tip), 0.5), (ball, 0.22)]
    xy = np.concatenate([dots.reshape(-1, 2) for dots, _ in layers])
    light = [np.broadcast_to(np.reshape(w, (-1, 1, 1)) * COLOURS, (len(d), COUNT, 3)).reshape(-1, 3) for d, w in layers]
    return splat(xy, np.concatenate(light))


def frames():
    joint, end = tips(simulate(LAST + 0.05, SHOWN))
    for seconds in clock(int(SECONDS * FPS)):
        image = bloom(draw(joint, end, seconds / DT), 1.5, (2, 9)) + [0.0002, 0.0004, 0.001]
        yield title(develop(image, 2.6), "40 pendulums", "released almost identically")


if __name__ == "__main__":
    save_video(out_folder(__file__) / "pendulums.mp4", frames())
