"""python -m galaxies.render: draw the fly-by as light. Every star is a point that adds a little brightness."""

import numpy as np

from film import FPS, HEIGHT, SCALE, WIDTH, bloom, develop, ease, out_folder, save_video, splat, title

from .simulate import make, run, tilt

SECONDS, STEPS = 4.5, 830
CORE_LIGHT = np.array([1.0, 0.74, 0.42])
OUTER_LIGHT = np.array([[0.16, 0.42, 1.0], [1.0, 0.22, 0.42]])  # blue galaxy, red galaxy


def star_light(galaxies, rng) -> np.ndarray:
    """Warm near the core, blue or red further out, with a few much brighter stars."""
    warm = np.exp(-galaxies.radius / 0.22)[:, None]
    colour = CORE_LIGHT * warm + OUTER_LIGHT[galaxies.galaxy] * (1 - warm)
    return colour * rng.lognormal(-0.4, 0.8, len(warm))[:, None]


def frames():
    rng = np.random.default_rng(4)
    galaxies = make(90_000 * SCALE)
    light = star_light(galaxies, rng) * 0.13 * SCALE
    core_light = np.tile(CORE_LIGHT * 0.05 * SCALE**2, (1800, 1))
    far = rng.lognormal(-1.6, 1.0, 500)[:, None] * [0.8, 0.9, 1.0] * SCALE**2
    background = 0.5 * splat(rng.uniform(0, 1, (500, 2)) * [WIDTH, HEIGHT], far)

    count = int(SECONDS * FPS)
    wanted = np.linspace(0, STEPS, count).astype(int)
    for step, now in enumerate(run(galaxies, STEPS)):
        for f in np.flatnonzero(wanted == step):
            t = f / (count - 1)
            turn = tilt(-32 - 14 * t, -14 + 30 * t)
            stars, cores = now.stars @ turn.T, now.cores @ turn.T
            size = WIDTH / (5.4 - 0.7 * ease(t, 0.05, 0.4) + 1.6 * ease(t, 0.5, 1))  # move in, then back out
            nearer = 9 / (9 - stars[:, 2]) * size
            xy = np.c_[WIDTH / 2 + stars[:, 0] * nearer, HEIGHT / 2 - stars[:, 1] * nearer]
            middles = np.array([WIDTH / 2, HEIGHT / 2]) + cores[:, :2] * [size, -size]
            glow = np.concatenate([m + rng.normal(0, 4.5 * SCALE, (900, 2)) for m in middles])
            image = splat(np.r_[xy, glow], np.r_[light, core_light]) * size / WIDTH * 6
            picture = develop(bloom(image + background, 1.1, (3, 14)), 1.7)
            yield title(picture, "Two galaxies", "pulled apart by gravity")


if __name__ == "__main__":
    save_video(out_folder(__file__) / "galaxies.mp4", frames())
