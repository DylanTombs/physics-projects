"""python -m galaxies: fly two galaxies past each other, change the encounter, and see which tails you get."""

import numpy as np

import explore

from .simulate import DT, Settings, make, run, stolen

STARS, STEPS, EVERY = 5000, 960, 6


class Scene:
    def __init__(self, figure, settings: Settings):
        self.galaxies = make(STARS, settings=settings)
        self.seen = list(run(self.galaxies, STEPS))[::EVERY]
        self.frames = len(self.seen)
        axes = figure.subplots(1, 2)
        self.views = []
        for a, name, flat in zip(axes, ("from above", "from the side"), ([0, 1], [0, 2])):
            a.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal", xticks=[], yticks=[], title=name)
            colours = np.array(["#6ea8ff", "#ff6b8b"])[self.galaxies.galaxy]
            dots = a.scatter(*self.seen[0].stars[:, flat].T, s=1.4, c=colours, linewidths=0)
            self.views.append((dots, a.scatter(*self.seen[0].cores[:, flat].T, s=22, c="white"), flat))
        self.words = figure.text(0.5, 0.03, "", ha="center")

    def draw(self, frame: int) -> None:
        now = self.seen[frame]
        for dots, cores, flat in self.views:
            dots.set_offsets(now.stars[:, flat])
            cores.set_offsets(now.cores[:, flat])
        taken, flung = stolen(self.galaxies, now)
        self.words.set_text(
            f"time {frame * EVERY * DT:.1f}     stolen by the other galaxy {taken:.0%}     flung away {flung:.0%}"
        )


if __name__ == "__main__":
    explore.main(Scene, Settings, "Two galaxies", __doc__)
