"""python -m pendulums: release a crowd of double pendulums and measure how fast tiny differences grow."""

import numpy as np
from matplotlib import colormaps

import explore

from .simulate import DT, Settings, growth, growth_rate, simulate, tips

SECONDS, EVERY, TRAIL = 12.0, 8, 60


class Scene:
    def __init__(self, figure, settings: Settings):
        joint, end = tips(simulate(SECONDS, settings), settings.length)
        self.joint, self.end = joint, end
        self.frames = len(end) // EVERY
        left, right = figure.subplots(1, 2, gridspec_kw={"wspace": 0.25})
        reach = 1.08 * (1 + settings.length)
        left.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal", xticks=[], yticks=[])
        colours = colormaps["plasma"](np.linspace(0.12, 0.98, settings.count))
        self.rods = [left.plot([], [], "o-", c=c, lw=1, ms=3, alpha=0.8)[0] for c in colours]
        self.trails = [left.plot([], [], c=c, lw=0.8, alpha=0.4)[0] for c in colours]

        time, gap = growth(settings, SECONDS)
        rate = growth_rate(settings)
        right.semilogy(time, gap, c="#ffd23f")
        self.now = right.axvline(0, c="white", lw=1)
        right.set(xlabel="seconds", ylabel="gap (radians)", title="Two pendulums that start a billionth apart")
        doubles = f"the gap doubles about every {np.log(2) / rate:.1f} s" if rate > 0.4 else "no sign of chaos here"
        right.text(0.04, 0.93, doubles, transform=right.transAxes)

    def draw(self, frame: int) -> None:
        i = frame * EVERY
        for k, (rod, trail) in enumerate(zip(self.rods, self.trails)):
            rod.set_data(*np.array([[0, 0], self.joint[i, k], self.end[i, k]]).T)
            trail.set_data(*self.end[max(0, i - TRAIL) : i + 1, k].T)
        self.now.set_xdata([i * DT] * 2)


if __name__ == "__main__":
    explore.main(Scene, Settings, "Double pendulums", __doc__)
