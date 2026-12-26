"""python -m black_holes: collide two black holes of any size, and see how well the wave matches LIGO's real recording."""

import numpy as np

import explore

from .simulate import WINDOW, Settings, compare, simulate

FRAMES = 260


class Scene:
    frames = FRAMES

    def __init__(self, figure, settings: Settings):
        self.c, self.match = simulate(settings), compare(simulate(settings))
        self.share = settings.mass_2 / (settings.mass_1 + settings.mass_2)
        grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.5], hspace=0.45, left=0.03, right=0.97, bottom=0.12)
        orbit, wave, pitch = (figure.add_subplot(g) for g in (grid[:, 0], grid[0, 1], grid[1, 1]))

        start = self.at(WINDOW[0])
        reach = 0.62 * self.c.apart[start] + max(self.c.radii)
        orbit.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal", xticks=[], yticks=[])
        orbit.set_title("To scale, seen from above")
        circle = lambda r, c: orbit.add_patch(explore.plt.Circle((0, 0), r, fc="black", ec=c, lw=2))
        self.holes = [circle(r, c) for r, c in zip(self.c.radii, ("#6ea8ff", "#ff6b8b", "white"))]
        self.words = orbit.text(0.03, 0.03, "", transform=orbit.transAxes, va="bottom")

        m = self.match
        wave.plot(m.time, m.recorded, c="#8a8f98", lw=1, label="LIGO's recording")
        (self.line,) = wave.plot([], [], c="#ff5a4a", lw=2, label="your simulation")
        wave.set(xlim=WINDOW, yticks=[], title=f"Match with the real recording: {max(m.score, 0):.0%}")
        wave.set_ylim(*(1.1 * max(np.abs(m.recorded).max(), np.abs(m.simulated).max()) * np.array([-1, 1])))
        wave.legend(loc="upper left", fontsize=8)
        shown = self.c.time + m.merge
        pitch.plot(shown, self.c.pitch, c="#ffd23f")
        pitch.set(xlim=WINDOW, ylim=(0, 1.15 * self.c.pitch.max()), xlabel="seconds", title="Pitch of the wave (Hz)")
        self.cursors = [a.axvline(0, c="white", lw=0.8, alpha=0.6) for a in (wave, pitch)]

    def at(self, moment: float) -> int:
        """The simulation's step at a moment of the recording."""
        return int(np.clip(np.searchsorted(self.c.time, moment - self.match.merge), 0, len(self.c.time) - 1))

    def draw(self, frame: int) -> None:
        moment = WINDOW[0] + (WINDOW[1] - WINDOW[0]) * frame / (FRAMES - 1)
        i = self.at(moment)
        apart, turn = self.c.apart[i], self.c.turns[i]
        way = np.array([np.cos(turn), np.sin(turn)])
        for hole, place in zip(self.holes, (way * apart * self.share, -way * apart * (1 - self.share), (0, 0))):
            hole.set_center(place)
        merged = apart == 0
        for hole, visible in zip(self.holes, (not merged, not merged, merged)):
            hole.set_visible(visible)
        speed = f"{apart:,.0f} km apart\n{self.c.speed[i]:.0%} of light speed"
        self.words.set_text("merged" if merged else speed)
        so_far = self.match.time <= moment
        self.line.set_data(self.match.time[so_far], self.match.simulated[so_far])
        for cursor in self.cursors:
            cursor.set_xdata([moment] * 2)


if __name__ == "__main__":
    explore.main(Scene, Settings, "Two black holes", __doc__)
