"""python -m cern: simulate Higgs decays, and change them until they match CERN's real events."""

import numpy as np

import explore

from .simulate import BINS, Settings, compare, decays

FRAMES = 120
COLOURS = ("#ff5a4a", "#ff5a4a", "#6ea8ff", "#6ea8ff")  # the two leptons from each Z match


class Scene:
    frames = FRAMES

    def __init__(self, figure, settings: Settings):
        self.settings, self.four = settings, decays(settings)
        left, self.right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.6]})
        left.set(xlim=(-75, 75), ylim=(-75, 75), aspect="equal", xticks=[], yticks=[])
        left.set_title("Simulated decays, looking down the beam")
        left.add_patch(explore.plt.Circle((0, 0), 70, fill=False, ec="#555"))
        self.tracks = [left.plot([], [], c=c, lw=3)[0] for c in COLOURS]

    def draw(self, frame: int) -> None:
        for track, lepton in zip(self.tracks, self.four[frame // 4]):
            track.set_data([0, lepton[1]], [0, lepton[2]])
        count = int(40 * (len(self.four) / 40) ** (frame / (FRAMES - 1)))
        r = compare(self.settings, self.four[:count])
        a, middle = self.right, (BINS[1:] + BINS[:-1]) / 2
        a.clear()
        a.stairs(r.without, BINS, fill=True, color="#3a5fae", label="everything else")
        a.stairs(r.without + r.higgs, BINS, baseline=r.without, fill=True, color="#ff5a4a", label="your Higgs")
        a.errorbar(middle, r.real, np.sqrt(r.real), fmt="o", c="white", ms=4, lw=1, label="CERN's real events")
        a.set(xlabel="mass of the four particles (GeV)", ylabel="events", ylim=(0, 24))
        a.set_title(f"{count:,} simulated.  Fit compared with no Higgs: {r.better:+.1f} sigma")
        a.legend(loc="upper right")


if __name__ == "__main__":
    explore.main(Scene, Settings, "Find the Higgs", __doc__)
