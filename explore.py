"""The window every simulation opens in: it plays, you drag the sliders, it runs again with your numbers.

Each simulation has a `Settings` dataclass. Any setting made with `knob` gets a slider and a command line flag for free.
"""

import argparse
from dataclasses import field, fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Slider

FPS = 25
PAUSE = 25  # frames to hold the ending before it starts again


def knob(default, low, high, text: str):
    """A setting you can change, and the range that makes sense for it."""
    return field(default=default, metadata={"low": low, "high": high, "text": text})


def knobs(settings) -> list:
    return [f for f in fields(settings) if "low" in f.metadata]


def add_flags(parser: argparse.ArgumentParser, settings) -> None:
    for f in knobs(settings):
        about = f"{f.metadata['text']}: {f.metadata['low']} to {f.metadata['high']} (default {f.default})"
        parser.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default, help=about)


def from_flags(args: argparse.Namespace, settings):
    chosen = {f.name: getattr(args, f.name) for f in knobs(settings)}
    for f in knobs(settings):
        low, high = f.metadata["low"], f.metadata["high"]
        if not low <= chosen[f.name] <= high:
            raise SystemExit(f"--{f.name.replace('_', '-')} has to be between {low} and {high}")
    return settings(**chosen)


class Explorer:
    """`scene(figure, settings)` builds one run. It needs `frames` and `draw(frame)`."""

    def __init__(self, scene, settings, title: str):
        plt.style.use("dark_background")
        self.scene, self.settings = scene, settings
        self.window = plt.figure(figsize=(12, 7.5), num=title)
        rows = len(knobs(settings))
        self.picture, controls = self.window.subfigures(2, 1, height_ratios=[1, 0.05 * rows + 0.03])
        self.sliders = {}
        for i, f in enumerate(knobs(settings)):
            axes = controls.add_axes([0.32, 1 - (i + 1) / (rows + 0.5), 0.55, 0.6 / rows])
            low, high = f.metadata["low"], f.metadata["high"]
            step = 1 if isinstance(f.default, int) else None
            slider = Slider(axes, f.metadata["text"], low, high, valinit=getattr(settings, f.name), valstep=step)
            slider.on_changed(self._moved)
            self.sliders[f.name] = slider
        self.window.canvas.mpl_connect("key_press_event", self._key)
        self.changed, self.paused, self.frame = False, False, 0
        self.run = scene(self.picture, settings)

    def _moved(self, _value) -> None:
        self.changed = True

    def _key(self, event) -> None:
        if event.key == " ":
            self.paused = not self.paused

    def restart(self) -> None:
        """Run the simulation again with whatever the sliders say now."""
        self.settings = replace(self.settings, **{name: s.val for name, s in self.sliders.items()})
        self.picture.clear()
        self.run = self.scene(self.picture, self.settings)
        self.changed, self.frame = False, 0

    def tick(self, _=None) -> None:
        if self.changed:
            self.restart()
        self.run.draw(min(self.frame, self.run.frames - 1))
        if not self.paused:
            self.frame = (self.frame + 1) % (self.run.frames + PAUSE)

    def show(self) -> None:
        print("Drag a slider to run it again. Space pauses.")
        self.player = FuncAnimation(self.window, self.tick, interval=1000 / FPS, cache_frame_data=False)
        plt.show()

    def save(self, path: Path) -> None:
        if path.suffix == ".gif":
            film = FuncAnimation(self.window, self.tick, frames=self.run.frames, init_func=lambda: None)
            film.save(path, PillowWriter(FPS), dpi=60)
        else:
            self.run.draw(self.run.frames - 1)
            self.window.savefig(path, dpi=110)
        print(f"saved {path}")


def open_window(scene, settings, title: str, save: Path | None = None) -> None:
    if save:
        plt.switch_backend("agg")
    explorer = Explorer(scene, settings, title)
    explorer.save(save) if save else explorer.show()


def main(scene, settings, title: str, about: str) -> None:
    parser = argparse.ArgumentParser(description=about)
    add_flags(parser, settings)
    parser.add_argument("--save", type=Path, help="save a .gif or .png instead of opening a window")
    args = parser.parse_args()
    open_window(scene, from_flags(args, settings), title, args.save)
