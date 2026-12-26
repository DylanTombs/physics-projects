"""python -m cern.render: draw the collision growing out of the middle of the detector.

The tracks, energy hits and detector are real. Only the growing and the camera move are ours.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from film import FPS, HEIGHT, SCALE, WIDTH, ease, out_folder, save_video

from . import event as ev

SECONDS = 4.5
DRAW = 2 * SCALE  # drawn at twice the size, then shrunk, for clean lines
RED, YELLOW = (255, 40, 40, 255), (255, 214, 0, 235)


def corners(row: dict, side: str) -> np.ndarray:
    return np.array([row[f"{side}_{i}"] for i in (1, 2, 3, 4)])


def energy_boxes(rows: list[dict], least: float, scale: float, longest: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """A box on every detector cell that was hit, longer for more energy (GeV)."""
    boxes = []
    for row in rows:
        if row["energy"] < least:
            continue
        front, back = corners(row, "front"), corners(row, "back")
        out = (back - front) / np.linalg.norm(back - front, axis=1, keepdims=True)
        boxes.append((front, front + out * min(row["energy"] * scale, longest)))
    return boxes


class Camera:
    """Starts inside the detector and pulls back out."""

    def __init__(self, t: float):
        self.back = float(ease(t, 0.22, 0.85))
        distance = 3.3 + 17.7 * self.back
        side, up = np.radians(62 - 38 * float(ease(t))), np.radians(12 + 6 * self.back)
        self.forward = -np.array([np.sin(side) * np.cos(up), np.sin(up), np.cos(side) * np.cos(up)])
        self.place = -self.forward * distance
        right = np.cross(self.forward, [0, 1, 0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)

    def see(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        away = np.asarray(points) - self.place
        depth = away @ self.forward
        zoom = 1080 * DRAW * 1.12 / np.maximum(depth, 0.05)
        x = 540 * DRAW + away @ self.right * zoom
        y = 900 * DRAW * (0.53 + 0.05 * self.back) - away @ self.up * zoom
        return np.stack([x, y], -1), depth


class Pen:
    def __init__(self, camera: Camera):
        self.image = Image.new("RGB", (1080 * DRAW, 900 * DRAW), "black")
        self.draw, self.camera = ImageDraw.Draw(self.image, "RGBA"), camera

    def lines(self, pieces: np.ndarray, colour, width: float) -> None:
        flat, depth = self.camera.see(pieces)
        for (a, b), near in zip(flat, depth.min(1)):
            if near > 0.3:
                self.draw.line([*a, *b], fill=colour, width=max(1, round(width * DRAW)))

    def path(self, points: np.ndarray, colour, width: float) -> None:
        flat, depth = self.camera.see(points)
        flat = flat[depth > 0.1]
        if len(flat) > 1:
            self.draw.line([tuple(p) for p in flat], fill=colour, width=round(width * DRAW), joint="curve")

    def box(self, front: np.ndarray, back: np.ndarray, fill, edge, width: float = 0.6) -> None:
        (a, b), depth = self.camera.see(np.stack([front, back]))
        if depth.min() < 0.3:
            return
        sides = [[a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]] for i in range(4)]
        for face in (list(a), list(b), *sides):
            shape = [tuple(p) for p in face]
            self.draw.polygon(shape, fill=fill)
            self.draw.line([*shape, shape[0]], fill=edge, width=max(1, round(width * DRAW)))

    def words(self, x: float, y: float, text: str, size: float, colour) -> None:
        font = ImageFont.load_default(size * DRAW)
        self.draw.multiline_text((x * DRAW, y * DRAW), text, font=font, fill=colour, spacing=7 * DRAW)

    def finished(self) -> np.ndarray:
        return np.asarray(self.image.resize((WIDTH, HEIGHT), Image.LANCZOS))


def frames():
    event = ev.load()
    table = event.tables
    tracks, muons, mass = ev.tracks(event), ev.muon_paths(event), ev.mass(table["GlobalMuons_V1"])
    print(f"{len(tracks)} tracks, {len(muons)} muons, together {mass:.1f} GeV")
    outer = ev.detector_lines("DTs3D_V1")
    tracker = ev.detector_lines("SiStripTOB3D_V1")[::6]
    pixels = ev.detector_lines("PixelBarrel3D_V2")[::3]
    light = energy_boxes(table["EBRecHits_V2"], 0.3, 0.12, 0.9) + energy_boxes(table["EERecHits_V2"], 0.8, 0.06, 0.9)
    heavy = energy_boxes(table["HBRecHits_V2"], 0.6, 0.16, 1.2)
    chambers = [(corners(c, "front"), corners(c, "back")) for c in table["MuonChambers_V1"]]
    near = lambda c: min(np.linalg.norm(m - (c[0].mean(0) + c[1].mean(0)) / 2, axis=1).min() for m in muons)
    chambers = [c for c in chambers if near(c) < 1.0]  # only the ones a muon went through

    count = int(SECONDS * FPS)
    for t in np.linspace(0, 1, count):
        pen = Pen(Camera(t))
        back = pen.camera.back
        pen.lines(outer, (135, 150, 170, int(20 + 125 * back)), 0.7)
        pen.lines(tracker, (90, 120, 150, int(85 - 45 * back)), 0.5)
        pen.lines(pixels, (110, 140, 170, int(110 - 70 * back)), 0.5)
        grown, hit, lit = (float(ease(t, *when)) for when in ((0, 0.30), (0.28, 0.42), (0.55, 0.8)))
        for path in tracks:
            pen.path(path[: max(2, int((np.hypot(path[:, 0], path[:, 1]) <= 1.4 * grown).sum()))], YELLOW, 1.1)
        if hit > 0:
            for a, b in heavy:
                pen.box(a, a + (b - a) * hit, (60, 120, 255, 95), (110, 160, 255, 200))
            for a, b in light:
                pen.box(a, a + (b - a) * hit, (30, 200, 70, 120), (90, 240, 120, 220))
        if lit > 0:
            for a, b in chambers:
                pen.box(a, b, (255, 40, 40, int(26 * lit)), (255, 90, 90, int(190 * lit)), 0.9)
        reach = 1.4 * grown + 11 * float(ease(t, 0.28, 0.85))
        for path in muons:
            pen.path(path[: max(2, int((np.linalg.norm(path, axis=1) <= reach).sum()))], RED, 3.4)
        pen.draw.rectangle([0, 0, 500 * DRAW, 122 * DRAW], fill=(0, 0, 0, 255))
        note = "CMS Experiment at the LHC, CERN\nData recorded: 2012-Jul-20 11:38 GMT\nRun / Event: 199319 / 1203594102"
        pen.words(30, 22, note, 23, (235, 235, 235))
        if t > 0.8:
            pen.words(30, 838, f"4 muons: mass = {mass:.1f} GeV", 32, (255, 70, 70))
        yield pen.finished()


if __name__ == "__main__":
    save_video(out_folder(__file__) / "collision.mp4", frames())
