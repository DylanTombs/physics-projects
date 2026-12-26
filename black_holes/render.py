"""python -m black_holes.render: watch the collision in step with the recording of it.

What's real: the recording, the masses, and how far apart and how fast the holes are, which come from the published prediction.
What isn't: the stars and the glowing discs are made up so you can see the holes (the real pair probably had no discs). Light
is bent by adding up both holes' pulls, which is an approximation. Playback slows down as the holes speed up.
"""

import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, zoom

from film import FPS, HEIGHT, SCALE, WIDTH, ease, out_folder, save_video

from . import signal

SECONDS = 4.5
FROM = 0.325  # show the last eighth of a second of the recording
MERGE_AT, ENDS_AT = 0.74, 0.89  # share of the clip when they touch, and when the recording runs out
PICTURE = 545  # height of the picture; the graph goes below
HORIZON = 2.953  # km of radius for every Sun of mass
R1, R2 = HORIZON * signal.MASS_1, HORIZON * signal.MASS_2
R_FINAL = HORIZON * signal.FINAL_MASS
CAMERA_KM, VIEW = 4700.0, 0.56
DISC_INNER = 1.7  # in hole radii
GREY, RED = (170, 176, 186), (255, 70, 60)


def _smooth_noise(rng, shape, blur) -> np.ndarray:
    n = gaussian_filter(rng.normal(size=shape), blur, mode=("nearest", "wrap"))
    return n / n.std()


def make_sky(seed: int = 6, height: int = 2048, width: int = 4096) -> np.ndarray:
    """A made-up night sky: a cloudy band like the Milky Way, plus stars."""
    rng = np.random.default_rng(seed)
    small = (height // 4, width // 4)
    up = (np.arange(height) / height - 0.5)[:, None] * np.pi
    around = np.arange(width)[None] / width * 2 * np.pi
    band = np.exp(-(((up - 0.16 * np.sin(around + 1)) / 0.17) ** 2))
    noise = lambda blur: _smooth_noise(rng, small, blur)
    cloud = np.clip(0.55 + 0.30 * noise(22) + 0.22 * noise(9) + 0.14 * noise(4), 0, 2)
    dust = np.clip(0.9 - 0.55 * np.maximum(noise(14), 0) - 0.3 * np.maximum(noise(5), 0), 0.1, 1)
    glow = band * zoom(cloud * dust, 4, order=1) * 0.16

    count = 34_000
    latitude = np.where(rng.random(count) < 0.55, rng.normal(0, 0.17, count), np.arcsin(rng.uniform(-1, 1, count)))
    longitude = rng.uniform(0, 2 * np.pi, count)
    warm = rng.random((count, 1)) < 0.3
    light = rng.lognormal(-1.5, 1.25, count)[:, None] * np.where(warm, [[1.0, 0.78, 0.55]], [[0.82, 0.9, 1.0]])
    row = np.clip(((latitude / np.pi + 0.5) * height).astype(int), 0, height - 1)
    stars = np.zeros((height, width, 3))
    np.add.at(stars, (row, (longitude / 2 / np.pi * width).astype(int) % width), light)
    stars = gaussian_filter(stars, (0.75, 0.75, 0), mode=("nearest", "wrap", "nearest"))
    return (glow[..., None] * [1.0, 0.86, 0.74] + 5.5 * stars).astype("f4")


def make_disc(seed: int = 2) -> np.ndarray:
    """Streaky brightness for the glowing discs: rows go outwards, columns go round."""
    rng = np.random.default_rng(seed)
    noise = lambda out, along: _smooth_noise(rng, (256, 2048), (out, along))
    return np.clip(0.62 + 0.26 * noise(2.2, 42) + 0.20 * noise(1.1, 16) + 0.15 * noise(5, 90), 0.06, 2).astype("f4")


@njit(fastmath=True)
def _read(texture, row, column):
    h, w = texture.shape
    row, column = min(max(row, 0.0), h - 1.001), column % w
    i, j = int(row), int(column)
    u, v, k = row - i, column - j, (j + 1) % w
    top = texture[i, j] * (1 - v) + texture[i, k] * v
    return top * (1 - u) + (texture[i + 1, j] * (1 - v) + texture[i + 1, k] * v) * u


@njit(fastmath=True)
def _disc_light(texture, x, y, vx, vy, radius, clock, reach, which):
    """Light (red, green, blue) and blocking where a ray crosses a disc. (x, y) is measured from the hole."""
    r = np.sqrt(x * x + y * y) / radius
    if not DISC_INNER < r < reach:
        return 0.0, 0.0, 0.0, 0.0
    around = (np.arctan2(y, x) - 5.0 * clock / r**1.5) / (2 * np.pi)  # the inside turns faster
    streak = _read(texture, (r - DISC_INNER) / 3.2 * 200, around * 2048 + 260 * np.log(r) + 700 * which)
    towards = (y * vx - x * vy) / (r * radius)
    shift = 1 / (1 - 0.42 * towards / np.sqrt(r)) * np.sqrt(1 - 0.8 / r)  # brighter where it moves towards you
    edge = min((r - DISC_INNER) / 0.25, 1.0) * min((reach - r) / (0.45 * (reach - DISC_INNER)), 1.0) ** 1.2
    heat = (DISC_INNER / r) ** 0.75 * shift
    light = streak * edge * (DISC_INNER / r) ** 1.3 * shift**3 * 5.5
    green, blue = min(0.13 + 0.52 * heat, 1.0), min(max(0.72 * heat - 0.22, 0.012), 1.1)
    return light, light * green, light * blue, min(0.95, edge * (0.4 + 0.7 * streak))


@njit(parallel=True, fastmath=True)
def _trace(camera, axes, centres, radii, reach, clock, sky, texture, out, glow):
    """Follow one light ray per pixel backwards from the camera, bending it as it passes the holes."""
    rows, columns = out.shape[:2]
    sky_rows, sky_columns = sky.shape[:2]
    for py in prange(rows):
        for px in range(columns):
            sx = (px + 0.5 - columns / 2) / columns * VIEW
            sy = (rows / 2 - py - 0.5) / columns * VIEW
            vx = axes[2, 0] + sx * axes[0, 0] + sy * axes[1, 0]
            vy = axes[2, 1] + sx * axes[0, 1] + sy * axes[1, 1]
            vz = axes[2, 2] + sx * axes[0, 2] + sy * axes[1, 2]
            n = np.sqrt(vx * vx + vy * vy + vz * vz)
            vx, vy, vz = vx / n, vy / n, vz / n
            x, y, z = camera[0], camera[1], camera[2]
            clear, swallowed = 1.0, False
            for _ in range(900):
                ax = ay = az = 0.0
                near = 1e9
                for q in range(2):
                    if radii[q] <= 0:
                        continue
                    dx, dy, dz = x - centres[q, 0], y - centres[q, 1], z - centres[q, 2]
                    d2 = dx * dx + dy * dy + dz * dz
                    d = np.sqrt(d2)
                    near = min(near, d / radii[q])
                    if d < radii[q]:
                        swallowed = True
                    # Light near one black hole: acceleration = -1.5 r h² x / d⁵, where h is the ray's sideways motion
                    a, b, c = dy * vz - dz * vy, dz * vx - dx * vz, dx * vy - dy * vx
                    k = -1.5 * radii[q] * (a * a + b * b + c * c) / (d2 * d2 * d)
                    ax, ay, az = ax + k * dx, ay + k * dy, az + k * dz
                if swallowed or (near > 22 and x * vx + y * vy + z * vz > 0):
                    break
                step = min(max(0.05 * near, 0.035), 1.6) * max(radii[0], radii[1])
                vx, vy, vz = vx + step * ax, vy + step * ay, vz + step * az
                n = np.sqrt(vx * vx + vy * vy + vz * vz)
                vx, vy, vz = vx / n, vy / n, vz / n
                x2, y2, z2 = x + step * vx, y + step * vy, z + step * vz
                if z * z2 < 0:  # crossed the flat plane the discs lie in
                    f = z / (z - z2)
                    hx, hy = x + f * (x2 - x), y + f * (y2 - y)
                    for q in range(2):
                        if radii[q] <= 0:
                            continue
                        r, g, b, block = _disc_light(
                            texture, hx - centres[q, 0], hy - centres[q, 1], vx, vy, radii[q], clock, reach[q], q
                        )
                        glow[py, px, 0] += clear * r
                        glow[py, px, 1] += clear * g
                        glow[py, px, 2] += clear * b
                        clear *= 1 - block
                x, y, z = x2, y2, z2
            if swallowed or clear < 0.01:
                continue
            a = (np.arcsin(min(max(vz, -1.0), 1.0)) / np.pi + 0.5) * (sky_rows - 2)
            b = (np.arctan2(vy, vx) / (2 * np.pi) % 1.0) * sky_columns
            i, j = int(a), int(b) % sky_columns
            u, v, k = a - i, b - int(b), (j + 1) % sky_columns
            for c in range(3):
                top = sky[i, j, c] * (1 - v) + sky[i, k, c] * v
                out[py, px, c] = clear * (top * (1 - u) + (sky[i + 1, j, c] * (1 - v) + sky[i + 1, k, c] * v) * u)


def pace(m: signal.Merger) -> tuple[np.ndarray, np.ndarray]:
    """Which moment of the recording to show when, so there's a steady turn or two every second."""
    before = m.time <= m.merge + 0.004
    turned = np.r_[0, np.cumsum(np.diff(m.time[before]) * m.speed[before][1:] ** 0.9)]
    on_screen = np.r_[turned / turned[-1] * MERGE_AT, np.linspace(MERGE_AT, ENDS_AT, (~before).sum() + 1)[1:]]
    clip = np.linspace(0, 1, 2001)
    return clip, gaussian_filter(np.interp(clip, on_screen, m.time), 30, mode="nearest")


def holes(m: signal.Merger, now: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Positions and radii (km) of the two holes, and how far apart they are. After the merger there's one."""
    joined = float(ease(now, m.merge - 0.003, m.merge + 0.004))
    if joined > 0.985:
        return np.zeros((2, 3)), np.array([R_FINAL, 0.0]), 0.0
    distance = float(np.interp(min(now, m.merge), m.time, m.distance)) * (1 - joined)
    angle = float(np.interp(now, m.time, m.turns)) + 0.6
    way = np.array([np.cos(angle), np.sin(angle), 0])
    share = signal.MASS_2 / (signal.MASS_1 + signal.MASS_2)  # they circle their balance point
    radii = np.array([R1 + joined * (R_FINAL - R1), R2 * (1 - joined)])
    return np.array([way * distance * share, -way * distance * (1 - share)]), radii, distance


def picture(m: signal.Merger, t: float, now: float, sky: np.ndarray, texture: np.ndarray) -> tuple[np.ndarray, float]:
    centres, radii, distance = holes(m, now)
    up, side = np.radians(24), np.radians(-90 + 14 * t)
    camera = CAMERA_KM * np.array([np.cos(up) * np.cos(side), np.cos(up) * np.sin(side), np.sin(up)])
    forward = -camera / CAMERA_KM
    right = np.cross(forward, [0, 0, 1.0])
    right = right / np.linalg.norm(right)
    axes = np.stack([right, np.cross(right, forward), forward])
    settled = float(ease(now, m.merge - 0.002, m.merge + 0.018))
    room = np.clip(0.52 * distance / np.array([radii[0], R2]), 2.9, 3.7)  # discs shrink as the holes close in
    reach = np.array([room[0] * (1 - settled) + 4.6 * settled, room[1]])

    rows = PICTURE * SCALE
    out, glow = np.zeros((rows * 2, WIDTH * 2, 3)), np.zeros((rows * 2, WIDTH * 2, 3))
    _trace(camera, axes, centres, radii, reach, 1.5 + 4 * t, sky, texture, out, glow)
    half = lambda a: a.reshape(rows, 2, WIDTH, 2, 3).mean((1, 3))
    glow = half(glow)
    glow = glow + 0.45 * sum(gaussian_filter(glow, (s * SCALE, s * SCALE, 0)) for s in (5, 20)) / 2
    light = 1.5 * half(out) + 1.25 * glow
    return (255 * np.clip(1 - np.exp(-light), 0, 1) ** (1 / 2.2)).astype("u1"), distance


def draw_frame(m: signal.Merger, t: float, now: float, sky: np.ndarray, texture: np.ndarray) -> np.ndarray:
    holes_picture, distance = picture(m, t, now, sky, texture)
    k = 2 * SCALE  # the graph is drawn at twice the size, then shrunk
    image = Image.new("RGB", (WIDTH * 2, HEIGHT * 2), (10, 11, 14))
    image.paste(Image.fromarray(holes_picture).resize((WIDTH * 2, PICTURE * k)), (0, 0))
    draw = ImageDraw.Draw(image, "RGBA")
    left, right, middle, tall = 40, 1040, 742, 100

    def words(x, y, text, size, colour, anchor="la"):
        draw.text((x * k, y * k), text, font=ImageFont.load_default(size * k), fill=colour, anchor=anchor)

    def line(x, y, colour, width):
        draw.line(list(zip(x * k, y * k)), fill=colour, width=round(width * k), joint="curve")

    x = left + (right - left) * (m.time - m.time[0]) / (m.time[-1] - m.time[0])
    cleaned = float(ease(t, 0.05, 0.19))
    size = np.abs(m.predicted).max()
    raw = m.raw / np.abs(m.raw).max()
    line(x, middle - tall * (raw * (1 - cleaned) + 0.86 * m.clean / size * cleaned), GREY, 2)
    words(left, 562, "LIGO recording, 14 Sep 2015", 24, (235, 237, 240))
    words(right, 562, "raw" if cleaned < 0.5 else "noise removed", 24, GREY, "ra")
    so_far = m.time <= now
    if cleaned >= 1 and so_far.sum() > 2:
        y = middle - tall * 0.86 * m.predicted[so_far] / size
        line(x[so_far], y, RED, 3.4)
        head = x[so_far][-1]
        draw.line([head * k, 640 * k, head * k, 850 * k], fill=(255, 255, 255, 120), width=round(1.4 * k))
        draw.ellipse([(head - 7) * k, (y[-1] - 7) * k, (head + 7) * k, (y[-1] + 7) * k], fill=RED)
        words(left, 596, "Einstein's prediction", 24, (255, 90, 80))
    words(left, 858, f"{m.time[-1] - m.time[0]:.1f} seconds of real time", 21, (130, 136, 146))
    words(left, 20, f"{distance:.0f} km apart" if distance > 0 else "merged", 26, (235, 237, 240))
    return np.asarray(image.resize((WIDTH, HEIGHT), Image.LANCZOS))


def frames():
    m, sky, texture = signal.load(start=FROM), make_sky(), make_disc()
    clip, moments = pace(m)
    for t in np.linspace(0, 1, int(SECONDS * FPS)):
        yield draw_frame(m, t, float(np.interp(t, clip, moments)), sky, texture)


if __name__ == "__main__":
    save_video(out_folder(__file__) / "black-holes.mp4", frames())
