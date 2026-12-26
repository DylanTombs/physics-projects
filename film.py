"""Shared by every project: drawing thousands of glowing dots, titles, downloads and saving video.

Change the size and smoothness with SCALE and FPS, e.g. `SCALE=2 FPS=60 python -m galaxies.render`.
"""

import os
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, zoom

SCALE, FPS = int(os.environ.get("SCALE", "1")), int(os.environ.get("FPS", "30"))
WIDTH, HEIGHT = 1080 * SCALE, 900 * SCALE


def ease(t, start: float = 0.0, end: float = 1.0):
    """0 before `start`, 1 after `end`, smooth in between."""
    x = np.clip((t - start) / (end - start), 0, 1)
    return x * x * (3 - 2 * x)


def splat(xy: np.ndarray, light: np.ndarray, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """Add up the light of many points. xy: (n, 2) in pixels, light: (n, 3). Each point is shared by 4 pixels."""
    corner = np.floor(xy).astype(int)
    part = xy - corner
    out = np.zeros((height * width, 3))
    for dx in (0, 1):
        for dy in (0, 1):
            x, y = corner[:, 0] + dx, corner[:, 1] + dy
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            share = (np.abs(1 - dx - part[:, 0]) * np.abs(1 - dy - part[:, 1]))[inside]
            pixel = (y * width + x)[inside]
            for c in range(3):
                out[:, c] += np.bincount(pixel, share * light[inside, c], height * width)
    return out.reshape(height, width, 3)


def bloom(image: np.ndarray, strength: float, sizes: tuple[float, ...]) -> np.ndarray:
    """A soft glow. Blurred at quarter size, which looks the same and is much faster."""
    h, w = image.shape[:2]
    small = image.reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3))
    glow = sum(gaussian_filter(small, (s * SCALE / 4, s * SCALE / 4, 0)) for s in sizes) / len(sizes)
    return image + strength * zoom(glow, (4, 4, 1), order=1)


def develop(light: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Turn light into a picture without harsh clipping, like film does."""
    return (255 * np.clip(1 - np.exp(-np.maximum(light, 0) * exposure), 0, 1) ** (1 / 2.2)).astype("uint8")


def title(picture: np.ndarray, big: str, small: str) -> np.ndarray:
    image = Image.fromarray(picture)
    draw = ImageDraw.Draw(image)
    draw.text((46 * SCALE, 32 * SCALE), big, font=ImageFont.load_default(48 * SCALE), fill="white")
    draw.text((48 * SCALE, 94 * SCALE), small, font=ImageFont.load_default(28 * SCALE), fill=(206, 216, 230))
    return np.asarray(image)


def download(url: str, path: Path) -> Path:
    """Fetch a file once and keep it."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def save_video(path: Path, frames: Iterable[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}"]
    cmd += ["-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for count, frame in enumerate(frames, 1):
        encoder.stdin.write(np.ascontiguousarray(frame, "uint8").tobytes())
        print(f"\rframe {count}", end="", flush=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg couldn't write the video")
    print(f"\nsaved {path}")


def out_folder(module_file: str) -> Path:
    return Path(module_file).parent / "out"
