import numpy as np
import pytest

import film


def test_splat_keeps_all_the_light():
    image = film.splat(np.array([[10.3, 20.7], [30.0, 5.0]]), np.array([[1.0, 2, 3], [4, 5, 6]]), 40, 50)
    assert np.allclose(image.sum((0, 1)), [5, 7, 9])


def test_splat_ignores_points_outside():
    assert film.splat(np.array([[-50.0, 0], [1e4, 1e4]]), np.ones((2, 3)), 40, 50).sum() == 0


def test_ease_goes_from_0_to_1():
    assert film.ease(-1) == 0 and film.ease(0.5) == 0.5 and film.ease(2) == 1


def test_develop_never_clips_harshly():
    picture = film.develop(np.array([[[-1.0, 0, 1e6]]]))
    assert picture.dtype == np.uint8 and list(picture[0, 0]) == [0, 0, 255]


def test_download_uses_the_saved_copy(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("kept")
    assert film.download("https://example.invalid/", path).read_text() == "kept"


def test_a_failed_download_leaves_no_file(tmp_path, monkeypatch):
    class Missing:
        content = b"not found"

        def raise_for_status(self):
            raise film.requests.HTTPError("404")

    monkeypatch.setattr(film.requests, "get", lambda *a, **k: Missing())
    with pytest.raises(film.requests.HTTPError):
        film.download("https://example.invalid/", tmp_path / "b.txt")
    assert not (tmp_path / "b.txt").exists()
