import importlib

import numpy as np
import pytest

import explore
from black_holes import simulate as black_holes
from cern import simulate as cern


@pytest.mark.parametrize(
    "name, slider, value",
    [
        ("galaxies", "mass", 0.3),
        ("pendulums", "gravity", 1.6),
        ("cern", "higgs_mass", 140.0),
        ("black_holes", "mass_1", 60.0),
    ],
)
def test_moving_a_slider_runs_it_again(name, slider, value):
    explore.plt.switch_backend("agg")
    module = importlib.import_module(f"{name}.__main__")
    window = explore.Explorer(module.Scene, module.Settings(), name)
    window.tick()
    window.sliders[slider].set_val(value)
    window.tick()
    window.run.draw(window.run.frames - 1)
    assert getattr(window.settings, slider) == value
    explore.plt.close("all")


def test_lighter_holes_make_a_higher_note():
    light, heavy = (black_holes.simulate(black_holes.Settings(m, m)) for m in (10.0, 60.0))
    assert light.pitch.max() > 3 * heavy.pitch.max()


def test_the_wave_matches_ligos():
    score = lambda m: black_holes.compare(black_holes.simulate(black_holes.Settings(m, 0.86 * m))).score
    assert score(35.6) > 0.8 and score(35.6) > score(15.0) and score(35.6) > score(60.0)


def test_simulated_higgs_adds_back_up():
    four = cern.decays(cern.Settings(blur=0), 500)
    assert np.allclose(cern.mass_of(four), 125)


def test_the_real_mass_fits_best():
    fit = lambda m: cern.compare(cern.Settings(higgs_mass=m), cern.decays(cern.Settings(higgs_mass=m))).better
    assert fit(125.0) > max(fit(112.0), fit(138.0))
