import numpy as np

from galaxies import simulate as galaxies
from pendulums import render as pendulum_render
from pendulums import simulate as pendulums

ODD = pendulums.Settings(count=5, mass=0.4, length=1.6, gravity=5)


def test_pendulums_keep_their_energy():
    energy = pendulums.energy(pendulums.simulate(settings=ODD), ODD)
    assert np.abs(energy - energy[0]).max() < 1e-3


def test_a_tiny_gap_grows_a_lot():
    assert 0.8 < pendulums.growth_rate() < 2.5
    assert pendulums.growth_rate(pendulums.Settings(angle_1=10, angle_2=10)) < 0.4


def test_identical_pendulums_stay_identical():
    states = pendulums.simulate(settings=pendulums.Settings(count=3, spread=0))
    assert (states[:, 0] == states[:, 2]).all()


def test_rods_keep_their_length():
    joint, end = pendulums.tips(pendulums.simulate(1))
    assert np.allclose(np.linalg.norm(joint, axis=-1), 1) and np.allclose(np.linalg.norm(end - joint, axis=-1), 1)


def test_the_clip_shows_time_moving_forwards():
    clock = pendulum_render.clock(99)
    assert (np.diff(clock) > 0).all() and np.isclose(clock[-1], pendulum_render.LAST)


def test_cores_follow_newton():
    """The cores pull each other equally hard, so their balance point never moves."""
    *_, last = galaxies.run(galaxies.make(10, settings=galaxies.Settings(mass=0.3)), 400)
    assert np.allclose(last.cores[0] + 0.3 * last.cores[1], 0, atol=1e-12)


def test_a_galaxy_left_alone_stays_round():
    made = galaxies.make(500, settings=galaxies.Settings(miss=1e4, speed=0))
    *_, last = galaxies.run(made, 300)
    mine = made.galaxy == 0
    radius = np.linalg.norm(last.stars[mine] - last.cores[0], axis=1)
    assert np.median(np.abs(radius - made.radius[mine])) < 0.03


def test_the_fly_by_throws_stars_out():
    made = galaxies.make(2000)
    *_, last = galaxies.run(made)
    nearest = np.linalg.norm(last.stars[:, None] - last.cores, axis=2).min(1)
    assert (nearest > 1.5).mean() > 0.1  # nobody started further out than 1.25


def test_running_does_not_change_the_start():
    made = galaxies.make(50)
    before = made.stars.copy()
    list(galaxies.run(made, 5))
    assert (made.stars == before).all()
