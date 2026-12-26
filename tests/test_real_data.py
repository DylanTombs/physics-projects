"""Uses the real CERN and LIGO files, so the first run downloads about 3 MB."""

import numpy as np
import pytest

from black_holes import render as holes
from black_holes import signal
from cern import event as ev
from cern import find_higgs


@pytest.fixture(scope="module")
def merger():
    return signal.load()


def test_the_event_has_four_muons_that_make_a_higgs():
    muons = ev.load().tables["GlobalMuons_V1"]
    assert len(muons) == 4 and 124 < ev.mass(muons) < 127


def test_two_back_to_back_muons_weigh_what_they_should():
    pair = [{"pt": 45.0, "eta": 0.0, "phi": 0.0}, {"pt": 45.0, "eta": 0.0, "phi": np.pi}]
    assert ev.mass(pair) == pytest.approx(90, abs=0.01)


def test_tracks_start_near_the_collision():
    starts = np.array([track[0] for track in ev.tracks(ev.load())])
    assert np.median(np.hypot(starts[:, 0], starts[:, 1])) < 0.05


def test_every_event_is_used_and_the_z_peak_is_there():
    found = find_higgs.masses(find_higgs.events())
    assert len(found) == 278
    assert found.between(120, 130).sum() == 13 and found.between(86, 96).sum() > 25


def test_our_clean_up_matches_ligos(merger):
    assert np.corrcoef(merger.clean, merger.published)[0, 1] > 0.95
    assert np.corrcoef(merger.clean, merger.predicted)[0, 1] > 0.8


def test_the_holes_only_get_closer(merger):
    before = merger.time < merger.merge
    assert (np.diff(merger.distance[before]) < 1).all()
    assert 700 < merger.distance[0] < 1200 and merger.distance[before][-1] < 400


def test_two_holes_become_one(merger):
    _, radii, distance = holes.holes(merger, merger.time[0])
    assert (radii > 0).all() and distance > 700
    _, radii, distance = holes.holes(merger, merger.time[-1])
    assert radii[1] == 0 and distance == 0


def test_the_clip_never_runs_backwards(merger):
    _, moments = holes.pace(merger)
    assert (np.diff(moments) >= -1e-9).all()
