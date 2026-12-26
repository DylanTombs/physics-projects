"""python -m cern.find_higgs: look for the Higgs yourself, in every four-lepton event CMS released from 2011 and 2012.

Adds up the energy and momentum of the four particles in each event to get the mass of what they came from, then draws a
histogram. The Higgs is the small bump near 125 GeV. The peak near 91 GeV is a different particle, the Z.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from film import download, out_folder

URL = "https://opendata.cern.ch/record/5200/files/{}.csv"
DATA = Path(__file__).parent / "data"
KINDS = ("4mu", "4e", "2e2mu")


def events() -> pd.DataFrame:
    names = [f"{kind}_{year}" for kind in KINDS for year in (2011, 2012)]
    return pd.concat([pd.read_csv(download(URL.format(n), DATA / f"{n}.csv")).assign(kind=n) for n in names])


def masses(table: pd.DataFrame) -> pd.Series:
    """Mass of the four particles together: the square root of E² - p²."""
    energy, px, py, pz = (sum(table[f"{part}{i}"] for i in range(1, 5)) for part in ("E", "px", "py", "pz"))
    return np.sqrt(energy**2 - px**2 - py**2 - pz**2)


def main() -> None:
    table = events()
    found = masses(table)
    window = found.between(120, 130)
    print(f"{len(table)} events, {window.sum()} of them between 120 and 130 GeV")
    figure, axes = plt.subplots(figsize=(9, 5))
    axes.hist(found, bins=np.arange(70, 182, 3), color="#1f3fbf")
    axes.axvspan(120, 130, color="#e02020", alpha=0.15, label="where the Higgs shows up")
    axes.set(xlabel="mass of the four particles (GeV)", ylabel="events", title="Four-lepton events, CMS 2011-2012")
    axes.legend()
    path = out_folder(__file__) / "higgs.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
