# 5 physics projects to code from scratch

Simulations you can change and watch. Drag a slider and it runs again. The guide: [dylantombs.github.io/guides/physics](https://dylantombs.github.io/guides/physics/).

| | Project | What you can change |
|---|---|---|
| 1 | [desk-rocket](https://github.com/DylanTombs/desk-rocket) (its own repo) | Wind, gravity, the engine and the controller |
| 2 | [`galaxies/`](galaxies/) | Mass, speed, how close they pass and how they're tilted |
| 3 | [`cern/`](cern/) | The Higgs boson's mass, how many there are, and how blurry the detector is |
| 4 | [`pendulums/`](pendulums/) | Angles, lengths, weights, gravity and friction |
| 5 | [`black_holes/`](black_holes/) | The mass of each black hole and how far away they are |

## Start

Needs Python 3.10+.

```bash
git clone https://github.com/DylanTombs/physics-projects
cd physics-projects
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then open one:

```bash
python -m black_holes
python -m galaxies
python -m pendulums
python -m cern
```

Every slider is also an option, like `python -m black_holes --mass-1 60 --mass-2 10`. Add `--help` to see them all, or `--save clip.gif` to keep one.

## Black holes

![Two black holes spiralling together, with the wave they make over LIGO's recording](img/black_holes.gif)

Two black holes spiral in and merge. The red line is the wave your pair would make, laid over LIGO's real 2015 recording.

- **Make them lighter:** the pitch climbs much higher before they merge.
- **Make one much heavier:** it barely moves while the small one circles it.
- **Find LIGO's answer:** change the masses until the match is highest. LIGO's was about 36 and 31 Suns.

The physics is in [`simulate.py`](black_holes/simulate.py). The very last moment is an approximation, because the full answer needs a supercomputer.

## Galaxies

![Two galaxies passing each other and pulling out long tails](img/galaxies.gif)

Two galaxies fly past each other and gravity pulls their stars into tails.

- **Turn a galaxy's tilt past 90 degrees** so it spins the other way: it loses about half as many stars.
- **Double the approach speed:** they pass too quickly to do much damage.
- **Make the second one tiny:** the big one hardly notices.

Stars feel the two centres but not each other, the shortcut from [Toomre and Toomre's 1972 paper](https://articles.adsabs.harvard.edu/pdf/1972ApJ...178..623T).

## Pendulums

![40 double pendulums that start together and split apart](img/pendulums.gif)

Release a crowd of double pendulums almost identically and watch them split.

- **Start them at a small angle:** no chaos, they stay together.
- **Shrink the starting difference:** they split later, but they still split.
- **Try the Moon's gravity:** the same chaos in slow motion.

## CERN

![Simulated Higgs decays filling in a bump over CERN's real events](img/cern.gif)

Simulate Higgs bosons falling apart and lay them over CERN's real events.

- **Slide the mass:** the red bump only lines up with the real events near 125.
- **Turn up the blur:** a worse detector smears the bump until you can't see it.
- **Set the Higgs events to 0:** that's what the data would look like without one.

## The clips from the reel

![The black hole clip from the reel](img/ligo.jpg)

Each folder also has a `render.py` that draws the video version, like `python -m black_holes.render` (needs [ffmpeg](https://ffmpeg.org/)). The glowing discs and stars in the black hole one are made up for looks.

## Credits

- [CMS open data](https://opendata.cern.ch/record/5200) from CERN (CC0). The detector in the CERN clip comes from CMS's own viewer, [ispy-webgl](https://github.com/cms-outreach/ispy-webgl) (MIT).
- [LIGO's recording of GW150914](https://gwosc.org/events/GW150914/) from the Gravitational Wave Open Science Center (CC BY 4.0).

Not connected to CERN or LIGO. More: [maths-simulations](https://github.com/DylanTombs/maths-simulations). MIT licence.
