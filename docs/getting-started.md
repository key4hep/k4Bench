# Getting started

Install k4Bench, time one simulation and read the result. You need Linux with
[CVMFS](https://cernvm.cern.ch/fs/), such as lxplus.

## Install

```bash
git clone https://github.com/key4hep/k4Bench.git
cd k4Bench
source setup.sh
```

`setup.sh` loads the latest Key4hep nightly, installs `k4bench` in a virtual environment and builds the
plugins that time events and subdetectors. The first time takes a few minutes. **Source it again in
every new shell.**

To benchmark a particular Key4hep build, source that build first; `setup.sh` then keeps it:

```bash
source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh -r Fri
source setup.sh
```

??? note "Install from PyPI"
    `pip install k4bench` is enough to [analyse results](guides/python.md) on Linux, macOS or WSL with
    Python 3.13 or newer. Inside a Key4hep environment, use `pip install --no-deps k4bench` to keep the
    packages of the stack. This version can also run benchmarks, but without the plugins: you get the
    time and memory of the whole run, not those of events, subdetectors or algorithms.

## Run a benchmark

Shoot ten 10 GeV electrons at the ALLEGRO detector:

```bash
k4bench --xml $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v04/ALLEGRO_o1_v04.xml --events 10 \
        --ddsim-args="--enableGun --gun.particle e- --gun.energy '10*GeV' --gun.distribution uniform"
```

`--xml` is the detector. Everything in `--ddsim-args` goes to `ddsim` unchanged. After a few minutes,
k4Bench prints a table with one row for each run:

```text
Label          Wall(s)    RSS(MB)  CPU usr(s)   Out(MB)     ev/s   RC
baseline           ...        ...         ...       ...      ...    0
```

It shows the elapsed time, the largest memory use, the CPU time, the size of the output file, the events per
second and the exit code. `RC` is 0 if the run succeeded.

## Read the result

Do not divide the wall time by the number of events yet. See how much of it was spent on events at all:

```python
from k4bench.analysis import load_event_timing, load_region_timing, load_results

run = "logs/ALLEGRO_o1_v04"
wall = load_results(run)["wall_time_s"].iloc[0]
events = load_event_timing(run)["baseline"]["event_time_s"].sum()
print(f"{events:.1f} s of {wall:.1f} s were spent on events")

regions = load_region_timing(run)["baseline"]
print(regions["at_location"].sum().nlargest(3))
```

With ten events, it is only a small part. The rest is start-up: building the geometry and initialising
Geant4, once per run. **A short run mostly measures the start-up**; use a few hundred events to compare
detectors.

The last line lists the subdetectors in which Geant4 spent most time. For electrons of this energy, expect the
electromagnetic calorimeters, `ECalBarrel` and `EMEC_turbine`, at the top: this is where they shower.

## Where next

- [Show your own results](guides/dashboard.md#show-your-own-results) opens this run in a local dashboard.
- [Find the expensive subdetector](guides/subdetector-cost.md) measures what each one really costs.
- [Compare detector configurations](guides/compare.md) covers your own geometry and physics events.
- [How reliable is a result?](results/reliability.md) tells you how large a difference must be to count.
- All files of a run are in `logs/ALLEGRO_o1_v04/`; see [Output files](reference/output-files.md).
