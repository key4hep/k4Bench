# Find the expensive subdetector

There are two ways to ask what a subdetector costs. They answer different questions, and k4Bench
measures both:

- **How much time is spent inside it?** Every run records the Geant4 stepping time in each subdetector.
- **How much would I save without it?** A sweep removes one subdetector at a time and runs again.

## Run a sweep

List the names your geometry uses:

```bash
ALLEGRO=$K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v04/ALLEGRO_o1_v04.xml
k4bench --xml $ALLEGRO --list-detectors
```

Then remove the ones you are interested in:

```bash
STEERING=$FCCCONFIG/FullSim/ALLEGRO/ALLEGRO_o1_v04/SteeringFile_ALLEGRO_o1_v04.py
k4bench --xml $ALLEGRO --sweep-detectors ECalBarrel EMEC_turbine DCH_v2 --events 200 \
        --ddsim-args="--steeringFile $STEERING --enableGun --gun.particle e- --gun.energy '10*GeV'
                      --gun.distribution uniform --crossingAngleBoost 0
                      --random.enableEventSeed --random.seed 42"
```

This makes four runs: `baseline` with the full detector, then `no_ECalBarrel`, `no_EMEC_turbine` and
`no_DCH_v2`. `--sweep` removes every subdetector in turn, which takes one run for each.

## Read the result

Put both measures side by side:

```python
import pandas as pd
from k4bench.analysis import load_region_timing, load_results

run = "logs/ALLEGRO_o1_v04"
wall = load_results(run).set_index("label")["wall_time_s"]
regions = load_region_timing(run)
inside = regions["baseline"]["at_location"].sum()

names = ["ECalBarrel", "EMEC_turbine", "DCH_v2"]
print(pd.DataFrame({
    "inside": inside[names],
    "saved": [wall["baseline"] - wall[f"no_{name}"] for name in names],
}))
```

`inside` is the stepping time in the subdetector, `saved` the wall time you gain by removing it, both in seconds.
They usually differ, and the order can differ too:

- **More saved than spent inside:** building the subdetector and preparing its geometry for navigation also takes
  time, before the first event. This is paid once per run, so it matters most in short runs.
- **Less saved than spent inside:** the particles do not disappear with the subdetector. They go on into
  the next one, and the time appears there.

To see where time moved, compare the two runs subdetector by subdetector:

```python
without = regions["no_ECalBarrel"]["at_location"].sum()
print(without.sub(inside, fill_value=0).sort_values())
```

Use **stepping time** to decide what to optimise, and **removal** to learn what the detector as a whole
would gain. Savings from removing different subdetectors do not add up to the total.

## Where tracks run, and where they come from

Stepping time is recorded in two ways:

```python
regions["baseline"]["at_location"].sum().nlargest(5)
regions["baseline"]["by_birth"].sum().nlargest(5)
```

`at_location` charges a step to the subdetector it happens in, `by_birth` to the one where the track was
created. A subdetector that is high in the first list and low in the second spends its
time on tracks created elsewhere. Making it cheaper means dealing with incoming particles, not with its own showers.

## Keep or remove a group

`--include-only` and `--exclude-only` make a single run, without the full detector to compare with:

```bash
k4bench --xml $ALLEGRO --include-only VertexInnerBarrel DCH_v2 --events 200 --ddsim-args="..."
k4bench --xml $ALLEGRO --exclude-only ECalBarrel HCalBarrel --events 200 --ddsim-args="..."
```

k4Bench never changes your geometry files. It runs `ddsim` on a temporary copy without the subdetector.
What the subdetector occupied is left as the volume around it, often vacuum. Subdetectors placed inside
a removed one disappear with it.

## Before you trust a small difference

Small differences are often noise. A light part whose removal seems to make the run slower is a typical sign. And
if the full-detector run happens to be slow, every subdetector looks expensive. Repeat the sweep before drawing a conclusion; see
[How reliable is a result?](../results/reliability.md)
