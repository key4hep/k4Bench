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

![Three measures of cost for ECalBarrel, EMEC_turbine and DCH_v2](../assets/figures/subdetector-cost-light.png#only-light){ width="760" }
![Three measures of cost for ECalBarrel, EMEC_turbine and DCH_v2](../assets/figures/subdetector-cost-dark.png#only-dark){ width="760" }

*Mean of three sweeps with the command above. Key4hep nightly of 24 December 2026, AMD EPYC 7702. Your numbers will differ.*

Which one is the most expensive? By stepping time, the calorimeter barrel. By what you save, the drift
chamber. Both are right.

**Removing the drift chamber saves far more than the time spent inside it.** The event loop gets shorter by just
that time. The rest is saved before the first event. The logs show a long pause after Geant4 has printed its
physics tables, and it is much shorter without the drift chamber. Stack samples taken during the pause were all in
the code that prepares Geant4's navigation (voxelisation). This cost is paid once per run: it dominates short
tests, and matters little in a production job with thousands of events.

**Removing the barrel calorimeter saves less than the time spent inside it**, because time appears elsewhere. See where
by comparing the two runs:

```python
from k4bench.analysis import load_region_timing

regions = load_region_timing("logs/ALLEGRO_o1_v04")
full = regions["baseline"]["at_location"].sum()
without = regions["no_ECalBarrel"]["at_location"].sum()
print(without.sub(full, fill_value=0).sort_values())
```

In our runs, the hadronic calorimeter behind the barrel (`HCalBarrel`) went from almost nothing to one of the more
expensive parts, while the drift chamber became cheaper. The likely reason is that electrons no longer stopped by the
barrel shower further out, and that fewer particles scatter back into the drift chamber. The benchmark shows the shift
in time; it does not follow the particles.

So use **stepping time** to decide what to optimise, and **removal** to learn what the detector as a whole
would gain. Savings from removing different subdetectors do not add up to the total.

## Where tracks run, and where they come from

Stepping time is recorded in two ways:

```python
regions["baseline"]["at_location"].sum().nlargest(5)
regions["baseline"]["by_birth"].sum().nlargest(5)
```

`at_location` charges a step to the subdetector it happens in, `by_birth` to the one where the track was
created. A subdetector that is high in the first list and low in the second, like the drift chamber here, spends its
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

Small differences are often noise. In the nightly sweeps, a light part such as the barrel muon tagger seems to save
time on one night and to cost time on the next. And if the full-detector run happens to be slow, every
subdetector looks expensive. Repeat the sweep before drawing a conclusion; see
[How reliable is a result?](../results/reliability.md)
