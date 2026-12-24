# Compare detector configurations

Is my new geometry slower? Does a finer calorimeter cost memory? Run k4Bench once for each configuration,
changing only what you want to compare.

## Two geometries

```bash
ARGS="--enableGun --gun.particle e- --gun.energy '10*GeV' --gun.distribution uniform
      --random.enableEventSeed --random.seed 42"

k4bench --xml $K4GEO/FCCee/CLD/compact/CLD_o2_v09/CLD_o2_v09.xml \
        --events 200 --output-dir logs/before --ddsim-args="$ARGS"
k4bench --xml ~/k4geo/FCCee/CLD/compact/CLD_o2_v09/CLD_o2_v09.xml \
        --events 200 --output-dir logs/after --ddsim-args="$ARGS"
```

`--xml` takes any DD4hep compact file. If your version needs its own detector constructors, build and
install it first, and put its libraries on `LD_LIBRARY_PATH` as you would for `ddsim`.

Give each run its own `--output-dir`. By default the directory is named after the compact file, so the
second run would overwrite the first.

Compare them:

```python
import pandas as pd
from k4bench.analysis import load_event_timing, load_region_timing, load_results

for run in ["logs/before", "logs/after"]:
    result = load_results(run).iloc[0]
    events = load_event_timing(run)["baseline"].query("event_number > 0")
    print(run, result["wall_time_s"], result["peak_vmem_mb"], events["event_time_s"].median())

before, after = (load_region_timing(run)["baseline"]["at_location"].sum()
                 for run in ["logs/before", "logs/after"])
print(pd.DataFrame({"before": before, "after": after, "change": after.sub(before, fill_value=0)})
      .sort_values("change", key=abs, ascending=False).head())
```

The first part tells you whether the configurations differ, the second in which subdetector. Compare the
**median event time** for the speed of the simulation and the **wall time** for the cost of the whole run,
start-up included.

## Other events

Everything `ddsim` accepts goes into `--ddsim-args`, for example a steering file and physics events from a generator.
Copy HepMC files to a local disk first (this one has 2.3 GB), because `ddsim` cannot read them over the network:

```bash
xrdcp root://eospublic.cern.ch//eos/experiment/fcc/ee/generation/hepmc/p8_ee_Zbb_ecm91/events_noVtxSmear.hepmc zbb.hepmc

k4bench --xml $K4GEO/FCCee/CLD/compact/CLD_o2_v09/CLD_o2_v09.xml --events 50 \
        --ddsim-args="--steeringFile $CLDCONFIG/share/CLDConfig/cld_steer.py --inputFiles $PWD/zbb.hepmc"
```

Results from a particle gun do not carry over to physics events: 10 GeV electrons spend most of their
time in the electromagnetic calorimeter, while a Z → bb̄ event reaches the whole detector. Benchmark the
events you care about.

## Two Key4hep releases

Source each release in a **new shell** and use the same command in both:

```bash
source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh -r Mon
source setup.sh
```

For the FCC detectors and SiD this has already been done. The [dashboard](dashboard.md) shows every
nightly release since October 2026, and lists the packages that changed between any two.

## Make the comparison fair

- **Same machine, one after the other.** Different CPU models give different times. Avoid running
  anything else meanwhile.
- **Same events.** Fix the seed with `--random.enableEventSeed --random.seed 42`. A geometry change still
  alters the showers, so single events will differ; compare medians and sums.
- **Enough events.** A few hundred, so that rare expensive events average out.
- **Repeat both.** If two runs of the *same* configuration differ as much as your comparison, you have
  measured noise. [How reliable is a result?](../results/reliability.md) shows typical sizes.
