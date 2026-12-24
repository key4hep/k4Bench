# Benchmark reconstruction

`k4bench k4run` runs a Gaudi job and measures every algorithm and service in it. Your options file stays
as it is.

## Run a job

This reconstructs simulated Z → bb̄ events in CLD, once as usual and once with truth tracking. The input is
public:

```bash
curl -fo zbb.edm4hep.root https://k4bench-data.web.cern.ch/inputs/reco/CLD/CLD_o2_v09/p8_ee_Zbb_ecm91_100ev_seed42.edm4hep.root

k4bench k4run CLDReconstruction.py --stage-dir $CLDCONFIG/share/CLDConfig --events 20 \
        --k4run-args="--inputFiles $PWD/zbb.edm4hep.root --outputBasename reco --cms 91
                      --compactFile $K4GEO/FCCee/CLD/compact/CLD_o2_v09/CLD_o2_v09.xml" \
        --variant truth_tracking=--truthTracking \
        --memory-events 20
```

- `--stage-dir` copies a directory into the working directory of each run, for options files that read
  others next to them. Leave it out if yours does not.
- `--k4run-args` holds the arguments of the job. Use **absolute paths**: every run has a directory of its
  own.
- `--variant` adds a run with extra arguments, to compare with the `baseline`.
- `--memory-events` adds an untimed run that [follows the memory](#find-what-holds-the-memory).

The summary at the end has one row for `baseline` and one for `variant_truth_tracking`. If the times differ, the
next question is which algorithm made the difference.

## Find the expensive algorithm

```python
from k4bench.analysis import load_component_timing

timing = load_component_timing("logs/CLDReconstruction")
for label, job in timing.items():
    per_event = job.execute["wall_s"].iloc[1:].mean()    # without the first event
    print(label, per_event.nlargest(4).round(2), sep="\n")
```

![Mean time per event of the slowest algorithms, with and without truth tracking](../assets/figures/algorithms-light.png#only-light){ width="760" }
![Mean time per event of the slowest algorithms, with and without truth tracking](../assets/figures/algorithms-dark.png#only-dark){ width="760" }

*20 events, the first one excluded. Key4hep nightly of 24 December 2026, AMD EPYC 7702. Your numbers will differ.*

In this run, events take longer with truth tracking, but hardly because of the track finder itself. The largest part of
the extra time is in `VertexFinder`, an algorithm the option does not touch directly. It also executes many more
instructions, so it really does more work. It receives different tracks, which may well be the reason, but these
numbers alone do not prove it.

A component's time leaves out the components it calls, so the times add up. Look at all of them after a
change, not just at the algorithm you edited.

!!! warning "Small differences"
    With a single run of a few events, a change of some percent can be noise. Compare
    `job.execute["instructions"]` as well: the number of instructions hardly depends on what else the machine is
    doing.

## Separate start-up from events

```python
print(timing["baseline"].phase_seconds())
print(timing["baseline"].lifecycle["initialize"]["wall_s"].nlargest(3))
```

The first line gives the duration of each phase of the job, the second the components that take longest to
initialise. In jobs that load field maps or neural networks, `initialize` can take longer than the events of a short
test.

## Find what holds the memory

With `--memory-events N`, k4Bench runs the job again and follows every heap allocation to the component that
made it. This slows the job down, so it is a separate run and does not affect the timing.

```python
from k4bench.analysis.loader import load_component_heap

heap = load_component_heap("logs/CLDReconstruction")["baseline"].summary()
print(heap[["typical_mb", "growth_mb_per_event"]].nlargest(4, "typical_mb").round(2))
```

`typical_mb` is what a component holds at the end of an event. `growth_mb_per_event` is how fast that
grows; a value that stays above zero over many events points to a leak. Memory is charged to the component
that *allocated* it: event data belongs to the reader until it is freed, even if another algorithm uses it.

## Find the expensive events

Add `--source-input zbb.edm4hep.root`, the job's input file, to record what each event contains. If you
[open the results in a local dashboard](dashboard.md#show-your-own-results), its **Correlations** section
then shows whether time follows the number of particles, hits or clusters.
