# What the metrics mean

## Time

| Metric | What it includes | Use it for |
| --- | --- | --- |
| **Wall time** `wall_time_s` | The whole process: start-up, all events, writing the output | Cost of a job |
| **Event time** `event_time_s` | One event, without start-up | Speed of the simulation or reconstruction |
| **Stepping time** `at_location`, `by_birth` | Geant4 steps in one subdetector | Finding expensive subdetectors |
| **Component time** `execute["wall_s"]` | One algorithm, without the components it calls | Finding expensive algorithms |
| **CPU time** `user_cpu_s` | Time on the CPU, without waiting | Checking that nothing held up the run |
| **Throughput** `events_per_sec` | Events over wall time, **including start-up** | Comparing runs with the same number of events |

Wall time and event time can tell opposite stories. In a run of a few events, nearly all of the wall time is start-up,
so even a large change in the speed of the events goes unnoticed.

Three summaries of the event time are in use. The **median** is hardly affected by a few very long events. The
**mean** determines the length of a job. The **trimmed mean** leaves out the slowest 5 %. The first event is excluded
from all of them, because it also fills caches and may finish start-up work.

### Stepping time and total time

Stepping times do not add up to the wall time, because start-up is not part of any event. Nor do they quite add up
to the event time. The difference is recorded as `event_unaccounted_seconds`: the first step of each event, which is
not timed, what happens after the last one, and k4Bench's own bookkeeping. The time between two tracks counts towards
the first step of the second.

`unattributed` is time in steps outside every subdetector, such as in the air or vacuum between them.

!!! note "Older nightly runs"
    Up to 24 December 2026, the plugin charged some steps to the wrong subdetector. Compare stepping
    times only among later runs. Wall and event times are not affected.

## Memory

| Metric | What it includes | Use it for |
| --- | --- | --- |
| **Peak virtual memory** `peak_vmem_mb` | All address space the process reserved, used or not | Comparing runs: repeats agree almost exactly |
| **Anonymous memory** `mean_rss_anon_mb` | Memory the program itself allocated and uses, averaged over events | How much memory a job really needs |
| **Peak RSS** `peak_rss_mb` | All physical memory, including libraries loaded from files | Batch system limits |
| **Memory growth** `rss_anon_slope_mb_per_event` | Trend of anonymous memory over the events | Spotting leaks |
| **Heap held** `held_bytes` | Memory allocated by one algorithm or service and not yet freed | Finding who holds the memory |

Peak RSS is the familiar number, but it is a poor one for comparisons. The operating system may drop
library pages at any time, for instance when CVMFS publishes a new version. RSS then falls by hundreds of
MB with no change in the software. k4Bench therefore judges virtual and anonymous memory instead.

## Output size

`output_size_mb` is the size of the output file. **Event Size** on the dashboard divides it by collection.
For compressed files, the size of a single event is an estimate.

## Which metrics are judged

The [nightly report](../guides/regressions.md) checks these for steps:

- **Simulation and reconstruction:** wall time; mean, median and trimmed mean event time; peak virtual
  memory; mean anonymous memory.
- **Reconstruction only:** time in `initialize`, and for each algorithm or service its time per event and
  in `initialize`.

Everything else is recorded and shown, but never flagged.
