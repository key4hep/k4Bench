# Analyse results in Python

Results are CSV and JSON files, and `k4bench.analysis` loads them into pandas. This works without
Key4hep, on Linux, macOS or Windows with WSL. Install the package with Python 3.13 or newer:

```bash
pip install k4bench
```

## Download a nightly run

The nightly benchmarks are public. Fetch the latest ALLEGRO sweep:

```python
from k4bench.remote import ensure_run_cached, list_run_dates_all_stacks

url = "https://k4bench-data.web.cern.ch"
benchmark = dict(
    suite="sim",                       # or "reco"
    detector="ALLEGRO_o1_v04",
    platform="x86_64-el9-gcc16-opt",
    sample="single_e-_10GeV",
)
nights = list_run_dates_all_stacks(url, **benchmark)    # {Key4hep release: [nights]}
stack = max(nights)
run = ensure_run_cached(url, **benchmark, stack=stack, date=max(nights[stack]))
```

`run` is a local directory; a second call reuses it. For your own benchmarks, use the output directory
instead, such as `run = "logs/ALLEGRO_o1_v04"`.

To see what exists, use `list_detectors(url, "sim")`, `list_platforms` and `list_samples` from the same module, or look at the sidebar of the [dashboard](https://k4bench-dashboard.app.cern.ch/).

## Compare whole runs

What does removing each subdetector save?

```python
from k4bench.analysis import load_results

runs = load_results(run).set_index("label")
saved = runs.loc["baseline", "wall_time_s"] - runs["wall_time_s"]
print(saved.nlargest(5))
```

This lists the subdetectors whose removal saves most, in seconds. Small values are often
[noise](../results/reliability.md): `saved.nsmallest(5)` shows runs that were *slower* with a part removed.

## Look at single events

```python
from k4bench.analysis import load_event_timing

events = load_event_timing(run)["baseline"]
times = events.query("event_number > 0")["event_time_s"]    # the first event is a warm-up
print(times.describe(percentiles=[0.5, 0.95]))
```

The slowest event can take many times as long as a typical one. A few such events move the mean, so compare
medians when you want to know whether the simulation became faster.

`events` also holds the memory before and after each event. `rss_anon_end_mb` is the one to follow for
memory growth.

## Plot

```python
from k4bench.analysis import plot_event_timing, plot_run_overview

plot_run_overview(run).show()
plot_event_timing(run, labels=["baseline", "no_DCH_v2"]).write_html("events.html")
```

`plot_event_memory` and `plot_region_timing` work the same way. All return
[Plotly](https://plotly.com/python/) figures that you can change further.

## More data

| Question | Function |
| --- | --- |
| Time in each subdetector | [`load_region_timing`](subdetector-cost.md#where-tracks-run-and-where-they-come-from) |
| Time in each algorithm | [`load_component_timing`](reconstruction.md#find-the-expensive-algorithm) |
| Memory held by each algorithm | [`load_component_heap`](reconstruction.md#find-what-holds-the-memory) |

[Output files](../reference/output-files.md) lists every column, the [Python API](../reference/python-api.md) every
argument.
