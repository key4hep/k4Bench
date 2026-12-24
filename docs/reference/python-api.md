# Python API

The functions meant for use in your own scripts. [Analyse results in Python](../guides/python.md) shows
them at work.

## Load results

These read an output directory and need neither Key4hep nor the machine that ran the benchmark.

::: k4bench.analysis.load_results

::: k4bench.analysis.load_event_timing

::: k4bench.analysis.load_region_timing

::: k4bench.analysis.load_component_timing

::: k4bench.analysis.loader.load_component_heap

## Plot results

Each function returns a Plotly figure.

::: k4bench.analysis.plot_run_overview

::: k4bench.analysis.plot_event_timing

::: k4bench.analysis.plot_event_memory

::: k4bench.analysis.plot_region_timing

## Download nightly results

::: k4bench.remote.ensure_run_cached

::: k4bench.remote.list_detectors

::: k4bench.remote.list_platforms

::: k4bench.remote.list_stacks

::: k4bench.remote.list_samples

::: k4bench.remote.list_runs

## Run benchmarks

These need a Key4hep environment, like the command line.

::: k4bench.benchmark.ddsim.run_sweep

::: k4bench.benchmark.ddsim.BenchmarkConfig

::: k4bench.benchmark.ddsim.SweepMode

::: k4bench.benchmark.k4run.run_k4run_benchmark

::: k4bench.benchmark.k4run.K4runConfig

::: k4bench.results.model.RunResult
