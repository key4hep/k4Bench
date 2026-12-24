# Output files

A benchmark writes one group of files per run into its output directory. Runs are told apart by their
**label**: `baseline`, `no_<subdetector>`, `variant_<name>` and so on.

| File | Content | Loader |
| --- | --- | --- |
| `<label>_results.csv` | Time, memory and output size of the whole run | `load_results` |
| `<label>_events.json` | Time and memory of each event | `load_event_timing` |
| `<label>_regions.json` | Simulation: Geant4 stepping time per subdetector and event | `load_region_timing` |
| `<label>_components.json` | Reconstruction: time, instructions and allocations per algorithm, service and event | `load_component_timing` |
| `<label>_heap.json` | Reconstruction with `--memory-events`: heap held per component | `load_component_heap` |
| `<label>_event_size.json` | Size on disk of each output collection, and what each event holds | `load_event_size` |
| `event_source.json.gz` | Generator particles of each event, shared by all runs | `load_event_source` |
| `<label>.log` | Complete output of `ddsim` or `k4run` | |
| `<label>_dataflow.json` | Reconstruction: collections each algorithm reads and writes | |
| `<label>_joboptions.opts` | Reconstruction: the resolved job options | |

The first four loaders are in [`k4bench.analysis`](python-api.md); `load_component_heap` is in
`k4bench.analysis.loader`, the others in `k4bench.analysis.event_size` and
`k4bench.analysis.event_source`. For what the numbers mean, see
[What the metrics mean](../results/metrics.md).

A `<label>_warm-up.log` or `<label>_heap.log` appears only when that extra pass failed. After a failed
warm-up, the measured run may include the time to fetch software from CVMFS.

## `<label>_results.csv`

One row per run. A field is empty when it could not be measured, for example after a crash.

| Column | Unit | |
| --- | --- | --- |
| `label`, `n_events` | | Run and number of events |
| `returncode` | | 0 if the run succeeded |
| `wall_time_s` | s | Elapsed time of the whole process; `wall_time_raw` as printed by `time -v` |
| `user_cpu_s`, `sys_cpu_s` | s | CPU time in user code and in the kernel |
| `peak_rss_mb` | MB | Largest resident memory |
| `peak_vmem_mb` | MB | Largest virtual memory (`VmPeak`) |
| `events_per_sec` | 1/s | `n_events` over `wall_time_s`, start-up included |
| `output_size_mb` | MB | Size of the output file, or of all files a `k4run` job created |
| `major_page_faults`, `voluntary_ctx_switches`, `involuntary_ctx_switches` | | Operating system counters |

One MB is 1024 × 1024 bytes, here and in the JSON files.

## `<label>_events.json`

Lists with one value per completed event.

| Key | Unit | |
| --- | --- | --- |
| `event_numbers` | | Event number, starting at 0 |
| `event_times_s` | s | Wall time of the event |
| `event_rss_begin_mb`, `event_rss_end_mb` | MB | Resident memory before and after |
| `event_rss_anon_begin_mb`, `event_rss_anon_end_mb` | MB | The part not backed by files |
| `event_rss_file_end_mb` | MB | The part backed by files, such as libraries |
| `peak_vmem_mb` | MB | One value for the run |

`load_event_timing` shortens the names to `event_number`, `event_time_s`, `rss_begin_mb` and so on, and
adds `rss_delta_mb`. A negative memory value means that it could not be read.

## `<label>_regions.json`

| Key | |
| --- | --- |
| `at_location_seconds` | Per event: seconds spent on steps inside each subdetector |
| `by_birth_seconds` | Per event: the same time, charged to the subdetector where each track was created |
| `interval_counts` | Per event: number of timed steps in each subdetector |
| `event_wall_seconds` | Time of the event |
| `event_region_sum_seconds` | Stepping time summed over all subdetectors |
| `event_unaccounted_seconds` | The rest of the event: its first step, the time after the last one, and the plugin's own work |
| `per_step_timer_overhead_ns` | Approximate cost of timing one step |

`unattributed` collects steps outside every top-level subdetector.

## `<label>_components.json`

`load_component_timing` returns a `ComponentTiming` for each label:

| Attribute | |
| --- | --- |
| `components` | Table of algorithms, sequencers and services, with class and library |
| `execute` | For each metric (`wall_s`, …), a table of events × components |
| `lifecycle` | For each phase outside the event loop (`initialize`, `finalize`, …), a table of components × metrics |
| `phase_seconds()` | Duration of each phase of the job |

A component's time excludes the components it calls, so the numbers can be added up.

## Nightly runs

Nightly runs hold two more files, and are stored [by detector, release and date](../contributing/nightly.md#where-results-are-stored).

`run_info.json` describes the workload: Key4hep release and package commits, detector, sample, seed, input
files, all arguments, and the CI run.

`machine_info.json` describes the host: CPU model, cores, memory, and the load, clock frequency and
throttling before and after the run. The [reliability check](../results/reliability.md) reads it.

## Versions

Each JSON file has a `schema_version`. The loaders refuse a version they do not know, and a file that is
incomplete, with a `ValueError` naming the file.
