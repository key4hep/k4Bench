# Nightly benchmark files

Each file in `.github/benchmarks/` describes the nightly benchmarks of one detector. Adding a file
is enough to [add a detector](../contributing/nightly.md#add-a-detector).

```text
.github/benchmarks/{suite}/{concept}/{detector}.yml
```

- `suite` is `sim` (runs `ddsim`) or `reco` (runs `k4run`).
- `detector` is the name of the compact file, without `.xml`.
- `concept` is the detector name up to its first underscore: `CLD` for `CLD_o2_v09`.

=== "Simulation"

    ```yaml title=".github/benchmarks/sim/IDEA/IDEA_o1_v04.yml"
    xml: FCCee/IDEA/compact/IDEA_o1_v04/IDEA_o1_v04.xml
    steering_file: $FCCCONFIG/FullSim/IDEA/IDEA_o1_v03/SteeringFile_IDEA_o1_v03.py
    sweep_detectors: [DRcalo, DCH_v2, SiWrD, Muon-System]
    timeout: 600
    ddsim_args: >-
      --random.seed 42 --random.enableEventSeed
    samples:
      - name: single_e-_10GeV
        n_events: 1200
        ddsim_args: >-
          --enableGun --gun.particle e- --gun.distribution uniform --gun.energy 10*GeV
          --crossingAngleBoost 0
      - name: p8_ee_Zbb_ecm91
        n_events: 100
        input_files: root://eospublic.cern.ch//eos/experiment/fcc/ee/generation/hepmc/p8_ee_Zbb_ecm91/events_noVtxSmear.hepmc
    ```

=== "Reconstruction"

    ```yaml title=".github/benchmarks/reco/CLD/CLD_o2_v09.yml"
    xml: FCCee/CLD/compact/CLD_o2_v09/CLD_o2_v09.xml
    stage_dir: $CLDCONFIG/share/CLDConfig
    options: CLDReconstruction.py
    k4run_args: >-
      --compactFile $DETECTOR_XML --inputFiles $LOCAL_INPUT_FILES --outputBasename reco
    variants:
      - name: truth_tracking
        k4run_args: --truthTracking
    samples:
      - name: p8_ee_Zbb_ecm91
        n_events: 100
        memory_events: 100
        input_files: https://k4bench-data.web.cern.ch/inputs/reco/CLD/CLD_o2_v09/p8_ee_Zbb_ecm91_100ev_seed42.edm4hep.root
        k4run_args: --cms 91
    ```

These are shortened; the [files in the repository](https://github.com/key4hep/k4Bench/tree/main/.github/benchmarks)
also explain their choices. `.github/scripts/list_benchmarks.py` checks them and rejects a key that the
suite's tool does not read.

## Keys for both tools

| Key | Meaning |
| --- | --- |
| `xml` | **Required.** Compact file, relative to `$K4GEO` or absolute |
| `samples` | **Required.** List of samples, each with a `name` and `n_events` |
| `timeout` | Minutes a job may take before it is stopped |
| `data_files` | Files to fetch into `$LOCAL_DATA_DIR` before the run: HTTPS, `root://` or local. A `.tar.gz` is unpacked |
| `verbose` | Show the tool's output in the CI log |
| `tool` | `ddsim` or `k4run`, if it is not the suite's own |

## Simulation keys

| Key | Meaning |
| --- | --- |
| `ddsim_args` | Arguments for `ddsim` |
| `steering_file` | `ddsim` steering file. Its directory is added to `PYTHONPATH` |
| `sweep`, `sweep_detectors`, `include_only`, `exclude_only` | As the [command-line options](cli.md#simulation); at most one |
| `smoke_timeout` | Minutes per geometry when CI tries out a new detector version (default 5) |

## Reconstruction keys

| Key | Meaning |
| --- | --- |
| `options` | **Required.** Gaudi options files, relative to `stage_dir` |
| `stage_dir` | Directory each run starts from a copy of |
| `k4run_args` | Arguments for the job |
| `variants` | List of `name` and `k4run_args`: one more run each |
| `memory_events` | Events of the untimed [memory pass](../guides/reconstruction.md#find-what-holds-the-memory) |

## Samples

A sample needs a `name` (letters, digits and `_.+-`) and `n_events`. Its events come from
`input_files`, or from a particle gun enabled in `ddsim_args`, not both. It can also set
`ddsim_args`, `k4run_args`, `steering_file`, `variants`, `memory_events` and `timeout` for itself.

`ddsim_args` and `k4run_args` are **appended** to those of the file. Every other key replaces it.

## Variables

Environment variables such as `$K4GEO`, `$FCCCONFIG` and `$CLDCONFIG` are expanded on the machine
that runs the benchmark. k4Bench adds:

| Variable | Meaning |
| --- | --- |
| `$DETECTOR_XML` | Full path of `xml` |
| `$LOCAL_INPUT_FILES` | Local copies of `input_files` |
| `$LOCAL_DATA_DIR` | Directory holding the fetched `data_files` |
