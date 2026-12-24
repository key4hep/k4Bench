# Command line

```text
k4bench --xml GEOMETRY.xml [options]          benchmark a simulation (ddsim)
k4bench k4run OPTIONS.py [options]            benchmark a Gaudi job (k4run)
```

Exit code 0 means every run succeeded. A failed run does not stop the others: k4Bench finishes,
names the failed runs and exits with 1. Invalid arguments also exit non-zero, before anything runs.

## Simulation

`k4bench --xml` runs `ddsim` on a DD4hep compact file.

| Option | Default | Meaning |
| --- | --- | --- |
| `--xml PATH` | required | Top-level compact file of the geometry |
| `--events N` | `2` | Events per run |
| `--ddsim-args="ARGS"` | none | Everything else `ddsim` needs: particle gun, input files, steering file, seed |
| `--list-detectors` | | Print the subdetector names in the geometry and exit |
| `--output-dir DIR` | `logs/<xml stem>/` | Where [results](output-files.md) are written |
| `--output-file PATH` | `/tmp/k4bench_out.edm4hep.root` | Simulation output. Every run overwrites it; only its size and content summary are kept |
| `--pickle FILENAME` | none | Also save the list of [`RunResult`](python-api.md) objects in the output directory |
| `--verbose`, `-v` | off | Show the `ddsim` output while it runs. It is always saved to `<label>.log` |

At most one of these selects which geometries are run:

| Option | Runs | Labels |
| --- | --- | --- |
| none | The full geometry | `baseline` |
| `--sweep` | The full geometry, then once without each subdetector | `baseline`, `no_<name>`, … |
| `--sweep-detectors A B` | The full geometry, then once without `A` and once without `B` | `baseline`, `no_A`, `no_B` |
| `--include-only A B` | One run with only `A` and `B` | `only_A_B` |
| `--exclude-only A B` | One run without both `A` and `B` | `no_A_B` |

`--include-only` and `--exclude-only` do not run the full geometry. Names that are not in the
geometry are skipped with a warning; if none is, k4Bench stops and lists the valid ones. More than
five names are shortened to a label such as `only_8_detectors_1a2b3c4d`.

!!! note "Quoting `--ddsim-args`"
    Write `--ddsim-args="..."` with the equals sign, and quote values the shell would expand:
    `--ddsim-args="--enableGun --gun.energy '10*GeV'"`. Leave out `--compactFile`,
    `--numberOfEvents` and `--outputFile`; k4Bench sets them.

## Reconstruction and other Gaudi jobs

`k4bench k4run` runs one or more Gaudi options files, loaded in the order given.

| Option | Default | Meaning |
| --- | --- | --- |
| `--events N` | `2` | Events per run |
| `--k4run-args="ARGS"` | none | Arguments for the job, such as its input file and geometry |
| `--stage-dir DIR` | none | Copy this directory into every run's working directory. Options files are then relative to it |
| `--variant NAME=ARGS` | none | One more run, labelled `variant_NAME`, with `ARGS` appended. Can be repeated |
| `--memory-events N` | off | After each run, repeat the job for `N` untimed events and record [which component holds the heap](../guides/reconstruction.md#find-what-holds-the-memory) |
| `--source-input FILE` | none | The job's input file. Records what each event contains, so that expensive events can be explained |
| `--no-warm-up` | warm-up on | Skip the one-event run that fills the file cache before each measurement |
| `--output-dir DIR` | `logs/<options stem>/` | Where results are written |
| `--pickle FILENAME` | none | As for simulation |
| `--verbose`, `-v` | off | Show the `k4run` output while it runs |

Every run starts in a fresh directory that is deleted afterwards, so give **absolute paths** in
`--k4run-args`. Leave out `--num-events`; k4Bench sets it.
