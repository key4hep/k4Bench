# Troubleshooting

When a run fails, look at the end of its log first: `logs/<name>/<label>.log`. It holds everything `ddsim` or
`k4run` printed.

## `k4Bench timing plugins unavailable`

```text
NOTE: k4Bench timing plugins unavailable (...); continuing without per-event timing
```

The run works, but you get no times for events or subdetectors. Usually the shell was not set up. Open a new
one and run `source setup.sh` in your k4Bench clone. If it still fails, `bash plugin/build.sh` shows why the
plugins do not build. An installation from PyPI has no plugins.

## There is no `_regions.json`

Your `--ddsim-args` contain an `--action.step`, `--action.track` or `--action.event` option, which takes the place of k4Bench's
own. Leave it out to get the times.

## `Skipped unresolved ref '${DD4hepINSTALL}/…/detector_types.xml'`

This warning is harmless. The file defines detector types, not subdetectors.

## One configuration of a sweep fails

Something in the geometry still refers to the subdetector that was removed, most often a `<plugin>` that
names it in an unusual way. The other configurations are not affected. Remove the related subdetectors together
with [`--exclude-only`](reference/cli.md#simulation).

## `ddsim` does not accept my arguments

Use the equals sign, and quote anything the shell might expand:

```bash
--ddsim-args="--enableGun --gun.energy '10*GeV'"
```

## The reconstruction does not find its input

Every run has its own working directory. Use absolute paths in `--k4run-args`, such as `$PWD/input.edm4hep.root`, and
`--stage-dir` for files that the options file reads from next to itself.

## `gnu time` is missing

k4Bench measures with GNU `/usr/bin/time`, which is not the `time` built into the shell. Install it with
`dnf install time` or `apt install time`.

## The times change from run to run

That is normal, within limits. See [How reliable is a result?](results/reliability.md)

## Something else

[Open an issue](https://github.com/key4hep/k4Bench/issues) with the command you ran and the end of the log.
