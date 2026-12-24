# Development

Clone the repository and `source setup.sh`, as for a [normal installation](../getting-started.md#install). It
installs `k4bench` in editable mode, so your changes take effect at once, and sets up the `pre-commit` hook.
After changing a plugin, run `bash plugin/build.sh`.

## Where things are

| Path | |
| --- | --- |
| `k4bench/cli.py`, `k4bench/benchmark/` | Command line, and what a benchmark runs |
| `k4bench/runner/` | Starts `ddsim` and `k4run`, measures the process |
| `k4bench/geometry/` | Lists subdetectors, writes the temporary geometry without one |
| `plugin/` | C++ plugins for DDG4 (events, subdetectors) and Gaudi (algorithms, heap) |
| `k4bench/results/`, `k4bench/analysis/` | Result model, reliability check; loaders and plots |
| `k4bench/remote.py`, `k4bench/layout.py` | Reading the nightly store; its directory layout |
| `k4bench/regression/`, `k4bench/blame/` | Nightly report; finding the responsible pull requests |
| `dashboard/`, `openshift/` | Streamlit dashboard and its deployment |
| `.github/benchmarks/`, `.github/scripts/` | What the nightlies run, and how |

A run goes from `cli.py` through `benchmark/` to `runner/`. The plugins write their JSON files directly from inside
the measured process, and the loaders in `analysis/` are the only code that reads them. The dashboard, the nightly
report and your scripts all use the same loaders.

The docstring at the top of each module explains its design. Start there.

## Tests

```bash
export PYTHONPATH=$PWD
pytest tests/unit -n auto
pytest tests/integration          # runs ddsim and k4run; checks links
```

Most unit tests run without Key4hep. Continuous integration runs everything, in a Key4hep container.

`pre-commit` lints with `ruff` when you commit. `pre-commit run --all-files` checks everything.

## Documentation

These pages are Markdown files in `docs/`, built with [Zensical](https://zensical.org):

```bash
pip install -r docs/requirements.txt
zensical serve
zensical build --strict           # what CI runs; fails on a broken internal link
```

Neither Key4hep nor `k4bench` has to be installed. The [Python API](../reference/python-api.md) page is made from
docstrings; the [command line](../reference/cli.md) page is written by hand, and `tests/unit/test_docs.py` checks it against
the parser. If you move a page, add its old address to `redirects` in `mkdocs.yml`.

The figures come from `scripts/docs_figures.py`. Only publish numbers that you have measured, and state the software, the
number of events and the machine.

## Releases

Versions come from Git tags through `setuptools-scm`. Publishing a GitHub release uploads the package to PyPI.
