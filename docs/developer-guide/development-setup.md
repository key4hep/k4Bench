# Development setup

How to get a working development environment, and what the bootstrap actually
does so you can fix it when something goes sideways.

## The one-liner

```bash
git clone https://github.com/key4hep/k4Bench.git
cd k4Bench
source setup.sh
```

`source` (not `bash`) matters: `setup.sh` exports variables and activates a venv
in your current shell.

## What `setup.sh` does

Reading it top to bottom, it is idempotent and safe to re-source:

1. **Exports `K4BENCH_REPO`** to the repo root and prepends the plugin
   build/install dirs to `LD_LIBRARY_PATH`, so DDG4 can find the timing
   libraries at run time.
2. **Sources the Key4hep stack**: the latest nightly, on AlmaLinux 9 the LCG
   `devkey-head` view the nightly benchmarks run on. A stack that is already
   active is kept, so to use another weekday's build, source it first, in a new
   shell:
   ```bash
   source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh -r Fri
   source setup.sh
   ```
3. **Creates a `cvmfs-venv`** named `py-venv` (downloading the
   [`cvmfs-venv`](https://github.com/jbeirer/cvmfs-venv) helper to `~/.local/bin`
   if absent) and activates it. `cvmfs-venv` makes a venv that correctly inherits
   the CVMFS-provided Python packages. An existing `py-venv` is reused, but
   **deleted and made again, together with the plugins**, when the checkout's
   path (say, inside a container) or the Key4hep build is not the one it was made
   for. Packages you installed into it yourself are gone then.
4. **Updates the Python dependencies** in `requirements.txt`,
   `dashboard/requirements.txt` and `docs/requirements.txt` with
   `pip install --upgrade`, so re-sourcing after a `git pull` picks up changed
   versions. Packages the stack provides are kept unless a requirement rules
   them out. It also installs `k4bench` itself, editable and with its test
   dependencies, again whenever `pyproject.toml` changes.
5. **Builds the timing plugins** via `plugin/build.sh` (idempotent — only
   recompiles changed sources).
6. **Installs the `pre-commit` hook** with an environment of its own
   (`py-venv/git-hook`), so that it also runs for commits made in a shell or
   editor without the Key4hep stack.
7. **Captures the environment to `.env`** in the repository, so Jupyter kernels can reproduce the
   Key4hep environment (it excludes a few huge/unsafe vars like `PKG_CONFIG_PATH`
   and Singularity/Apptainer ones).

## Dependency model

k4Bench has an unusual dependency story because it lives inside Key4hep:

| File | Holds | Installed how |
| --- | --- | --- |
| `pyproject.toml` `dependencies` | `pandas`, `plotly`, `requests` | provided by Key4hep; `pip install --no-deps` avoids shadowing them |
| `pyproject.toml` `[test]` extra | `pytest-cov` | `setup.sh` |
| `requirements.txt` (root) | `codespell`, `pre-commit` | `setup.sh` |
| `docs/requirements.txt` | MkDocs Material, mkdocstrings, … | `setup.sh`; docs workflow |
| `dashboard/requirements.txt` | `streamlit`, `requests`, `matplotlib`, `authlib`, … | `setup.sh`; dashboard container |

The runtime deps are intentionally unpinned (`pyproject.toml` says so): inside
Key4hep the versions are fixed by the stack, so adding constraints would only
cause conflicts.

## Versioning

The version is derived from Git tags by `setuptools-scm` (configured in
`pyproject.toml`). Two consequences:

- A checkout with no tags / shallow clone can't compute a version. Set
  `SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0` (the docs and dashboard builds do this).
- `k4bench.__version__` falls back to `"unknown"` if the package metadata isn't
  installed.

## Building the plugins

Already done by `setup.sh`, but to rebuild after editing a `.cpp`:

```bash
bash plugin/build.sh
```

It runs CMake (`find_package(DD4hep REQUIRED COMPONENTS DDG4 DDCore)`), builds in
`plugin/build/`, and installs to `plugin/install/lib` (or `lib64` on RHEL). It
recompiles only when a source is newer than its `.so`. The Key4hep environment
must be sourced first so DD4hep headers are found.

## Pre-commit

```bash
pre-commit install           # done by setup.sh
pre-commit run --all-files   # run all hooks manually
```

The configured hooks (`.pre-commit-config.yaml`) are the `ruff` linter (target
py313) and checks of file syntax and whitespace; they fix what they can. CI does
not separately run lint, so pre-commit is your guard. `codespell` (with
`.codespellrc`) is installed too, but run by hand.

## Editor / Jupyter

The `.env` file written by `setup.sh` lets a Jupyter kernel (or VS Code) load the
full Key4hep environment without re-sourcing CVMFS. Open
`JupyterNotebooks/analysis.ipynb` for a ready-made analysis session.

## See also

- [Repository layout](repository-layout.md) — where things live.
- [Installation](../getting-started/installation.md) — the user-facing install.
