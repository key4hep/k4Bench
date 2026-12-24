<p align="center">
  <a href="https://k4bench-dashboard.app.cern.ch/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/key4hep/k4Bench/main/assets/k4bench-logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/key4hep/k4Bench/main/assets/k4bench-logo-light.svg">
      <img alt="k4Bench — performance benchmarks for Key4hep" src="https://raw.githubusercontent.com/key4hep/k4Bench/main/assets/k4bench-logo-light.svg" width="520">
    </picture>
  </a>
  <br><br>
  <b>Performance benchmarks for Key4hep simulation and reconstruction</b><br>
  👉 <a href="https://k4bench-dashboard.app.cern.ch/">Open the live dashboard</a> &nbsp;·&nbsp; 📖 <a href="https://key4hep.github.io/k4Bench/">Read the docs</a>
</p>

<br>


[![Release](https://img.shields.io/github/v/release/key4hep/k4Bench?include_prereleases)](https://github.com/key4hep/k4Bench/releases)
[![Build status](https://img.shields.io/github/actions/workflow/status/key4hep/k4Bench/ci.yml?branch=main)](https://github.com/key4hep/k4Bench/actions/workflows/ci.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/key4hep/k4Bench/graph/badge.svg?token=oYOxyHkHuP)](https://codecov.io/gh/key4hep/k4Bench)
[![DOI](https://zenodo.org/badge/1229933191.svg)](https://doi.org/10.5281/zenodo.20268041)

---

k4Bench measures how much time and memory a [Key4hep](https://key4hep.github.io/key4hep-doc/) simulation or
reconstruction needs, and which subdetector or algorithm is responsible. It works with any DD4hep geometry and any
Gaudi options file, without changing either.

- 📊 **Browse results.** The FCC detectors and SiD are benchmarked every night. Compare them on the
  [live dashboard](https://k4bench-dashboard.app.cern.ch/), with nothing to install.
- ⚡ **Run your own benchmark** on lxplus, or on any Linux machine with CVMFS.
- 🔭 **Analyse** your own results or the nightly ones in Python on Linux, macOS or WSL, without Key4hep.

## Quick start

```bash
git clone https://github.com/key4hep/k4Bench.git
cd k4Bench
source setup.sh    # loads Key4hep, installs k4bench, builds its plugins

k4bench --xml $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v04/ALLEGRO_o1_v04.xml --events 10 \
        --ddsim-args="--enableGun --gun.particle e- --gun.energy '10*GeV' --gun.distribution uniform"
```

Then open your results in a local dashboard:

```bash
cd dashboard
K4BENCH_DATA_DIR=../logs/ALLEGRO_o1_v04 streamlit run app.py
```

**Region Timing** shows which subdetector took the time. On a remote machine such as lxplus, you need to
[forward the port](https://key4hep.github.io/k4Bench/guides/dashboard/#show-your-own-results).

`k4bench --sweep` measures what removing each subdetector saves, and `k4bench k4run` times every algorithm of a
reconstruction job. The [documentation](https://key4hep.github.io/k4Bench/) explains how to use them and how to tell a
real difference from noise.

## License

See [LICENSE](LICENSE).
