#!/bin/bash
#
# Runs a single k4bench benchmark and uploads results to CERN EOS.
# The matrix in .github/workflows/nightly.yml expands the benchmark configs
# below .github/benchmarks/ into a flat set of jobs (see
# .github/scripts/list_benchmarks.py). This script
# sources the Key4hep stack, installs k4bench, has benchmark_job.py run the job
# and record it, and uploads the result.
#
# Required env vars (set by the workflow):
#   BENCHMARK_CONFIG  — config id, e.g. "sim/ALLEGRO/ALLEGRO_o1_v04"
#   BENCHMARK_SAMPLE  — sample name, e.g. "single_e-_10GeV"
#   BENCHMARK_JOB     — the job's record from list_benchmarks.py, as JSON
#   X509_USER_CERT, X509_USER_KEY — EOS service certificate paths
#   GITHUB_RUN_ID, GITHUB_SHA, GITHUB_REPOSITORY, GITHUB_SERVER_URL
#
# Optional env vars:
#   K4H_RELEASE_REQUESTED — publication date resolved once per night
#   K4H_STACK_SETUP       — exact LCG view setup.sh resolved with that date
#
# EOS layout written by this script (k4bench/layout.py):
#   {EOS_ROOT}/runs/{suite}/{concept}/{detector}/{platform}/key4hep-{release}/{sample}/{YYYY-MM-DD}/
#     run_info.json
#     machine_info.json
#     marlin_processors.xml.gz    k4run only, when a job ran Marlin processors
#     {config}_results.csv
#     {config}_events.json
#     {config}_regions.json       ddsim only
#     {config}_components.json    k4run only
#     {config}_joboptions.opts    k4run only
#     {config}_dataflow.json      k4run only
#     {config}_heap.json          k4run only, with memory_events
#     {config}_event_size.json    when the job wrote output files
#     {config}.log
# and the index of the platform's runs, {platform}/index.json.

set -euo pipefail

# This script's own checkout, so the steps that run before k4bench is installed
# do not depend on the directory it was invoked from.
K4BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Personal EOS area.
EOS_FQDN="eosuser.cern.ch"
EOS_ROOT="/eos/user/j/jbeirer/k4bench"

SAMPLE="${BENCHMARK_SAMPLE}"

# ── 1. System dependencies ────────────────────────────────────────────────────
echo "::group::1. System dependencies"
dnf install -y --quiet time voms-clients-cpp systemd-libs
echo "::endgroup::"

# ── 2. Job parameters ─────────────────────────────────────────────────────────
echo "::group::2. Job parameters"
echo "${BENCHMARK_JOB}"
echo "::endgroup::"

# ── 3. Key4hep nightly ────────────────────────────────────────────────────────
echo "::group::3. Key4hep nightly"
[[ -f "${K4H_STACK_SETUP:-}" ]] || { echo "ERROR: LCG setup not found: ${K4H_STACK_SETUP:-<unset>}" >&2; exit 1; }
# Reads the release date out of the view's header, so the view need not be
# sourced. This runs before section 4 installs k4bench, so the checkout is put
# on the path explicitly rather than relying on the interpreter's cwd; `|| true`
# keeps a failure in the guard below instead of aborting with no message worth
# reading.
read_k4h_identity() {
    IFS='|' read -r K4H_RELEASE K4H_PLATFORM <<< "$(PYTHONPATH="${K4BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 -c \
        'import sys; from k4bench.provenance.stack import stack_identity; print("|".join(stack_identity(sys.argv[1])))' \
        "${K4H_STACK_SETUP}" || true)"
}
read_k4h_identity
# A runner's CVMFS client can keep serving last week's weekday slot after the
# new nightly is published, until its catalog TTL (4 min by default) expires and
# its kernel cache drains (1 min more), so give it that long plus a margin.
CVMFS_STALE_TIMEOUT=360
CVMFS_DEADLINE=$(( SECONDS + CVMFS_STALE_TIMEOUT ))
while [[ "${K4H_RELEASE}" != "${K4H_RELEASE_REQUESTED:-${K4H_RELEASE}}" ]] && (( SECONDS < CVMFS_DEADLINE )); do
    echo "WARNING: CVMFS still serves ${K4H_RELEASE:-<unreadable>} instead of ${K4H_RELEASE_REQUESTED}; retrying in 30 s"
    sleep 30
    read_k4h_identity
done
[[ -n "${K4H_RELEASE}" ]] || { echo "ERROR: Failed to read Key4hep publication date from K4H_STACK_SETUP" >&2; exit 1; }
# The resolved LCG setup is the source of truth for the label and the EOS path, so
# a pinned source that lands somewhere else would file results under a release
# that never produced them. Mislabelled results outlive a red job.
if [[ -n "${K4H_RELEASE_REQUESTED:-}" && "${K4H_RELEASE}" != "${K4H_RELEASE_REQUESTED}" ]]; then
    echo "ERROR: requested Key4hep release ${K4H_RELEASE_REQUESTED} but ${K4H_STACK_SETUP} still provides ${K4H_RELEASE}" >&2
    exit 1
fi
set +u
source "${K4H_STACK_SETUP}"
set -u
[[ -n "${KEY4HEP_STACK:-}" ]] || { echo "ERROR: KEY4HEP_STACK not set after sourcing Key4hep setup" >&2; exit 1; }
# benchmark_job.py records the run under this release and platform.
export K4H_RELEASE K4H_PLATFORM
echo "Release : key4hep-${K4H_RELEASE}"
echo "Platform: ${K4H_PLATFORM}"
echo "View    : ${K4H_STACK_SETUP}"
echo "::endgroup::"

# Outside the log group: which release produced these numbers is the first thing
# anyone reading a regression asks. Unset when the script runs outside Actions.
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    echo "- \`${BENCHMARK_CONFIG}\` / \`${SAMPLE}\`: Key4hep \`${K4H_RELEASE}\` (\`${K4H_PLATFORM}\`)" \
        >> "${GITHUB_STEP_SUMMARY}" || true
fi

# ── 4. Install k4bench ───────────────────────────────────────────────────────
echo "::group::4. Install k4bench"
export K4BENCH_REPO="${K4BENCH_ROOT}"
export LD_LIBRARY_PATH="${K4BENCH_REPO}/plugin/install/lib:${K4BENCH_REPO}/plugin/build:${LD_LIBRARY_PATH:-}"
mkdir -p ~/.local/bin
export PATH=~/.local/bin:"${PATH}"

if [ ! -f ~/.local/bin/cvmfs-venv ]; then
    curl -fsSL --retry 3 --retry-delay 10 https://raw.githubusercontent.com/jbeirer/cvmfs-venv/main/cvmfs-venv.sh \
        -o ~/.local/bin/cvmfs-venv
    chmod +x ~/.local/bin/cvmfs-venv
fi
cvmfs-venv py-venv
. py-venv/bin/activate
pip install --no-build-isolation --quiet "."
bash plugin/build.sh
echo "::endgroup::"

# ── 5.–8. Run the benchmark job ──────────────────────────────────────────────
# Resolves the job's inputs, snapshots the machine around the benchmark, runs
# k4bench and writes run_info.json (see benchmark_job.py). Its exit code is the
# benchmark's: a sweep may produce valid results for 27/28 configs and fail one,
# so a failure is surfaced only after what succeeded is uploaded. A job that
# could not start records no run_info.json and has nothing to upload.
OUTPUT_DIR="logs/benchmark"
set +e
python3 .github/scripts/benchmark_job.py "${OUTPUT_DIR}"
BENCH_RC=$?
set -e
[[ -f "${OUTPUT_DIR}/run_info.json" ]] || { echo "ERROR: the benchmark job did not start; nothing to upload" >&2; exit 1; }
# The run directory k4bench/layout.py files the run under, read off the run as
# recorded, so the upload cannot disagree with where the readers look for it.
RUN_DIR="$(python3 -c \
    'import json, sys; from k4bench.layout import run_dir_of; print(run_dir_of(json.load(open(sys.argv[1]))))' \
    "${OUTPUT_DIR}/run_info.json")"

# ── 9. Upload to EOS ──────────────────────────────────────────────────────────
echo "::group::9. Upload to EOS"
export X509_CERT_DIR=/cvmfs/grid.cern.ch/etc/grid-security/certificates
export X509_VOMS_DIR=/cvmfs/grid.cern.ch/etc/grid-security/vomsdir
export VOMS_USERCONF=/cvmfs/grid.cern.ch/etc/vomses
export X509_USER_PROXY=/tmp/x509_proxy
voms-proxy-init \
  --cert "${X509_USER_CERT}" \
  --key "${X509_USER_KEY}" \
  --out "${X509_USER_PROXY}"

unset X509_USER_CERT
unset X509_USER_KEY

EOS_RUN="${EOS_ROOT}/${RUN_DIR}"
EOS_URL="root://${EOS_FQDN}/${EOS_RUN}"

command -v xrdfs >/dev/null || { echo "ERROR: xrdfs not found" >&2; exit 1; }
command -v xrdcp >/dev/null || { echo "ERROR: xrdcp not found" >&2; exit 1; }

xrdfs "root://${EOS_FQDN}" mkdir -p "${EOS_RUN}"

# The dashboard browses the detector's runs by an index (k4bench/store_index.py),
# written as soon as the run directory exists and before anything is in it: an
# upload that dies later leaves no run the index lacks. An index that cannot be
# written is removed, so it costs the dashboard time, and never this upload.
python3 -m k4bench.store_index "root://${EOS_FQDN}/${EOS_ROOT}" \
    --run-info "${OUTPUT_DIR}/run_info.json" \
    || echo "::warning::The dashboard's index of this detector's runs was not written."

# A run directory holds one attempt's files, and run_info.json tells readers
# they are all there (k4bench.remote.UPLOAD_PROTOCOL_SINCE). A re-run of the same job,
# release and day lands in the same directory, so run_info.json is taken down
# before anything else changes and uploaded last, and the files only an earlier
# attempt wrote are removed: a reader never takes a directory mid-upload, or two
# attempts' files, for one finished run. eos.atomic makes each file's name
# appear only once all of it is written, and keeps an overwritten one readable
# until then.
remove() {
    echo "  ✗ $1 ($2)"
    xrdfs "root://${EOS_FQDN}" rm "${EOS_RUN}/$1" \
        || { echo "ERROR: Failed to remove ${EOS_RUN}/$1" >&2; exit 1; }
}
upload() {
    echo "  → $(basename "$1")"
    xrdcp --force "$1" "${EOS_URL}/$(basename "$1")?eos.atomic=1" \
        || { echo "ERROR: Failed to upload $1" >&2; exit 1; }
}

REMOTE_LISTING="$(xrdfs "root://${EOS_FQDN}" ls "${EOS_RUN}")" \
    || { echo "ERROR: Failed to list ${EOS_URL}" >&2; exit 1; }
REMOTE_NAMES=()
while IFS= read -r remote; do
    if [[ -n "${remote}" ]]; then REMOTE_NAMES+=("$(basename "${remote}")"); fi
done <<< "${REMOTE_LISTING}"
declare -A UPLOADING=()
for f in "${OUTPUT_DIR}"/*; do
    UPLOADING["$(basename "${f}")"]=1
done

if [[ " ${REMOTE_NAMES[*]} " == *" run_info.json "* ]]; then
    remove run_info.json "replaced last"
fi
for name in "${REMOTE_NAMES[@]}"; do
    if [[ "${name}" != run_info.json && -z "${UPLOADING[${name}]:-}" ]]; then
        remove "${name}" "an earlier attempt's"
    fi
done
for f in "${OUTPUT_DIR}"/*; do
    if [[ "$(basename "${f}")" != run_info.json ]]; then upload "${f}"; fi
done
upload "${OUTPUT_DIR}/run_info.json"
echo "Uploaded to: ${EOS_URL}"
echo "::endgroup::"

# Surface the benchmark exit code now that results are safely uploaded, so a
# failed sweep config (or any other ddsim or k4run failure) still turns the job red.
if [[ "${BENCH_RC}" -ne 0 ]]; then
    echo "ERROR: benchmark exited with code ${BENCH_RC} (one or more runs failed); results uploaded regardless" >&2
    exit "${BENCH_RC}"
fi
