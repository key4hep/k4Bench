#!/bin/bash
# Set up the k4Bench development environment:
#
#   source setup.sh
#
# Sources Key4hep's latest nightly unless a stack is already active. To use
# another one, source it first, in a new shell; -r names a weekday's build:
#
#   source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh -r Fri
#   source setup.sh

# Export repo root so k4bench can locate the C++ plugin
K4BENCH_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export K4BENCH_REPO
export LD_LIBRARY_PATH="${K4BENCH_REPO}/plugin/install/lib:${K4BENCH_REPO}/plugin/build:${LD_LIBRARY_PATH}"

# Leave an active virtual environment. Deactivating restores the PATH and
# PYTHONHOME from before its activation: a stack sourced since then is kept
if [ -n "${VIRTUAL_ENV:-}" ]; then
    _path=":${PATH}:"
    _path="${_path//":${VIRTUAL_ENV}/bin:"/:}"
    _path="${_path#:}"
    _pythonhome="${PYTHONHOME:-}"
    if declare -F deactivate > /dev/null; then
        deactivate
    fi
    unset VIRTUAL_ENV
    export PATH="${_path%:}"
    [ -z "${_pythonhome}" ] || export PYTHONHOME="${_pythonhome}"
    unset _path _pythonhome
fi

# Leave conda's environments too: the plugin build would pick up their libraries
# instead of the stack's. conda runs its own Python, which an active stack's
# variables would break
if declare -F conda > /dev/null; then
    for ((_level = ${CONDA_SHLVL:-0}; _level > 0; _level--)); do
        PYTHONHOME="" PYTHONPATH="" conda deactivate || break
    done
    unset _level
fi

# Setup Key4HEP environment only if not already set
if [ -z "${KEY4HEP_STACK:-}" ]; then
    # Its output only advertises the other variants, unless it fails
    _stack_log="$(mktemp)"
    source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh > "${_stack_log}" || true
    [ -n "${KEY4HEP_STACK:-}" ] || cat "${_stack_log}"
    rm -f "${_stack_log}"
    unset _stack_log
fi

# The virtual environment is layered on the stack's Python, so it must be the
# one that runs: not the system's or conda's
_python_prefix="$(python3 -c 'import sys; print(sys.base_prefix)' || true)"
if [ -z "${KEY4HEP_STACK:-}" ] || [[ "${_python_prefix}" != /cvmfs/* ]]; then
    echo "❌ No working Key4hep stack: python3 is $(command -v python3 || echo 'not found'), KEY4HEP_STACK '${KEY4HEP_STACK:-}'."
    echo "   Source setup.sh in a new shell."
    unset _python_prefix
    return 1
fi
unset _python_prefix
echo "✅ Key4hep stack: ${KEY4HEP_STACK%/setup.sh}"

mkdir -p ~/.local/bin
export PATH=~/.local/bin:"${PATH}"

# Download cvmfs-venv script if not already present. Only a complete download is
# made executable, so a failed one is tried again next time
if [ ! -x ~/.local/bin/cvmfs-venv ]; then
    if ! curl -fsSL --retry 3 https://raw.githubusercontent.com/jbeirer/cvmfs-venv/main/cvmfs-venv.sh -o ~/.local/bin/cvmfs-venv; then
        echo "❌ Downloading cvmfs-venv failed."
        return 1
    fi
    chmod +x ~/.local/bin/cvmfs-venv
fi

# The virtual environment and the plugins work only at the path and with the
# stack build they were made for. Both are stamped into the virtual environment,
# and everything is made again when either differs. An LCG view is a weekday's
# slot that is refilled every week, so its build is told by when it was generated.
_venv="${K4BENCH_REPO}/py-venv"
_stamp="${_venv} ${KEY4HEP_STACK} $(sed -n 's/^# *Generated: *//p' "${KEY4HEP_STACK}" 2>/dev/null | head -1)"
if [ "$(cat "${_venv}/made-for" 2>/dev/null)" != "${_stamp}" ]; then
    if [ -d "${_venv}" ]; then
        echo "🔄 'py-venv' was made for another path or Key4hep build. Making it and the plugins again."
    fi
    rm -rf "${_venv}" "${K4BENCH_REPO}/plugin/build" "${K4BENCH_REPO}/plugin/install"
    # Older copies of cvmfs-venv exit with 0 even when they fail: the activate
    # script tells
    if ! cvmfs-venv "${_venv}" || [ ! -f "${_venv}/bin/activate" ]; then
        echo "❌ Creating 'py-venv' failed."
        unset _venv _stamp
        return 1
    fi
    echo "${_stamp}" > "${_venv}/made-for"
fi
unset _stamp

. "${_venv}/bin/activate"
unset _venv

# Bring the development, dashboard and docs dependencies up to date. Packages
# the Key4hep stack provides are kept unless a requirement rules them out.
echo "🔄 Updating Python dependencies..."
pip install --quiet --upgrade \
    -r "${K4BENCH_REPO}/requirements.txt" \
    -r "${K4BENCH_REPO}/dashboard/requirements.txt" \
    -r "${K4BENCH_REPO}/docs/requirements.txt" || return 1

# Install k4bench itself, used from the checkout: only its metadata, which
# pyproject.toml holds, can be out of date. The stack's build backend warns about
# its own deprecations at every build: errors still show without them
if [ "${K4BENCH_REPO}/pyproject.toml" -nt "${VIRTUAL_ENV}/k4bench-installed" ]; then
    echo "🔄 Installing k4bench..."
    PYTHONWARNINGS=ignore pip install --quiet --no-build-isolation -e "${K4BENCH_REPO}[test]" || return 1
    touch "${VIRTUAL_ENV}/k4bench-installed"
fi

# Build the k4Bench timing plugin (idempotent)
bash "${K4BENCH_REPO}/plugin/build.sh" || return 1

# Install the git hook, which records the Python it runs with. Commits are made in
# shells without the stack too, on which py-venv's packages depend: the hook has an
# environment of its own, made without the stack's packages
_hook_env="${VIRTUAL_ENV}/git-hook"
if (
    unset PYTHONPATH
    cd "${K4BENCH_REPO}" || exit 1
    [ -d "${_hook_env}" ] || python3 -m venv "${_hook_env}" || exit 1
    "${_hook_env}/bin/python3" -m pip install --quiet --disable-pip-version-check --upgrade -r requirements.txt \
        && "${_hook_env}/bin/python3" -m pre_commit install --install-hooks > /dev/null
); then
    echo "✅ Pre-commit hook installed."
else
    echo "⚠️  Could not install the pre-commit hook."
fi
unset _hook_env

# Capture all environment variables for the current session
# This allows us to use jupyter notebooks in the key4hep environment
ENV_FILE="${K4BENCH_REPO}/.env"
echo "🔄 Saving all environment variables to .env file..."

# Use printenv to retrieve all environment variables and format them for a .env file.
#
# Exclusions:
# 1) Exclude PKG_CONFIG_PATH to prevent "execvp(3) failed: Argument list too long."
#    - There is nothing special about PKG_CONFIG_PATH, but it is long and unnecessary.
# 2) Exclude all SINGULARITY and APPTAINER-related variables.
#    - This helps avoid potential conflicts or issues with Singularity/Apptainer.
# 3) Exclude exported bash functions.
#    - They span lines, and VS Code reads the file line by line.

EXCLUDE_PATTERNS=(
    PKG_CONFIG_PATH
    "[^=]*SINGULARITY[^=]*"
    "[^=]*APPTAINER[^=]*"
    ALRB_CONT_IMAGE
    "BASH_FUNC_[^=]*"
)
# Convert patterns into a grep-compatible regex
EXCLUDE_REGEX="$(printf "|%s" "${EXCLUDE_PATTERNS[@]}" | cut -c2-)"

# Variables are kept apart by NUL characters, as a value may span lines. A value
# with a double quote or backslash goes in single quotes (\x27), where the readers
# of the file take both literally: VS Code undoes no escapes in double quotes.
printenv -0 | grep -zvE "^(${EXCLUDE_REGEX})=" \
    | sed -z '/["\\]/ { s/\x27/\\&/g; s/=/=\x27/; s/$/\x27/; b }; s/=/="/; s/$/"/' \
    | tr '\0' '\n' > "$ENV_FILE"

echo "✅ .env file created successfully."
