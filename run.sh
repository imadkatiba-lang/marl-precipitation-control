#!/usr/bin/env bash
# Creates the Python environment (first time only), runs a short test, then the full pipeline.
# After an interruption, the same command resumes the run. Usage: bash run.sh [--jobs N]
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${MARL_BASE_DIR:-$HERE/data}"               # ERA5 files, one folder per year
OUT="${MARL_OUT_DIR:-$HERE/results}"
VENV="${MARL_VENV:-$HOME/marl_env}"
if ! python3 -c "import ensurepip" 2>/dev/null; then
    sudo apt-get update && sudo apt-get install -y python3-venv python3-pip
fi
[ -x "$VENV/bin/pip" ] || python3 -m venv "$VENV"
if [ ! -f "$VENV/.marl_ready" ]; then
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
    "$VENV/bin/pip" install -r "$HERE/requirements.txt"
    touch "$VENV/.marl_ready"
fi
run() {     # output folder, then the options of the pipeline
    mkdir -p "$1"
    "$VENV/bin/python" -u "$HERE/marl_precipitation_pipeline.py" --base "$BASE" --out "$@" 2>&1 | tee -a "$1/run.log"
}
# short functional test (once), then the full run
if [ ! -f "${OUT}_quick/SUMMARY.txt" ]; then run "${OUT}_quick" --quick; fi
run "$OUT" "$@"
echo "FINISHED. Results: $OUT (key numbers in SUMMARY.txt)"
