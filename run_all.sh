#!/usr/bin/env bash
# Unattended run: tests, checks, the study, the report. Stops at the first failure and says why.
#   ./run_all.sh OUT_DIR HOURS [--tiny | --seeds N] [--dagger]
# Safe to run again: finished pieces are skipped. Writes OUT_DIR/STATUS (running, done or failed).
set -uo pipefail
out=$1 hours=$2; shift 2
export PROCS=${PROCS:-$(nproc)} PYTHONPATH= PYTHONUNBUFFERED=1
mkdir -p "$out"
py=${PYTHON:-.venv/bin/python}
echo running > "$out/STATUS"
step() {
    echo "== $*"
    "$@" 2>&1 || { echo "failed: $*" | tee "$out/STATUS"; exit 1; }
}
main() {
    step $py -m pytest -q tests
    [ -f "$out/gates.json" ] || step $py -m scripts.check_gates "$out/gates.json" "$GATE_N"
    step timeout -k 10 "${hours}h" $py -m scripts.experiment "$out" "$@"
    report=report; [[ " $* " == *" --dagger "* ]] && report=report_dagger
    step $py -m scripts.$report "$out"
    echo done > "$out/STATUS"
}
GATE_N=300; [[ " $* " == *" --tiny "* ]] && GATE_N=60
main "$@" > >(tee -a "$out/log.txt") 2>&1
