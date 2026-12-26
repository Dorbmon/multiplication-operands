#!/usr/bin/env bash
# Run in a separate copy of this package. Inference replaces circuit/data outputs.
set -euo pipefail
cd "$(dirname "$0")"
run_experiment() {
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
    python -u "$@"
}
run_experiment boundary.py
run_experiment grid.py
run_experiment specificity.py
for split in dev test; do
    run_experiment paths.py "$split"
    run_experiment circuit_test.py "$split"
done
run_experiment screen.py layers
run_experiment screen.py 22
run_experiment channels.py
run_experiment refinement.py
run_experiment crossed.py
run_experiment alternatives.py
run_experiment stress.py
run_experiment graph.py search
for split in test new; do
    run_experiment graph.py "$split"
    run_experiment temporal.py "$split"
done
run_experiment controls.py
run_experiment detached.py
run_experiment decoder.py
run_experiment units.py
run_experiment consistency.py
run_experiment precision.py
run_experiment readout.py
run_experiment measure.py
