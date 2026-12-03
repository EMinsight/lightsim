#!/usr/bin/env bash
# Run benchmarks/quantum/speed.py in every environment with the same cores and thread pools.
#   [WAIT_LOAD=8] bash benchmarks/quantum/run_speed.sh TAG THREADS CORELIST [extra args]
# writes benchmarks/quantum/results/speed_<TAG>_<env>.json
set -u
TAG=$1; T=$2; CORES=$3; shift 3
cd "$(dirname "$0")/.."
export RAYON_NUM_THREADS=$T OMP_NUM_THREADS=$T NUMBA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export OMP_WAIT_POLICY=PASSIVE TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=$T TF_NUM_INTEROP_THREADS=2
mkdir -p benchmarks/quantum/results
# WAIT_LOAD=<x>: before each run, wait until the 1-minute load average has
# stayed below x for three minutes (a shared host); the load before and after
# each run is recorded in its result file.
wait_quiet() {
  [ -z "${WAIT_LOAD:-}" ] && return
  local ok=0
  while [ $ok -lt 6 ]; do
    if awk -v t="$WAIT_LOAD" '{exit !($1 < t)}' /proc/loadavg; then ok=$((ok + 1)); else ok=0; fi
    sleep 30
  done
  echo "quiet: $(cat /proc/loadavg)"
}
run() { local env=$1 name=$2; shift 2; wait_quiet; echo "== $name"; taskset -c "$CORES" .venv-$env/bin/python benchmarks/quantum/speed.py --out benchmarks/quantum/results/speed_${TAG}_${name}.json "$@" 2>&1 | grep -v "Warning\|warn(\|import pkg_resources\|oneDNN"; }
run ref lq --tools none "$@"
run ref ref --tools tw,pcvl,sf --no-lq-time "$@"
run pq pq --tools pq --pq-fock --no-lq-time "$@"
run mm mmfock --tools mm --no-lq-time --only fock_state_vector,fock_density_matrix "$@"
run mm mmgrad --tools mm --no-lq-time --only heralded_gradient_pure,heralded_gradient_lossy "$@"
[ -d .venv-sf ] && run sf sfgrad --tools sf --no-lq-time --only heralded_gradient_pure "$@"
