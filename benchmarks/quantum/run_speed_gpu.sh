#!/usr/bin/env bash
# GPU half of the speed benchmark; run inside a GPU reservation (the held card is cuda:0).
#   bash benchmarks/quantum/run_speed_gpu.sh TAG THREADS CORELIST [extra args]
set -u
TAG=$1; T=$2; CORES=$3; shift 3
cd "$(dirname "$0")/.."
export RAYON_NUM_THREADS=$T OMP_NUM_THREADS=$T NUMBA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export OMP_WAIT_POLICY=PASSIVE TF_CPP_MIN_LOG_LEVEL=3 TF_NUM_INTRAOP_THREADS=$T TF_NUM_INTEROP_THREADS=2 TF_FORCE_GPU_ALLOW_GROWTH=true
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
run() { local env=$1 name=$2; shift 2; [ -x .venv-$env/bin/python ] && .venv-$env/bin/python -c "import numpy" 2>/dev/null || { echo "no usable .venv-$env"; return; }; echo "== $name"; taskset -c "$CORES" .venv-$env/bin/python benchmarks/quantum/speed.py --out benchmarks/quantum/results/speed_${TAG}_${name}.json "$@" 2>&1 | grep -v "Warning\|warn(\|import pkg_resources\|oneDNN"; }
run ref gpu --tools none --gpu --no-lq-time --only permanent,distribution "$@"
BENCH_DEVICE=gpu run pqgpu gpupq --tools pq --pq-fock --pq-fock-only --pq-connector jax --no-lq-time --only distribution,heralded_gradient_pure "$@"
BENCH_DEVICE=gpu run mmgpu gpummfock --tools mm --mm-tf --no-lq-time --only fock_state_vector,fock_density_matrix "$@"
BENCH_DEVICE=gpu run mmgpu gpummgrad --tools mm --no-lq-time --only heralded_gradient_pure,heralded_gradient_lossy "$@"
BENCH_DEVICE=gpu run sfgpu gpusf --tools sf --no-lq-time --only heralded_gradient_pure "$@"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
