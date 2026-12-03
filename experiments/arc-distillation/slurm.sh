#!/usr/bin/env bash
set -euo pipefail

series=$1
shift
root="$HOME/hidden-states-between-llms"
runtime=/opt/software/python/envs/google_colab_gpu_2025
export LD_LIBRARY_PATH="$runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" USE_TF=0 USE_FLAX=0
cd "$series/source"
if [[ ${1:-} == --report ]]; then
    shift
    exec "$runtime/bin/python3.11" -m pilot.arc_report --series "$series" "$@"
fi
exec "$runtime/bin/python3.11" -m pilot.arc_distillation --root "$root" --data "$series/data" "$@"
