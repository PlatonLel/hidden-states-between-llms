#!/usr/bin/env bash
set -euo pipefail

root="${PILOT_ROOT:-$HOME/hidden-states-between-llms}"
cd "$root"
export PYTHONPATH="${PILOT_CODE:-$root/code}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export USE_TF=0
export USE_FLAX=0

python="${PILOT_PYTHON:-/opt/software/python/envs/google_colab_gpu_2025/bin/python3.11}"
if [[ -z "${PILOT_PYTHON:-}" ]]; then
    export LD_LIBRARY_PATH="/opt/software/python/envs/google_colab_gpu_2025/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$python" -m pilot.run --root "$root" "$@"
