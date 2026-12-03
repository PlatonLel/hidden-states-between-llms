#!/usr/bin/env bash
set -euo pipefail

series="${1:?series directory}"
stage="${2:?stage}"
shift 2
root="$HOME/hidden-states-between-llms"
python="/opt/software/python/envs/google_colab_gpu_2025/bin/python3.11"
export LD_LIBRARY_PATH="/opt/software/python/envs/google_colab_gpu_2025/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$series/source"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
cd "$series"
case "$stage" in
    prepare)
        sha256sum -c input/ALCE-data.sha256
        tar -xf input/ALCE-data.tar -C input ALCE-data/asqa_eval_gtr_top100_reranked_oracle.json
        exec "$python" -m pilot.asqa_data input/ALCE-data/asqa_eval_gtr_top100_reranked_oracle.json tasks
        ;;
    dev|test)
        exec "$python" -m pilot.asqa_transfer --root "$root" --tasks "$series/tasks" --split "$stage" --out "$series/$stage" --modes "$@"
        ;;
    report)
        exec "$python" -m pilot.asqa_report "$series" "$@"
        ;;
    *)
        exit 2
        ;;
esac
