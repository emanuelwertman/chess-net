# Source from every Intel GPU (pvc partition) job:  source slurm/xpu_env.sh
# Settings follow measurements on ACES PVC nodes (Intel Data Center GPU Max 1100), Dec 2026.
module purge
module load GCCcore/13.3.0 Python/3.12.3          # before activating the venv (else libssl ImportError)
source "${SCRATCH}/chess/venv_xpu/bin/activate"   # torch==2.15.0 from the /whl/xpu index (env/setup_aces_xpu.sh)

export CHESSNET_DEVICE=xpu
export PYTHONUNBUFFERED=1
# Never on XPU: makes the first collective of a big process segfault.
unset PYTORCH_CUDA_ALLOC_CONF
# Separate compile cache from the H100 one; mode "default" only (max-autotune explodes the file count).
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SCRATCH}/chess/inductor_cache_xpu}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# oneCCL: one worker thread per process, pinned to a core this job actually owns
# (its default pinning picks cores outside the job's cgroup -> pthread_create returns 22).
NPROC_XPU="${NGPUS:-${SLURM_GPUS_ON_NODE:-1}}"
export CCL_WORKER_COUNT=1
CCL_WORKER_AFFINITY=$(python - "$NPROC_XPU" <<'PY'
import os, sys
n = int(sys.argv[1]); cores = sorted(os.sched_getaffinity(0))
# last n cores for the oneCCL workers; the trainer threads keep the first ones
pick = cores[-n:] if len(cores) >= n else (cores * n)[:n]
print(",".join(map(str, pick)))
PY
)
export CCL_WORKER_AFFINITY
CORES_TOTAL=$(python -c "import os; print(len(os.sched_getaffinity(0)))")
export OMP_NUM_THREADS=$(( CORES_TOTAL / NPROC_XPU > 1 ? CORES_TOTAL / NPROC_XPU - 1 : 1 ))
echo "[xpu_env] host=$(hostname) cores=$CORES_TOTAL nproc=$NPROC_XPU ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-unset} CCL_WORKER_AFFINITY=$CCL_WORKER_AFFINITY OMP_NUM_THREADS=$OMP_NUM_THREADS"
