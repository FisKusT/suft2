#!/bin/bash
#SBATCH --job-name=bbf_suft_small_short_rr8
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --array=0-7
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# The small short term buffer SUFT sweep (bbf_suft_small_short_sweep.sh, RR 2) at RR 8 with wait_for_full_short_term
# True, as one job array (1 game x 4 sizes x 4 runs = 16 runs, 2 runs per job = 8 jobs):
#   replay ratio                     8 (gradient updates per env step, the BBF paper default)
#   short_term_buffer_size           16 32 64 128
#   wait_for_full_short_term         True (no updates after a reset until the short term buffer is full)
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   games                            CrazyClimber
#   runs                             0 1 2 3, in pairs (0 1) and (2 3)
# Each job runs 2 runs of the same game and short term size at the same time on its one GPU, each with half of the
# job's CPUs (12) and half of GPU_MEM_GB (40GB) of GPU memory. JAX would otherwise preallocate 75% of the GPU per
# process, so the second run would run out of memory. --mem (32G) is the host RAM of the whole job, shared by both runs.
# RR 8 comes from bbf/configs/BBF.gin (replay_ratio 256, batches_to_group 8, reset_every 5_000: 18 resets, see
# slurm_run/bbf_replay_ratio_change.txt). The RR in the run name is read from the gin configs.
# wait_for_full_short_term needs reset_every > short_term_buffer_size, which holds for every size here (max 128).
# Same gin bindings and log / result names as bbf_suft_small_short_sweep.sh, apart from rr8 in the name. Runs are
# full Atari 100K (10 iterations of 10,000 steps). The earlier runs of this sweep stopped at 30K and are named _30k.
# RR 8 does 4x the gradient steps of RR 2, so a task takes roughly 4x as long.
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value). Everything else (replay
# ratio, resets, replay capacity, ...) comes from bbf/configs/BBF.gin
#
# Usage:
#   sbatch bbf_suft_small_short_sweep_rr8.sh                     submit all 8 jobs (16 runs)
#   sbatch --array=0-7%4 bbf_suft_small_short_sweep_rr8.sh       at most 4 jobs at a time
#   sbatch --array=5 bbf_suft_small_short_sweep_rr8.sh           rerun one job (both of its runs)
#   sbatch --partition=L40s-4h bbf_suft_small_short_sweep_rr8.sh on another partition
#   bash bbf_suft_small_short_sweep_rr8.sh --list                print the job table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_small_short_sweep_rr8.sh

SHORT_SIZES=(16 32 64 128)
WAIT_FULL=True
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
GAMES=(CrazyClimber)
RUNS=(0 1 2 3)

RUNS_PER_JOB=2
# GPU memory for the whole job in GB, split evenly between its runs
GPU_MEM_GB=40

N_GAME=${#GAMES[@]}
N_SHORT=${#SHORT_SIZES[@]}
N_RUN=${#RUNS[@]}
if (( N_RUN % RUNS_PER_JOB != 0 )); then
  echo "The number of runs (${N_RUN}) must be a multiple of RUNS_PER_JOB (${RUNS_PER_JOB})" >&2
  exit 1
fi
N_RUN_GROUP=$(( N_RUN / RUNS_PER_JOB ))
N_TASKS=$(( N_GAME * N_SHORT * N_RUN_GROUP ))

# Sets GAME SHORT_SIZE and JOB_RUNS (the RUNS_PER_JOB run numbers of the job) for job index $1
# (the run pair varies fastest, the game slowest)
decode_task() {
  local i=$1
  local group=$(( i % N_RUN_GROUP ));           i=$(( i / N_RUN_GROUP ))
  SHORT_SIZE=${SHORT_SIZES[$(( i % N_SHORT ))]}; i=$(( i / N_SHORT ))
  GAME=${GAMES[$i]}
  JOB_RUNS=("${RUNS[@]:$(( group * RUNS_PER_JOB )):$RUNS_PER_JOB}")
}

if [ "$1" = "--list" ]; then
  echo "$N_TASKS jobs of $RUNS_PER_JOB runs (#SBATCH --array must be 0-$(( N_TASKS - 1 ))):" \
       "wait_full $WAIT_FULL, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION"
  printf "%5s  %-13s %6s  %s\n" job game short runs
  for (( t = 0; t < N_TASKS; t++ )); do
    decode_task $t
    printf "%5d  %-13s %6s  %s\n" $t "$GAME" "$SHORT_SIZE" "${JOB_RUNS[*]}"
  done
  exit 0
fi

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
  echo "Submit with sbatch (it is a job array), or run 'bash $0 --list' to see the tasks" >&2
  exit 1
fi
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TASKS" ]; then
  echo "No task for array index $SLURM_ARRAY_TASK_ID ($N_TASKS tasks)" >&2
  exit 1
fi
decode_task "$SLURM_ARRAY_TASK_ID"

# The repo on this server (the job runs from a copy of this script in the Slurm spool directory)
BBF_DIR=${BBF_DIR:-/home/dsi/fiskustal/talfiskus/suft2/suft2}
GIN_FILE=bbf/configs/${GAME}.gin

cd "$BBF_DIR" || exit 1
if [ ! -f "$GIN_FILE" ]; then
  echo "No gin config for game '$GAME': $BBF_DIR/$GIN_FILE" >&2
  exit 1
fi

# Value of a gin parameter (the game config wins over BBF.gin if it overrides the value)
gin_value() {
  sed -n "s/^$1 *= *\([0-9_.]\+\).*/\1/p" bbf/configs/BBF.gin "$GIN_FILE" | tail -1 | tr -d _
}
# Replay ratio in gradient updates per env step, as in the BBF paper: gin replay_ratio / batch_size
REPLAY_RATIO=$(gin_value 'BBFAgent\.replay_ratio')
BATCH_SIZE=$(gin_value 'BBFAgent\.batch_size')
if [ -z "$REPLAY_RATIO" ] || [ -z "$BATCH_SIZE" ]; then
  echo "Could not read BBFAgent.replay_ratio / BBFAgent.batch_size from the gin configs" >&2
  exit 1
fi
RR=$(awk -v r="$REPLAY_RATIO" -v b="$BATCH_SIZE" 'BEGIN { print r / b }')

BUFFER=bbf.replay_memory.subsequence_replay_buffer.ShortLongTermJaxSubsequenceParallelEnvReplayBuffer
# String values in double quotes: bbf/train.py strips single quotes from the bindings
GIN_BINDINGS=(
  "--gin_bindings=BBFAgent.replay_scheme = \"short_long\""
  "--gin_bindings=BBFAgent.target_action_selection = True"
  "--gin_bindings=BBFAgent.tf_lambda = $TF_LAMBDA"
  "--gin_bindings=BBFAgent.wait_for_full_short_term = $WAIT_FULL"
  "--gin_bindings=JaxDQNAgent.epsilon_train = $EPSILON"
  "--gin_bindings=$BUFFER.sampling_fraction = $SAMPLING_FRACTION"
  "--gin_bindings=$BUFFER.short_term_buffer_size = $SHORT_SIZE"
)

# Share of the GPU memory each run may use: GPU_MEM_GB / RUNS_PER_JOB out of the GPU's total memory
GPU_TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -z "$GPU_TOTAL_MIB" ]; then
  echo "Could not read the GPU memory with nvidia-smi" >&2
  exit 1
fi
MEM_FRACTION=$(awk -v g="$GPU_MEM_GB" -v n="$RUNS_PER_JOB" -v t="$GPU_TOTAL_MIB" 'BEGIN { printf "%.3f", g * 1024 / n / t }')
if awk -v f="$MEM_FRACTION" 'BEGIN { exit !(f * '"$RUNS_PER_JOB"' > 0.98) }'; then
  echo "GPU_MEM_GB ${GPU_MEM_GB}GB does not fit on this GPU (${GPU_TOTAL_MIB} MiB)" >&2
  exit 1
fi
CPUS_PER_RUN=$(( ${SLURM_CPUS_PER_TASK:-$RUNS_PER_JOB} / RUNS_PER_JOB ))
(( CPUS_PER_RUN >= 1 )) || CPUS_PER_RUN=1

source venv/bin/activate
mkdir -p results

echo "Job $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME runs ${JOB_RUNS[*]}, RR $RR, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON," \
     "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, wait_for_full_short_term $WAIT_FULL;" \
     "per run: GPU memory fraction $MEM_FRACTION of ${GPU_TOTAL_MIB} MiB, $CPUS_PER_RUN CPUs"

# Starts the runs in the background, then waits for all of them. The job fails if any run fails
PIDS=()
for RUN_NUMBER in "${JOB_RUNS[@]}"; do
  RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_wait_full${WAIT_FULL}_run${RUN_NUMBER}_${GAME}_100k
  LOG_FILE=results/$RUN_NAME.log
  echo "  run $RUN_NUMBER -> $LOG_FILE"
  # bbf/train.py prints the replay buffer configuration at the top of the log
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM_FRACTION \
  OMP_NUM_THREADS=$CPUS_PER_RUN MKL_NUM_THREADS=$CPUS_PER_RUN \
    python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" --run_number="$RUN_NUMBER" \
    "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1 &
  PIDS+=($!)
done

STATUS=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "  run ${JOB_RUNS[$i]} finished"
  else
    CODE=$?
    echo "  run ${JOB_RUNS[$i]} failed with exit code $CODE" >&2
    STATUS=1
  fi
done
exit $STATUS
