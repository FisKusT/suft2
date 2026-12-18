#!/bin/bash
#SBATCH --job-name=bbf_suft_s125_wf_10g
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --array=0-19%2
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# The bbf_suft_short125_wait_full_25games.sh configuration on 10 games, as one job array. Each task runs 2 runs of
# one game side by side on the same GPU (10 games x 4 runs = 40 runs = 20 tasks, at most 2 tasks at a time):
#   short_term_buffer_size           125
#   wait_for_full_short_term         True (no updates after a reset until the short term buffer is full)
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   games                            Kangaroo DemonAttack CrazyClimber ChopperCommand BankHeist Frostbite Jamesbond
#                                    Amidar Qbert Asterix
#   runs                             0 1 2 3, paired as (0 1) and (2 3) in one task
# Same gin bindings and log / result names as bbf_suft_short125_wait_full_25games.sh, so the results sit next to its.
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value). Everything else (replay
# ratio, resets, replay capacity, ...) comes from bbf/configs/BBF.gin
# Resources per task (shared by its 2 runs): 1 GPU, 12 CPU cores, 32G RAM. Each run may use at most JAX_MEM_FRACTION of
# the GPU memory: JAX preallocates 75% by default, which would leave no room for the second run.
# On nvidia-smi each job therefore takes 90% of the GPU RAM from the start (2 runs x 45%, reserved by JAX, not what
# the runs actually use). The job prints this at the top of its Slurm output.
#
# Usage:
#   sbatch bbf_suft_short125_wait_full_10games_paired.sh                      submit all 20 tasks, 2 at a time
#   sbatch --array=0-19%4 bbf_suft_short125_wait_full_10games_paired.sh       at most 4 tasks at a time
#   sbatch --array=7 bbf_suft_short125_wait_full_10games_paired.sh            rerun one task (both of its runs)
#   sbatch --partition=L40s-4h bbf_suft_short125_wait_full_10games_paired.sh  on another partition
#   bash bbf_suft_short125_wait_full_10games_paired.sh --list                 print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_short125_wait_full_10games_paired.sh

SHORT_SIZE=125
WAIT_FULL=True
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
GAMES=(Kangaroo DemonAttack CrazyClimber ChopperCommand BankHeist Frostbite Jamesbond Amidar Qbert Asterix)
RUNS=(0 1 2 3)
RUNS_PER_TASK=2
JAX_MEM_FRACTION=0.45

N_GAME=${#GAMES[@]}
N_RUN=${#RUNS[@]}
if (( N_RUN % RUNS_PER_TASK != 0 )); then
  echo "The number of runs ($N_RUN) must be a multiple of RUNS_PER_TASK ($RUNS_PER_TASK)" >&2
  exit 1
fi
N_PAIR=$(( N_RUN / RUNS_PER_TASK ))
N_TASKS=$(( N_GAME * N_PAIR ))

# Sets GAME and TASK_RUNS (the run numbers of this task) for task index $1 (the run pair varies fastest)
decode_task() {
  local i=$1
  local pair=$(( i % N_PAIR )); i=$(( i / N_PAIR ))
  GAME=${GAMES[$i]}
  TASK_RUNS=("${RUNS[@]:$(( pair * RUNS_PER_TASK )):$RUNS_PER_TASK}")
}

if [ "$1" = "--list" ]; then
  echo "$N_TASKS tasks (#SBATCH --array must be 0-$(( N_TASKS - 1 ))), $RUNS_PER_TASK runs each:" \
       "short $SHORT_SIZE, wait_full $WAIT_FULL, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION"
  printf "%5s  %-15s %s\n" task game runs
  for (( t = 0; t < N_TASKS; t++ )); do
    decode_task $t
    printf "%5d  %-15s %s\n" $t "$GAME" "${TASK_RUNS[*]}"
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

# Run name of wait_for_full_short_term True: short_wait_full_long_keep_training (False keeps wait_fullFalse)
if [ "$WAIT_FULL" = True ]; then WAIT_TAG=short_wait_full_long_keep_training; else WAIT_TAG=wait_full$WAIT_FULL; fi

source venv/bin/activate
mkdir -p results

# Both runs share the GPU: cap each one's share of the GPU memory instead of JAX's default 75% preallocation
export XLA_PYTHON_CLIENT_MEM_FRACTION=$JAX_MEM_FRACTION
GPU_PERCENT_PER_RUN=$(awk -v f="$JAX_MEM_FRACTION" 'BEGIN { print f * 100 }')
GPU_PERCENT_PER_TASK=$(awk -v f="$JAX_MEM_FRACTION" -v n="${#TASK_RUNS[@]}" 'BEGIN { print f * n * 100 }')
echo "nvidia-smi: this job takes ${GPU_PERCENT_PER_TASK}% of the GPU RAM from the start" \
     "(${#TASK_RUNS[@]} runs x ${GPU_PERCENT_PER_RUN}% each, preallocated by JAX with" \
     "XLA_PYTHON_CLIENT_MEM_FRACTION=$JAX_MEM_FRACTION). This is reserved memory, not what the runs actually use."

PIDS=()
LOG_FILES=()
for RUN_NUMBER in "${TASK_RUNS[@]}"; do
  RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_${WAIT_TAG}_run${RUN_NUMBER}_${GAME}_100k
  LOG_FILE=results/$RUN_NAME.log
  echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME run $RUN_NUMBER, RR $RR, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON," \
       "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, wait_for_full_short_term $WAIT_FULL -> $LOG_FILE"
  # bbf/train.py prints the replay buffer configuration at the top of the log
  CUDA_VISIBLE_DEVICES=0 python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" \
    --run_number="$RUN_NUMBER" "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1 &
  PIDS+=($!)
  LOG_FILES+=("$LOG_FILE")
done

# Wait for both runs; the task fails if any run failed
STATUS=0
for k in "${!PIDS[@]}"; do
  if wait "${PIDS[$k]}"; then
    echo "Run ${TASK_RUNS[$k]} finished: ${LOG_FILES[$k]}"
  else
    rc=$?
    echo "Run ${TASK_RUNS[$k]} failed with exit code $rc, see ${LOG_FILES[$k]}" >&2
    STATUS=1
  fi
done
exit $STATUS
