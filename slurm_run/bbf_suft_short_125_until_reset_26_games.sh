#!/bin/bash
#SBATCH --job-name=bbf_suft_s125_until_reset
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --array=0-51
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# The bbf_suft_short125_wait_full_25games.sh configuration until the first network reset, then the long term buffer
# only until the end of training (BBFAgent.long_term_only_after_resets = 1): at the first reset (~step 20k) the short
# term buffer is flushed into the long term buffer, new transitions go into the long term buffer, every batch comes
# from the long term buffer and the SUFT term is no longer added. One job array, each task runs 2 runs of one game
# side by side on the same GPU (26 games x 4 runs = 104 runs = 52 tasks):
#   short_term_buffer_size           125
#   wait_for_full_short_term         True (no updates after a reset until the short term buffer is full)
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   games                            the 26 Atari 100k games
#   long_term_only_after_resets      1 (long term buffer only, no SUFT, from the first reset on)
#   runs                             0 1 2 3, paired as (0 1) and (2 3) in one task
# wait_for_full_short_term only pauses after a reset that refills the short term buffer: here the first reset stops
# the short term buffer instead, so it never pauses (kept True for the same bindings as the 25 games script, but left
# out of the log name). Log / result name: ..._tf_lambda0.1_suft_until_reset1_run{R}_{Game}_100k
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value). Everything else (replay
# ratio, resets, replay capacity, ...) comes from bbf/configs/BBF.gin
# Resources per task (shared by its 2 runs): 1 GPU, 12 CPU cores, 32G RAM, and GPU_GB_PER_TASK (40GB) of the GPU RAM,
# split evenly between the 2 runs (20GB each). JAX preallocates each run's share at its start (JAX's default of 75% per
# process would leave no room for the second run), so on nvidia-smi the job takes 40GB from the start. The job prints
# this at the top of its Slurm output.
#
# Usage:
#   sbatch bbf_suft_short_125_until_reset_26_games.sh                      submit all 52 tasks
#   sbatch --array=0-51%2 bbf_suft_short_125_until_reset_26_games.sh       at most 2 tasks at a time
#   sbatch --array=7 bbf_suft_short_125_until_reset_26_games.sh            rerun one task (both of its runs)
#   sbatch --partition=L40s-4h bbf_suft_short_125_until_reset_26_games.sh  on another partition
#   bash bbf_suft_short_125_until_reset_26_games.sh --list                 print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_short_125_until_reset_26_games.sh

SHORT_SIZE=125
WAIT_FULL=True
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
LONG_ONLY_AFTER_RESETS=1
GAMES=(Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand
       CrazyClimber DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster
       MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown)
RUNS=(0 1 2 3)
RUNS_PER_TASK=2
GPU_GB_PER_TASK=40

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
       "short $SHORT_SIZE, wait_full $WAIT_FULL, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION," \
       "SUFT until reset $LONG_ONLY_AFTER_RESETS"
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
  "--gin_bindings=BBFAgent.long_term_only_after_resets = $LONG_ONLY_AFTER_RESETS"
)

source venv/bin/activate
mkdir -p results

# GPU RAM: GPU_GB_PER_TASK split evenly between the runs. JAX takes a fraction of the GPU memory, so turn the GB into a
# fraction of this GPU's total memory (46068 MiB on an L40S if nvidia-smi can't tell)
GPU_TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
GPU_TOTAL_MIB=${GPU_TOTAL_MIB:-46068}
GPU_GB_PER_RUN=$(awk -v g="$GPU_GB_PER_TASK" -v n="${#TASK_RUNS[@]}" 'BEGIN { print g / n }')
JAX_MEM_FRACTION=$(awk -v g="$GPU_GB_PER_RUN" -v t="$GPU_TOTAL_MIB" 'BEGIN { printf "%.4f", g * 1024 / t }')
if awk -v g="$GPU_GB_PER_TASK" -v t="$GPU_TOTAL_MIB" 'BEGIN { exit !(g * 1024 > t) }'; then
  echo "GPU_GB_PER_TASK ${GPU_GB_PER_TASK}GB is more than this GPU's $(( GPU_TOTAL_MIB / 1024 ))GB" >&2
  exit 1
fi
export XLA_PYTHON_CLIENT_MEM_FRACTION=$JAX_MEM_FRACTION
GPU_PERCENT_PER_TASK=$(awk -v g="$GPU_GB_PER_TASK" -v t="$GPU_TOTAL_MIB" 'BEGIN { printf "%.0f", g * 1024 / t * 100 }')
echo "nvidia-smi: this job takes ${GPU_GB_PER_TASK}GB (${GPU_PERCENT_PER_TASK}%) of the GPU RAM from the start" \
     "(${#TASK_RUNS[@]} runs x ${GPU_GB_PER_RUN}GB each, preallocated by JAX with" \
     "XLA_PYTHON_CLIENT_MEM_FRACTION=$JAX_MEM_FRACTION of ${GPU_TOTAL_MIB}MiB). This is reserved memory, not what the" \
     "runs actually use."

PIDS=()
LOG_FILES=()
for RUN_NUMBER in "${TASK_RUNS[@]}"; do
  # SUFT (and the short term buffer) until reset $LONG_ONLY_AFTER_RESETS, long term buffer only after it
  RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_suft_until_reset${LONG_ONLY_AFTER_RESETS}_run${RUN_NUMBER}_${GAME}_100k
  LOG_FILE=results/$RUN_NAME.log
  echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME run $RUN_NUMBER, RR $RR, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON," \
       "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, wait_for_full_short_term $WAIT_FULL," \
       "long_term_only_after_resets $LONG_ONLY_AFTER_RESETS -> $LOG_FILE"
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
