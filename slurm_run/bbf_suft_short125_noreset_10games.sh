#!/bin/bash
#SBATCH --job-name=bbf_suft_short125_nr
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --array=0-39
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# The best configuration of the CrazyClimber small short term sweep (bbf_suft_small_short_sweep.sh), without
# network resets, on 10 Atari 100k games, as one job array (10 games x 4 runs = 40 tasks):
#   reset_every                      0 (no resets, so the short term buffer is never flushed)
#   wait_for_full_short_term         False (nothing to wait for without resets)
#   short_term_buffer_size           125
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   games                            Kangaroo DemonAttack CrazyClimber Gopher UpNDown Assault KungFuMaster
#                                    Boxing Alien Seaquest
#   runs                             0 1 2 3
# Same gin bindings as bbf_suft_small_short_sweep.sh plus the two above. The log / result names end in _noreset
# instead of _wait_full<True|False>, so they don't mix with the runs that had resets.
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value), reset_every = 0,
# wait_for_full_short_term = False. Everything else (replay ratio, replay capacity, ...) comes from bbf/configs/BBF.gin
#
# Usage:
#   sbatch bbf_suft_short125_noreset_10games.sh                     submit all 40 tasks
#   sbatch --array=0-39%4 bbf_suft_short125_noreset_10games.sh      at most 4 tasks at a time
#   sbatch --array=17 bbf_suft_short125_noreset_10games.sh          rerun one task
#   sbatch --partition=L40s-4h bbf_suft_short125_noreset_10games.sh on another partition
#   bash bbf_suft_short125_noreset_10games.sh --list                print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_short125_noreset_10games.sh

SHORT_SIZE=125
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
GAMES=(Kangaroo DemonAttack CrazyClimber Gopher UpNDown Assault KungFuMaster Boxing Alien Seaquest)
RUNS=(0 1 2 3)

N_GAME=${#GAMES[@]}
N_RUN=${#RUNS[@]}
N_TASKS=$(( N_GAME * N_RUN ))

# Sets GAME RUN_NUMBER for task index $1 (the run number varies fastest)
decode_task() {
  local i=$1
  RUN_NUMBER=${RUNS[$(( i % N_RUN ))]}; i=$(( i / N_RUN ))
  GAME=${GAMES[$i]}
}

if [ "$1" = "--list" ]; then
  echo "$N_TASKS tasks (#SBATCH --array must be 0-$(( N_TASKS - 1 ))):" \
       "no resets, short $SHORT_SIZE, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION"
  printf "%5s  %-15s %4s\n" task game run
  for (( t = 0; t < N_TASKS; t++ )); do
    decode_task $t
    printf "%5d  %-15s %4s\n" $t "$GAME" "$RUN_NUMBER"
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
  "--gin_bindings=BBFAgent.reset_every = 0"
  "--gin_bindings=BBFAgent.wait_for_full_short_term = False"
  "--gin_bindings=JaxDQNAgent.epsilon_train = $EPSILON"
  "--gin_bindings=$BUFFER.sampling_fraction = $SAMPLING_FRACTION"
  "--gin_bindings=$BUFFER.short_term_buffer_size = $SHORT_SIZE"
)

RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_noreset_run${RUN_NUMBER}_${GAME}_100k
LOG_FILE=results/$RUN_NAME.log

echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME run $RUN_NUMBER, RR $RR, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON," \
     "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, no resets -> $LOG_FILE"

source venv/bin/activate
mkdir -p results

# bbf/train.py prints the replay buffer configuration at the top of the log
CUDA_VISIBLE_DEVICES=0 python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" --run_number="$RUN_NUMBER" \
  "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1
