#!/bin/bash
#SBATCH --job-name=bbf_suft_qbert_rewnorm
#SBATCH --partition=L40s-4h
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --array=0-19
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# SUFT (BBF with the short/long term replay buffer) on Qbert with max reward normalization at sampling
# (DataEfficientAtariRunner.reward_normalization = 'max_at_sampling'): the replay buffer stores the raw rewards and
# divides positive rewards by the positive max and negative rewards by the negative max (abs) when sampling.
# Two methods, 10 runs each, one job array of 20 tasks:
#   hardcoded   max values from bbf/reward_normalization.py (Qbert: positive 3100, negative 0)
#   learned     largest positive / negative (abs) rewards seen so far in training (each new max is in the log)
#
# SUFT configuration (best of bbf_suft_sweep.sh, as in the 26 game runs):
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   short_term_buffer_size           1000, or the argument
# Fixed: replay_scheme = 'short_long', target_action_selection = True. Everything else (replay ratio, replay
# capacity, ...) comes from bbf/configs/BBF.gin
#
# Tasks: 2 methods x 10 runs (0-9) = 20 tasks, the run number varies fastest (0-9 hardcoded, 10-19 learned)
# A task whose log already holds all the evaluations is skipped, so finished runs are never overwritten
#
# Usage:
#   sbatch bbf_suft_qbert_reward_norm.sh                 submit the 20 tasks (short term buffer size 1000)
#   sbatch bbf_suft_qbert_reward_norm.sh 8000            short term buffer size 8000
#   sbatch --array=13 bbf_suft_qbert_reward_norm.sh      rerun one task
#   bash bbf_suft_qbert_reward_norm.sh --list            print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_qbert_reward_norm.sh

TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
DEFAULT_SHORT_SIZE=1000

GAME=Qbert
METHODS=(hardcoded learned)
RUNS=(0 1 2 3 4 5 6 7 8 9)

N_METHOD=${#METHODS[@]}
N_RUN=${#RUNS[@]}
N_TASKS=$(( N_METHOD * N_RUN ))

LIST=0
if [ "$1" = "--list" ]; then
  LIST=1
  shift
fi
SHORT_SIZE=${1:-$DEFAULT_SHORT_SIZE}
if ! [[ "$SHORT_SIZE" =~ ^[0-9]+$ ]]; then
  echo "Usage: sbatch $0 [short_term_buffer_size]   (or bash $0 --list [short_term_buffer_size])" >&2
  exit 1
fi

# Sets METHOD RUN_NUMBER for task index $1 (the run number varies fastest)
decode_task() {
  local i=$1
  RUN_NUMBER=${RUNS[$(( i % N_RUN ))]}
  METHOD=${METHODS[$(( i / N_RUN ))]}
}

if [ "$LIST" = 1 ]; then
  echo "$N_TASKS tasks (#SBATCH --array must be 0-$(( N_TASKS - 1 ))), $GAME, tf_lambda $TF_LAMBDA," \
       "epsilon_train $EPSILON, sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE"
  printf "%5s  %-10s %4s\n" task method run
  for (( t = 0; t < N_TASKS; t++ )); do
    decode_task $t
    printf "%5d  %-10s %4s\n" $t "$METHOD" "$RUN_NUMBER"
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
NUM_ITERATIONS=$(gin_value 'Runner\.num_iterations')
if [ -z "$REPLAY_RATIO" ] || [ -z "$BATCH_SIZE" ] || [ -z "$NUM_ITERATIONS" ]; then
  echo "Could not read BBFAgent.replay_ratio / BBFAgent.batch_size / Runner.num_iterations from the gin configs" >&2
  exit 1
fi
RR=$(awk -v r="$REPLAY_RATIO" -v b="$BATCH_SIZE" 'BEGIN { print r / b }')

BUFFER=bbf.replay_memory.subsequence_replay_buffer.ShortLongTermJaxSubsequenceParallelEnvReplayBuffer
# String values in double quotes: bbf/train.py strips single quotes from the bindings
GIN_BINDINGS=(
  "--gin_bindings=BBFAgent.replay_scheme = \"short_long\""
  "--gin_bindings=BBFAgent.target_action_selection = True"
  "--gin_bindings=BBFAgent.tf_lambda = $TF_LAMBDA"
  "--gin_bindings=JaxDQNAgent.epsilon_train = $EPSILON"
  "--gin_bindings=$BUFFER.sampling_fraction = $SAMPLING_FRACTION"
  "--gin_bindings=$BUFFER.short_term_buffer_size = $SHORT_SIZE"
  "--gin_bindings=DataEfficientAtariRunner.reward_normalization = \"max_at_sampling\""
  "--gin_bindings=DataEfficientAtariRunner.reward_max_source = \"$METHOD\""
)

RUN_NAME=suft_rewnorm_${METHOD}_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_run${RUN_NUMBER}_${GAME}_100k
LOG_FILE=results/$RUN_NAME.log

# A finished run (one evaluation per iteration in its log) is not run again
if [ -f "$LOG_FILE" ]; then
  DONE_EVALS=$(grep -c "Average undiscounted return per evaluation episode" "$LOG_FILE")
  if [ "$DONE_EVALS" -ge "$NUM_ITERATIONS" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME $METHOD run $RUN_NUMBER already finished" \
         "($DONE_EVALS evaluations in $LOG_FILE), skipping"
    exit 0
  fi
fi

echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME $METHOD max values, run $RUN_NUMBER, tf_lambda $TF_LAMBDA," \
     "epsilon_train $EPSILON, sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE -> $LOG_FILE"

source venv/bin/activate
mkdir -p results

# bbf/train.py prints the replay buffer configuration at the top of the log
CUDA_VISIBLE_DEVICES=0 python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" --run_number="$RUN_NUMBER" \
  "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1
