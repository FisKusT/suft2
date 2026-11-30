#!/bin/bash
#SBATCH --job-name=bbf_suft_s1000_l0.1_e0.05
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --array=0-103
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# SUFT with the short/long term replay buffer, one configuration on the 26 Atari 100k games, as one
# job array (26 games x 4 runs = 104 tasks):
#   short_term_buffer_size           1000
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.5 (the BBF.gin value)
#   runs                             0 1 2 3
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value). Everything else (replay
# ratio, resets, replay capacity, ...) comes from bbf/configs/BBF.gin
#
# Usage:
#   sbatch bbf_suft_short1000_lambda0.1_eps0.05.sh                   submit all 104 tasks
#   sbatch --array=0-103%20 bbf_suft_short1000_lambda0.1_eps0.05.sh  at most 20 tasks at a time
#   sbatch --array=17 bbf_suft_short1000_lambda0.1_eps0.05.sh        rerun one task
#   sbatch --partition=L40s-4h bbf_suft_short1000_lambda0.1_eps0.05.sh  on another partition
#   bash bbf_suft_short1000_lambda0.1_eps0.05.sh --list              print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_short1000_lambda0.1_eps0.05.sh

SHORT_SIZE=1000
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.5
# The 26 games of the Atari 100k benchmark
GAMES=(Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand
       CrazyClimber DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster
       MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown)
RUNS=(0 1 2 3)

N_GAME=${#GAMES[@]}
N_RUN=${#RUNS[@]}
N_TASKS=$(( N_GAME * N_RUN ))

# Sets GAME RUN_NUMBER for task index $1 (the run number varies fastest)
decode_task() {
  RUN_NUMBER=${RUNS[$(( $1 % N_RUN ))]}
  GAME=${GAMES[$(( $1 / N_RUN ))]}
}

if [ "$1" = "--list" ]; then
  echo "$N_TASKS tasks (#SBATCH --array must be 0-$(( N_TASKS - 1 ))):" \
       "short $SHORT_SIZE, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION"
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

# Whether updates wait after every reset until the short term buffer is full again (True or False,
# False when it is not set in the gin configs). Also passed as a binding, so the run always matches its name
WAIT_FULL=$(sed -n "s/^BBFAgent\.wait_for_full_short_term *= *\(True\|False\).*/\1/p" bbf/configs/BBF.gin "$GIN_FILE" | tail -1)
WAIT_FULL=${WAIT_FULL:-False}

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

RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_wait_full${WAIT_FULL}_run${RUN_NUMBER}_${GAME}_100k
LOG_FILE=results/$RUN_NAME.log

echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME run $RUN_NUMBER, RR $RR, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON," \
     "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, wait_for_full_short_term $WAIT_FULL -> $LOG_FILE"

source venv/bin/activate
mkdir -p results

# bbf/train.py prints the replay buffer configuration at the top of the log
CUDA_VISIBLE_DEVICES=0 python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" --run_number="$RUN_NUMBER" \
  "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1
