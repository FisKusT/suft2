#!/bin/bash
#SBATCH --job-name=bbf_suft_long_lambda0.1
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --array=0-103
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# BBF + SUFT with the single long (prioritized) replay buffer, tf_lambda 0.1, epsilon_train 0.05:
# the 26 Atari 100k games x runs 0-3 = one job array of 104 tasks
# --mail-type=END on a job array sends a single email when all of its tasks have ended
#
# Usage (from the repo, or from slurm_run): sbatch bbf_suft_long_lambda0.1_26games.sh
# Everything else (replay ratio, replay scheme, target_action_selection, ...) comes from bbf/configs/BBF.gin

TF_LAMBDA=0.1
EPSILON=0.05
NUM_RUNS=4

# The 26 games of the Atari 100k benchmark
GAMES=(Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand
       CrazyClimber DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster
       MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown)

# Task i runs game i / NUM_RUNS, run i % NUM_RUNS
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
GAME=${GAMES[$(( TASK_ID / NUM_RUNS ))]}
RUN_NUMBER=$(( TASK_ID % NUM_RUNS ))
if [ -z "$GAME" ]; then
  echo "No task for array index $TASK_ID (${#GAMES[@]} games x $NUM_RUNS runs)" >&2
  exit 1
fi

# The repo: the one sbatch was called from (Slurm runs a copy of this script from its spool
# directory), or the default below
BBF_DIR=${BBF_DIR:-$(git -C "${SLURM_SUBMIT_DIR:-.}" rev-parse --show-toplevel 2>/dev/null)}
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

GIN_BINDINGS=(
  "--gin_bindings=BBFAgent.tf_lambda = $TF_LAMBDA"
  "--gin_bindings=JaxDQNAgent.epsilon_train = $EPSILON"
)

RUN_NAME=suft_bbf_rr${RR}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_run${RUN_NUMBER}_${GAME}_100k
LOG_FILE=results/$RUN_NAME.log

echo "Task $TASK_ID: $GAME run $RUN_NUMBER, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, RR $RR," \
     "repo $BBF_DIR -> $LOG_FILE"

source venv/bin/activate
mkdir -p results

CUDA_VISIBLE_DEVICES=0 python -u -m bbf.train --gin_files="$GIN_FILE" --base_dir="results/$RUN_NAME" --run_number="$RUN_NUMBER" \
  "${GIN_BINDINGS[@]}" > "$LOG_FILE" 2>&1
