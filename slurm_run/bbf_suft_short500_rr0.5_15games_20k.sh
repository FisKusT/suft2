#!/bin/bash
#SBATCH --job-name=bbf_suft_short500_rr0.5_20k
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --array=0-29
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# SUFT with a short term buffer of 500 at RR 0.5 on 15 Atari 100k games, stopped after 20K steps, as one job array
# (15 games x 4 runs = 60 runs, 2 runs per job = 30 jobs). The RR 0.5 version of bbf_suft_short64_rr8_15games.sh; the
# matching baseline is bbf_baseline_rr0.5_15games_20k.sh:
#   replay ratio                     0.5 (1 gradient update every 2 env steps), pinned below
#   short_term_buffer_size           500
#   wait_for_full_short_term         True (no updates after a reset until the short term buffer is full)
#   tf_lambda (SUFT weight)          0.1
#   epsilon_train                    0.05
#   sampling_fraction (short term)   0.2
#   games                            CrazyClimber Krull Assault RoadRunner Breakout KungFuMaster UpNDown Jamesbond
#                                    Freeway DemonAttack Gopher Pong Boxing Hero BattleZone
#   runs                             0 1 2 3, in pairs (0 1) and (2 3)
#   length                           Atari 20K: DataEfficientAtariRunner.stop_after_steps = 20000 stops the run after
#                                    iteration 1 (2 iterations of 10,000 steps, each followed by the 100-episode
#                                    evaluation). Runner.num_iterations stays 10, and every
#                                    other setting is that of the Atari 100K configs.
# Each job runs 2 runs of the same game at the same time on its one GPU, each with half of the job's CPUs (12) and
# half of GPU_MEM_GB (40GB) of GPU memory. JAX would otherwise preallocate 75% of the GPU per process, so the second
# run would run out of memory. --mem (32G) is the host RAM of the whole job, shared by both runs.
# RR 0.5 is set with gin bindings (replay_ratio 16, batches_to_group 1, reset_every 80000), which override
# bbf/configs/BBF.gin (see slurm_run/bbf_replay_ratio_change.txt). reset_every keeps 40,000 gradient steps between
# resets, so there is no reset within the 20K steps.
# wait_for_full_short_term needs reset_every (80000) > short_term_buffer_size (500).
# For scale: at RR 8, a 30K job (2 runs) took about 3.5 hours.
# Sticky actions come from bbf/configs/BBF.gin (atari_lib.create_atari_environment.sticky_actions). When they are
# off, the run name gets _nosticky (before _run<N>); with sticky actions on (as in every run before Dec 22, 2026)
# the name is unchanged, so the two never share a log / results directory.
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
# Fixed: replay_scheme = 'short_long', target_action_selection = True (also the BBF.gin value). Everything else
# (replay capacity, n-step / gamma annealing, ...) comes from bbf/configs/BBF.gin
#
# Usage:
#   sbatch bbf_suft_short500_rr0.5_15games_20k.sh                       submit all 30 jobs (60 runs)
#   sbatch --array=0-29%4 bbf_suft_short500_rr0.5_15games_20k.sh        at most 4 jobs at a time
#   sbatch --array=17 bbf_suft_short500_rr0.5_15games_20k.sh            rerun one job (both of its runs)
#   sbatch --partition=L40s-4h bbf_suft_short500_rr0.5_15games_20k.sh   on another partition
#   bash bbf_suft_short500_rr0.5_15games_20k.sh --list                  print the job table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_suft_short500_rr0.5_15games_20k.sh

SHORT_SIZE=500
WAIT_FULL=True
TF_LAMBDA=0.1
EPSILON=0.05
SAMPLING_FRACTION=0.2
GAMES=(CrazyClimber Krull Assault RoadRunner Breakout KungFuMaster UpNDown Jamesbond
       Freeway DemonAttack Gopher Pong Boxing Hero BattleZone)
RUNS=(0 1 2 3)
# The run stops after this many training steps (a multiple of Runner.training_steps, 10,000 in BBF.gin)
STOP_AFTER_STEPS=20000

# RR 0.5: gin replay_ratio = RR * batch_size (32), batches_to_group = max(RR, 1), reset_every = 40_000 / RR
GIN_REPLAY_RATIO=16
BATCHES_TO_GROUP=1
RESET_EVERY=80000

RUNS_PER_JOB=2
# GPU memory for the whole job in GB, split evenly between its runs
GPU_MEM_GB=40

N_GAME=${#GAMES[@]}
N_RUN=${#RUNS[@]}
if (( N_RUN % RUNS_PER_JOB != 0 )); then
  echo "The number of runs (${N_RUN}) must be a multiple of RUNS_PER_JOB (${RUNS_PER_JOB})" >&2
  exit 1
fi
N_RUN_GROUP=$(( N_RUN / RUNS_PER_JOB ))
N_TASKS=$(( N_GAME * N_RUN_GROUP ))

# Sets GAME and JOB_RUNS (the RUNS_PER_JOB run numbers of the job) for job index $1 (the run pair varies fastest)
decode_task() {
  local i=$1
  local group=$(( i % N_RUN_GROUP )); i=$(( i / N_RUN_GROUP ))
  GAME=${GAMES[$i]}
  JOB_RUNS=("${RUNS[@]:$(( group * RUNS_PER_JOB )):$RUNS_PER_JOB}")
}

if [ "$1" = "--list" ]; then
  echo "$N_TASKS jobs of $RUNS_PER_JOB runs (#SBATCH --array must be 0-$(( N_TASKS - 1 ))):" \
       "short $SHORT_SIZE, wait_full $WAIT_FULL, tf_lambda $TF_LAMBDA, epsilon_train $EPSILON, frac $SAMPLING_FRACTION," \
       "gin replay_ratio $GIN_REPLAY_RATIO, stop after $STOP_AFTER_STEPS steps"
  printf "%5s  %-15s %s\n" job game runs
  for (( t = 0; t < N_TASKS; t++ )); do
    decode_task $t
    printf "%5d  %-15s %s\n" $t "$GAME" "${JOB_RUNS[*]}"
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
BATCH_SIZE=$(gin_value 'BBFAgent\.batch_size')
if [ -z "$BATCH_SIZE" ]; then
  echo "Could not read BBFAgent.batch_size from the gin configs" >&2
  exit 1
fi
RR=$(awk -v r="$GIN_REPLAY_RATIO" -v b="$BATCH_SIZE" 'BEGIN { print r / b }')
TRAINING_STEPS=$(gin_value 'Runner\.training_steps')
if [ -z "$TRAINING_STEPS" ]; then
  echo "Could not read Runner.training_steps from the gin configs" >&2
  exit 1
fi
if (( STOP_AFTER_STEPS % TRAINING_STEPS != 0 )); then
  echo "STOP_AFTER_STEPS ($STOP_AFTER_STEPS) must be a multiple of Runner.training_steps ($TRAINING_STEPS)" >&2
  exit 1
fi
# Run length for the name: 20k for 20,000 steps
STEPS_K=$(( STOP_AFTER_STEPS / 1000 ))k

# Sticky actions (True / False) from the gin configs (the game config wins over BBF.gin), _nosticky in the run name
# when they are off
STICKY=$(sed -n 's/^atari_lib\.create_atari_environment\.sticky_actions *= *\(True\|False\).*/\1/p' \
         bbf/configs/BBF.gin "$GIN_FILE" | tail -1)
case "$STICKY" in
  True)  STICKY_TAG= ;;
  False) STICKY_TAG=_nosticky ;;
  *) echo "Could not read atari_lib.create_atari_environment.sticky_actions from the gin configs" >&2; exit 1 ;;
esac

BUFFER=bbf.replay_memory.subsequence_replay_buffer.ShortLongTermJaxSubsequenceParallelEnvReplayBuffer
# String values in double quotes: bbf/train.py strips single quotes from the bindings
GIN_BINDINGS=(
  "--gin_bindings=BBFAgent.replay_ratio = $GIN_REPLAY_RATIO"
  "--gin_bindings=BBFAgent.batches_to_group = $BATCHES_TO_GROUP"
  "--gin_bindings=BBFAgent.reset_every = $RESET_EVERY"
  "--gin_bindings=BBFAgent.replay_scheme = \"short_long\""
  "--gin_bindings=BBFAgent.target_action_selection = True"
  "--gin_bindings=BBFAgent.tf_lambda = $TF_LAMBDA"
  "--gin_bindings=BBFAgent.wait_for_full_short_term = $WAIT_FULL"
  "--gin_bindings=JaxDQNAgent.epsilon_train = $EPSILON"
  "--gin_bindings=$BUFFER.sampling_fraction = $SAMPLING_FRACTION"
  "--gin_bindings=$BUFFER.short_term_buffer_size = $SHORT_SIZE"
  "--gin_bindings=DataEfficientAtariRunner.stop_after_steps = $STOP_AFTER_STEPS"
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
     "sampling_fraction $SAMPLING_FRACTION, short_term_buffer_size $SHORT_SIZE, wait_for_full_short_term $WAIT_FULL," \
     "sticky_actions $STICKY, stop after $STOP_AFTER_STEPS steps;" \
     "per run: GPU memory fraction $MEM_FRACTION of ${GPU_TOTAL_MIB} MiB, $CPUS_PER_RUN CPUs"

# Starts the runs in the background, then waits for all of them. The job fails if any run fails
PIDS=()
for RUN_NUMBER in "${JOB_RUNS[@]}"; do
  RUN_NAME=suft_bbf_rr${RR}_tas_short${SHORT_SIZE}_frac${SAMPLING_FRACTION}_eps${EPSILON}_tf_lambda${TF_LAMBDA}_wait_full${WAIT_FULL}${STICKY_TAG}_run${RUN_NUMBER}_${GAME}_${STEPS_K}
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
