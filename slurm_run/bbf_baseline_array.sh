#!/bin/bash
#SBATCH --job-name=bbf_base
#SBATCH --partition=shaham-L40-fast
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --array=0-103
#SBATCH --mail-type=END
#SBATCH --mail-user=fiskust@biu.ac.il

# BBF baseline on the 26 Atari 100k games x runs 0-3 as one job array (104 tasks)
# Each task runs bbf_baseline.sh <Game> <run_number>, so the run name, log and results directory are the same as
# for a single sbatch bbf_baseline.sh run: results/baseline_bbf_rr<RR>_eps<epsilon_train>_run<N>_<Game>_100k
# All hyperparameters come from bbf/configs/BBF.gin
# One email when the whole array has finished: --mail-type=END on a job array sends a single
# email for the array, not one per task (adding ARRAY_TASKS to --mail-type would make it per task)
#
# Usage:
#   sbatch bbf_baseline_array.sh                       submit all 104 tasks
#   sbatch --array=0-103%4 bbf_baseline_array.sh       at most 4 tasks at a time
#   sbatch --array=17 bbf_baseline_array.sh            rerun one task
#   bash bbf_baseline_array.sh --list                  print the task table without submitting
# The repo on the server is BBF_DIR (default below), e.g. BBF_DIR=/path/to/suft2 sbatch bbf_baseline_array.sh

GAMES=(Alien Amidar Assault Asterix BankHeist BattleZone Boxing Breakout ChopperCommand CrazyClimber
       DemonAttack Freeway Frostbite Gopher Hero Jamesbond Kangaroo Krull KungFuMaster
       MsPacman Pong PrivateEye Qbert RoadRunner Seaquest UpNDown)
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
  echo "$N_TASKS tasks (#SBATCH --array must be 0-$(( N_TASKS - 1 ))):"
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

# The repo on this server (the job runs from a copy of this script in the Slurm spool directory,
# so bbf_baseline.sh is found through BBF_DIR, not through the script's own location)
BBF_DIR=${BBF_DIR:-/home/dsi/fiskustal/talfiskus/suft2/suft2}

echo "Task $SLURM_ARRAY_TASK_ID/$N_TASKS: $GAME run $RUN_NUMBER"
exec bash "$BBF_DIR/slurm_run/bbf_baseline.sh" "$GAME" "$RUN_NUMBER"
