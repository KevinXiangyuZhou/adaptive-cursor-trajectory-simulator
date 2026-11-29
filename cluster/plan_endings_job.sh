#!/bin/bash
#SBATCH --account=soney0
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1500M
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=xiangyz@umich.edu

# Why each motor plan ends, for one mpcc run (R1 ablation): every
# participant's fitted persona is re-simulated on all steering trials with
# the same loop and seeds as the cycle statistics (noise on, 3 runs) and the
# simulator's replan log is kept (paper/quantify_plan_endings.py). Outputs in
# $RUN_DIR/plan_endings/: plan_events.csv, plan_endings_by_width.csv,
# plan_endings_stats.txt. One core per participant. Never sbatch directly:
# use submit_plan_endings.sh. Exports: RUN_DIR / KIND / SEED /
# PARTICIPANTS_FILE / VENV_DIR.

set -euo pipefail
: "${RUN_DIR:?set by submit_plan_endings.sh}" "${KIND:?}" "${SEED:?}"
cd "$RUN_DIR/code"
module load python3.11-anaconda/2024.02 2>/dev/null || true
source "${VENV_DIR:-$RUN_DIR/code/venv}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR="$RUN_DIR/tmp/job_${SLURM_JOB_ID:-local}_plans"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT

OUT="$RUN_DIR/plan_endings"
PARTICIPANTS_FILE="${PARTICIPANTS_FILE:-participants_10p.txt}"
LETTERS=$(tr '\n' ' ' < "$PARTICIPANTS_FILE")
mkdir -p "$OUT"
if [ "$KIND" = "pooled8" ]; then
    CFG_ARG=(--config "$RUN_DIR/fit/stages/pooled8/pooled8_anchor_config_s${SEED}.json")
    [ -f "${CFG_ARG[1]}" ] || { echo "missing pooled persona ${CFG_ARG[1]}"; exit 1; }
else
    CFG_ARG=(--config-dir "$RUN_DIR/fit/stages/base")
    ls "$RUN_DIR/fit/stages/base/"*_anchor_config_s"${SEED}".json >/dev/null 2>&1 || { echo "no fitted personas in $RUN_DIR/fit/stages/base"; exit 1; }
fi

echo "[$(date)] plan endings ${CFG_ARG[*]} letters [$LETTERS] -> $OUT"
# shellcheck disable=SC2086
python -u paper/quantify_plan_endings.py --stage model "${CFG_ARG[@]}" --out-dir "$OUT" --seed "$SEED" \
    --letters $LETTERS --workers "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$OUT/model_stage.log"
python -u paper/quantify_plan_endings.py --stage stats --out-dir "$OUT" 2>&1 | tee "$OUT/plan_endings_stats.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/DONE"
echo "[$(date)] done"
