#!/bin/bash
# Plan-ending statistics (cluster/plan_endings_job.sh) for an EXISTING mpcc
# run whose fit completed: why each motor plan ends (arrival, deviation
# trigger, exhaustion), by corridor width.
#
#   submit_plan_endings.sh <RUN_DIR> [--wall HH:MM:SS] [--dry-run]
#
# The run keeps its own simulator and fitted personas (its code snapshot);
# only the analysis scripts (paper/quantify_plan_endings.py and the
# paper/quantify_gaze_cycles.py it imports) and the job script are copied in
# from THIS checkout. Outputs go to <RUN_DIR>/plan_endings/; the submission is
# recorded in RUN_INFO.json ("plan_endings_jobs"). Run from the repo root on
# the login node.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
RUN_DIR="${1:?usage: submit_plan_endings.sh <RUN_DIR> [--wall HH:MM:SS] [--dry-run]}"; shift
WALL=""; DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --wall) WALL="$2"; shift 2;;
        --dry-run) DRY=1; shift;;
        *) echo "unknown option $1"; exit 2;;
    esac
done
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
[ -f "$RUN_DIR/RUN_INFO.json" ] || { echo "not a run dir: $RUN_DIR"; exit 2; }
read -r MODEL KIND SEED PARTICIPANTS_FILE < <(python3 -c "
import json,sys; j=json.load(open(sys.argv[1]+'/RUN_INFO.json'))
print(j['model'], j['kind'], j['seed'], j.get('participants_file','participants_10p.txt'))" "$RUN_DIR")
[ "$MODEL" = mpcc ] || { echo "$(basename "$RUN_DIR") is a $MODEL run: the baseline has no gaze module, so no plan endings"; exit 2; }
CODE="$RUN_DIR/code"
[ -d "$CODE" ] || { echo "missing snapshot $CODE"; exit 2; }
STAGE=$([ "$KIND" = pooled8 ] && echo pooled8 || echo base)
ls "$RUN_DIR/fit/stages/$STAGE/"*_anchor_config_s"$SEED".json >/dev/null 2>&1 || { echo "no fitted personas under $RUN_DIR/fit/stages/$STAGE"; exit 2; }
VENV_DIR="$REPO_ROOT/venv"
SHA=$(git rev-parse --short=7 HEAD)
echo "RUN     $(basename "$RUN_DIR")  ($KIND, seed $SEED)"
echo "CODE    simulator: the run's snapshot ($(cat "$RUN_DIR/COMMIT" 2>/dev/null | cut -c1-7)); analysis scripts: $SHA"
echo "OUT     $RUN_DIR/plan_endings/"
[ "$DRY" = 1 ] && { echo "(dry run: nothing submitted)"; exit 0; }

mkdir -p "$RUN_DIR/plan_endings" "$RUN_DIR/logs" "$RUN_DIR/tmp" "$CODE/paper" "$CODE/cluster"
cp "$REPO_ROOT/paper/quantify_plan_endings.py" "$CODE/paper/quantify_plan_endings.py"
cp "$REPO_ROOT/paper/quantify_gaze_cycles.py" "$CODE/paper/quantify_gaze_cycles.py"
cp "$REPO_ROOT/cluster/plan_endings_job.sh" "$CODE/cluster/plan_endings_job.sh"
rm -rf "$CODE/human_data"; ln -s "$REPO_ROOT/human_data" "$CODE/human_data"
JOB=$(sbatch --parsable --job-name "plans-$(basename "$RUN_DIR")" ${WALL:+--time "$WALL"} \
    --output "$RUN_DIR/logs/plans_%j.out" --error "$RUN_DIR/logs/plans_%j.err" \
    --export="ALL,RUN_DIR=$RUN_DIR,KIND=$KIND,SEED=$SEED,PARTICIPANTS_FILE=$PARTICIPANTS_FILE,VENV_DIR=$VENV_DIR" \
    "$CODE/cluster/plan_endings_job.sh")
JOB="${JOB%%;*}"
python3 - "$RUN_DIR" "$SHA" "$JOB" <<'EOF2'
import json, sys, datetime
d, sha, job = sys.argv[1:]
p = d + "/RUN_INFO.json"; j = json.load(open(p))
j.setdefault("plan_endings_jobs", []).append({"when": datetime.datetime.now().isoformat(timespec="seconds"),
                                               "analysis_code_commit": sha, "job": job})
json.dump(j, open(p, "w"), indent=2)
EOF2
echo "submitted plan-endings job $JOB -> $RUN_DIR/plan_endings/"
