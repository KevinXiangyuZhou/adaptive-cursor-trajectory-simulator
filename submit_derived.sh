#!/bin/bash
# Evaluate an existing mpcc run's FITTED personas with config overrides and no
# refit (R1 robustness checks: deviation trigger off, budget set from gaze).
#
#   submit_derived.sh <SRC_RUN_DIR> --preset NAME [--dry-run]
#   submit_derived.sh <SRC_RUN_DIR> --tag TAG [--set key=value ...]
#                     [--per-participant FILE.json] [--allow-new] [--code source|checkout]
#                     [--wall HH:MM:SS] [--no-cycles] [--no-plan-endings] [--dry-run]
#
# Presets (the tag defaults to the preset name):
#   notrigger                          deviation trigger off (replan_deviation_frac=0)
#   gazebudget                         budget D0 set from each participant's gaze
#                                      (eval/eval-anchor-drive/gaze_budget_10p.json)
#   norefit_fixed_lookahead            the full model's persona with the budget
#                                      switched to a constant lookahead = the
#                                      participant's mean gaze lead (no speed
#                                      floor, free space looks at the target);
#                                      nothing refitted
#   norefit_fixed_lookahead_notrigger  the same with the deviation trigger off
#   norefit_no_pace_law                the full model's persona with the pace law
#                                      switched off: the corridor catch-up time
#                                      falls back to the base time T0
#                                      (catchup_mode=constant); nothing refitted
# The norefit_* presets apply to a FULL-model run and use this checkout's
# simulator (--code checkout), which has the ablation switches and reproduces
# the 22c349c model exactly when they are off.
#
# --set key=value       override applied to every participant's persona; the
#                       key may be dotted (budget.D0=1.2), the value is JSON
#                       (replan_deviation_frac=0)
# --per-participant F   JSON {"p01": {"budget.D0": 1.23}, ...}: overrides per
#                       participant letter (applied after --set)
# --allow-new           let overrides add settings the persona does not carry
#                       (default: an override must replace an existing one)
# --code source|checkout  simulator: the source run's snapshot (default) or a
#                       fresh snapshot of this checkout (git archive HEAD)
#
# Creates <SRC_RUN_DIR>--TAG next to the source: a copy of the source's code
# snapshot (its own simulator), the source's fitted personas with the
# overrides under fit/stages/<stage>/, and a RUN_INFO.json that records
# "derived_from" and the overrides. Then it submits, on the new run, the eval
# array + aggregate (resubmit_eval.sh --no-gaze-lead), the cycle statistics
# (submit_cycles.sh) and the plan-ending statistics (submit_plan_endings.sh).
# The source run is not modified. Run from the repo root on the login node.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
USAGE="usage: submit_derived.sh <SRC_RUN_DIR> (--preset NAME | --tag TAG [--set key=value ...] [--per-participant FILE.json] [--allow-new] [--code source|checkout]) [--wall HH:MM:SS] [--no-cycles] [--no-plan-endings] [--dry-run]"
SRC="${1:?$USAGE}"; shift
TAG=""; SETS=(); PER=""; WALL=""; CYCLES=1; PLANS=1; DRY=0; PRESET=""; ALLOW_NEW=0; CODE_FROM=source
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG="$2"; shift 2;;
        --preset) PRESET="$2"; shift 2;;
        --allow-new) ALLOW_NEW=1; shift;;
        --code) CODE_FROM="$2"; shift 2;;
        --set) SETS+=("$2"); shift 2;;
        --per-participant) PER="$2"; shift 2;;
        --wall) WALL="$2"; shift 2;;
        --no-cycles) CYCLES=0; shift;;
        --no-plan-endings) PLANS=0; shift;;
        --dry-run) DRY=1; shift;;
        *) echo "unknown option $1"; echo "$USAGE"; exit 2;;
    esac
done
FIXED_LEAD_SETS=(horizon_mode=fixed_lead fixed_lead_speed_floor=false fixed_lead_free_space=target)
case "$PRESET" in
    "") ;;
    notrigger) SETS+=(replan_deviation_frac=0);;
    gazebudget) PER="eval/eval-anchor-drive/gaze_budget_10p.json";;
    norefit_fixed_lookahead)
        SETS+=("${FIXED_LEAD_SETS[@]}"); PER="eval/eval-anchor-drive/human_gaze_lead_overrides_10p.json"; ALLOW_NEW=1; CODE_FROM=checkout;;
    norefit_fixed_lookahead_notrigger)
        SETS+=("${FIXED_LEAD_SETS[@]}" replan_deviation_frac=0); PER="eval/eval-anchor-drive/human_gaze_lead_overrides_10p.json"; ALLOW_NEW=1; CODE_FROM=checkout;;
    norefit_no_pace_law) SETS+=(catchup_mode=constant); ALLOW_NEW=1; CODE_FROM=checkout;;
    *) echo "unknown preset $PRESET (notrigger, gazebudget, norefit_fixed_lookahead, norefit_fixed_lookahead_notrigger, norefit_no_pace_law)"; exit 2;;
esac
[ -n "$TAG" ] || TAG="$PRESET"
case "$CODE_FROM" in source|checkout) ;; *) echo "--code must be source or checkout"; exit 2;; esac
[ -d "$SRC" ] || { echo "no such run dir: $SRC  (is the path complete?)"; exit 2; }
SRC="$(cd "$SRC" && pwd)"
[ -f "$SRC/RUN_INFO.json" ] || { echo "not a run dir: $SRC"; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9_]+$ ]] || { echo "--preset or --tag is required (tag: letters, digits, underscore)"; exit 2; }
[ "${#SETS[@]}" -gt 0 ] || [ -n "$PER" ] || { echo "nothing to override: give --set and/or --per-participant"; exit 2; }
[ -z "$PER" ] || [ -f "$PER" ] || { echo "no such file: $PER"; exit 2; }
[ -z "$PER" ] || PER="$(cd "$(dirname "$PER")" && pwd)/$(basename "$PER")"
[ -d "$SRC/code" ] || { echo "missing snapshot $SRC/code"; exit 2; }
read -r MODEL KIND SEED VARIANT < <(python3 -c "
import json,sys; j=json.load(open(sys.argv[1]+'/RUN_INFO.json')); print(j['model'], j['kind'], j['seed'], j.get('variant','full'))" "$SRC")
case "$PRESET" in norefit_*) [ "$VARIANT" = full ] || { echo "preset $PRESET starts from a FULL-model run; $(basename "$SRC") is variant $VARIANT"; exit 2; };; esac
[ "$MODEL" = mpcc ] || { echo "$(basename "$SRC") is a $MODEL run: overrides are for the mpcc personas"; exit 2; }
STAGE=$([ "$KIND" = pooled8 ] && echo pooled8 || echo base)
ls "$SRC/fit/stages/$STAGE/"*_anchor_config_s"$SEED".json >/dev/null 2>&1 || { echo "no fitted personas under $SRC/fit/stages/$STAGE"; exit 2; }
NEW="$SRC--$TAG"
[ ! -e "$NEW" ] || { echo "$NEW already exists: choose another --tag or remove it"; exit 2; }
SHA=$(git rev-parse --short=7 HEAD)

# overrides: checked and applied by one helper (dry run: check and print only)
apply() {   # $1 = write (1) or check only (0)
python3 - "$SRC" "$NEW" "$STAGE" "$SEED" "$PER" "$TAG" "$SHA" "$1" "$ALLOW_NEW" "$CODE_FROM" "$PRESET" "${SETS[@]+"${SETS[@]}"}" <<'PY'
import json, sys, glob, os, datetime
src, new, stage, seed, per, tag, sha, write, allow_new, code_from, preset = sys.argv[1:12]
sets = sys.argv[12:]
def parse(kv):
    k, _, v = kv.partition("=")
    if not k or not _:
        sys.exit(f"--set needs key=value, got {kv!r}")
    try:
        v = json.loads(v)
    except ValueError:
        pass                      # plain string
    return k, v
glob_over = dict(parse(s) for s in sets)
per_over = json.load(open(per)) if per else {}
def put(cfg, key, val, who):
    node, parts = cfg, key.split(".")
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            sys.exit(f"{who}: no section {p!r} for override {key}")
        node = node[p]
    if parts[-1] not in node and allow_new != "1":
        sys.exit(f"{who}: persona has no key {key!r} (overrides must replace existing settings; --allow-new adds)")
    old, node[parts[-1]] = node.get(parts[-1], "(unset)"), val
    return old
files = sorted(glob.glob(f"{src}/fit/stages/{stage}/*_anchor_config_s{seed}.json"))
letters = [os.path.basename(f).split("_")[0] for f in files]
missing = [L for L in per_over if L not in letters]
if missing:
    sys.exit(f"--per-participant names {missing}, not among the run's personas {letters}")
if per_over and stage == "base":
    lacking = [L for L in letters if L not in per_over]
    if lacking:
        sys.exit(f"--per-participant has no entry for {lacking}")
for f, L in zip(files, letters):
    cfg = json.load(open(f))
    changed = []
    for k, v in list(glob_over.items()) + list(per_over.get(L, {}).items()):
        old = put(cfg, k, v, L)
        changed.append(f"{k}: {old} -> {v}")
    print(f"  {L}: " + "; ".join(changed))
    if write == "1":
        cfg.setdefault("_fit", {})["derived"] = {"from": os.path.basename(src), "tag": tag,
                                                  "overrides": dict(glob_over, **per_over.get(L, {}))}
        os.makedirs(f"{new}/fit/stages/{stage}", exist_ok=True)
        json.dump(cfg, open(f"{new}/fit/stages/{stage}/{os.path.basename(f)}", "w"), indent=2)
if write == "1":
    j = json.load(open(src + "/RUN_INFO.json"))
    for k in ("jobs", "eval_resubmits", "cycles_jobs", "plan_endings_jobs", "superseded_by"):
        j.pop(k, None)
    j.update(run_id=os.path.basename(new), derived_from=os.path.basename(src), derived_tag=tag,
             overrides=glob_over, per_participant_overrides=per_over, derived_by_commit=sha,
             derived_preset=preset or None, derived_code=code_from,
             submitted=datetime.datetime.now().isoformat(timespec="seconds"),
             cmdline="submit_derived.sh " + os.path.basename(src) + " --tag " + tag)
    json.dump(j, open(new + "/RUN_INFO.json", "w"), indent=2)
PY
}

echo "SOURCE  $(basename "$SRC")  ($KIND, seed $SEED)"
echo "NEW     $(basename "$NEW")"
echo "CODE    $([ "$CODE_FROM" = checkout ] && echo "this checkout ($SHA)" || echo "the source run's snapshot ($(cut -c1-7 "$SRC/COMMIT" 2>/dev/null))")"
echo "OVERRIDES"
if [ "$DRY" = 1 ]; then
    apply 0
    echo "JOBS    eval array + aggregate$([ "$CYCLES" = 1 ] && echo ', cycle statistics')$([ "$PLANS" = 1 ] && echo ', plan endings')"
    echo "(dry run: nothing created or submitted)"; exit 0
fi

mkdir -p "$NEW"/{code,fit,personas,eval,gaze-lead,logs,tmp}
if [ "$CODE_FROM" = checkout ]; then
    git archive HEAD | tar -x -C "$NEW/code" --exclude=human_data
    git rev-parse HEAD > "$NEW/COMMIT"
    # pace-law artifacts the source trained into its own snapshot (--gam-holdout runs)
    for f in "$SRC"/code/hcs_package/src/hcs_package/models/gam_traversal_*_train*.pkl; do
        if [ -f "$f" ]; then cp -n "$f" "$NEW/code/hcs_package/src/hcs_package/models/"; fi
    done
else
    rsync -a --exclude '__pycache__' --exclude '/human_data' "$SRC/code/" "$NEW/code/"
    cp "$SRC/COMMIT" "$NEW/COMMIT" 2>/dev/null || true
fi
ln -s "$REPO_ROOT/human_data" "$NEW/code/human_data"
rm -rf "$NEW/code/eval/eval-anchor-drive/results"; ln -s "$NEW/fit" "$NEW/code/eval/eval-anchor-drive/results"
apply 1

./resubmit_eval.sh "$NEW" --no-gaze-lead ${WALL:+--wall "$WALL"}
[ "$CYCLES" = 1 ] && ./submit_cycles.sh "$NEW"
[ "$PLANS" = 1 ] && ./submit_plan_endings.sh "$NEW"
echo "derived run submitted: $NEW"
