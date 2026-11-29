"""Why each motor plan ends (R1 ablation: adaptive lookahead vs fixed horizon).

Every participant's fitted persona is re-simulated on all steering trials
with the SAME loop, seeds and simulator state as the cycle statistics
(quantify_gaze_cycles._model_letter: noise on, 3 runs, seeded from
(seed, participant, trial, run)), so the simulated movements are the ones
behind cycles_model.csv. Here the simulator's own replan log is kept: one row
per plan with the trigger that started it, the trigger that ended it
("arrival+latency" | "deviation" | "exhausted" | "end" for the last plan of a
run), the planned lookahead and how long the plan was executed.

Outputs in --out-dir:
  plan_events.csv            one row per plan
  plan_endings_by_width.csv  per participant x width: share of plans ended by
                             each trigger, median executed time, median lead
  plan_endings_stats.txt     across-participant mean +- SD by width (printed)

Plans that are the last of a run, or whose anchor is the path end, are left
out of the shares: they are ended by the task, not by a trigger.

  python paper/quantify_plan_endings.py --config-dir <RUN>/fit/stages/base \
      --out-dir <RUN>/plan_endings [--letters p01 ...] [--workers 8]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantify_gaze_cycles as q                    # noqa: E402

ENDINGS = ["arrival+latency", "deviation", "exhausted"]


def _simulate(sim, task_config):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(task_config, tf)
        task_file = tf.name
    traj, ref_path = sim.generate_trajectory_with_waypoints(
        task_file=task_file, target_radius=task_config["target_radius"],
        max_steps=task_config.get("max_steps", q.mg.MAX_STEPS),
        return_reference_path=True)
    events = sorted(sim.last_diagnostics["replan_events"], key=lambda e: e["step"])
    return events, len(traj), float(ref_path.total_length)


def _letter(args):
    """Plan rows of one participant's persona: same trial order, seeding and
    simulator state as quantify_gaze_cycles._model_letter."""
    L, seed, n_runs, config_dir, config_file, only = args
    rows = []
    hum = pd.read_csv(q.DATA_DIR / f"{L}_steering_lead.csv")
    trials = (hum.groupby("trial_id").first().reset_index()
                 [["trial_id", "type_label", "width_mm"]])
    rounds_by_tid, t2c, t2b = q.fsm.load_participant(L)
    sim = q.make_sim(Path(config_file) if config_file
                     else Path(config_dir) / f"{L}_anchor_config_s42.json")
    for _, tr in trials.iterrows():
        tid, lab, w = int(tr["trial_id"]), tr["type_label"], float(tr["width_mm"])
        if only and tid not in only:
            continue
        if t2b.get(tid) != "steering" or t2c.get(tid) is None:
            continue
        built = q.mg.build_task(tid, "steering", t2c[tid], rounds_by_tid.get(tid, []))
        if built is None:
            continue
        tc, _cl = built
        n0 = len(rows)
        for run in range(n_runs):
            np.random.seed((seed * 1000003 + int(L[1:]) * 10007
                            + tid * 101 + run) % (2 ** 32))
            events, n_traj, total = _simulate(sim, tc)
            for k, e in enumerate(events):
                nxt = events[k + 1] if k + 1 < len(events) else None
                anchor = min(float(e["anchor"]), total)
                lead = anchor - float(e["theta"])
                exec_steps = (int(nxt["step"]) if nxt else n_traj) - int(e["step"])
                rows.append(dict(
                    participant=L, type_label=lab, trial_id=tid, width_mm=w, round=run + 1,
                    k=k, step=int(e["step"]), theta=float(e["theta"]), anchor=anchor,
                    lead_m=lead, plan_steps=int(e["n_steps"]), started_by=e["trigger"],
                    ended_by=(nxt["trigger"] if nxt else "end"),
                    exec_s=exec_steps * q.mg.DT,
                    progress=((float(nxt["theta"]) - float(e["theta"])) / lead
                              if nxt and lead > 1e-9 else np.nan),
                    at_path_end=bool(float(e["anchor"]) >= total - 1e-9)))
        print(f"  [{L}] t{tid} {lab} W{w:g}: {len(rows) - n0} plans", flush=True)
    return rows


def stage_model(out, letters, seed, n_runs, workers, config_dir, config_file, only):
    jobs = [(L, seed, n_runs, config_dir, config_file, only) for L in letters]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        with multiprocessing.Pool(processes=min(workers, len(jobs))) as pool:
            parts = pool.map(_letter, jobs, chunksize=1)
    else:
        parts = [_letter(j) for j in jobs]
    d = pd.DataFrame([r for part in parts for r in part])
    d.to_csv(out / "plan_events.csv", index=False, float_format="%.6f")
    print(f"model: {len(d)} plans in {d.groupby(['participant', 'trial_id', 'round']).ngroups} runs")


def by_participant_width(d):
    """Per participant x width over trigger-ended plans (see module docstring)."""
    e = d[(d["ended_by"] != "end") & (~d["at_path_end"])]
    g = e.groupby(["participant", "width_mm"])
    out = g.agg(n_plans=("k", "size"), lead_mm=("lead_m", lambda x: x.median() * 1000),
                exec_s=("exec_s", "median"))
    for name in ENDINGS:
        out[f"pct_{name.split('+')[0]}"] = g["ended_by"].apply(lambda x, n=name: (x == n).mean() * 100)
    return out.reset_index()


def stage_stats(out):
    d = pd.read_csv(out / "plan_events.csv")
    per = by_participant_width(d)
    per.to_csv(out / "plan_endings_by_width.csv", index=False, float_format="%.4f")
    cols = ["lead_mm", "exec_s", "pct_arrival", "pct_deviation", "pct_exhausted", "n_plans"]
    print(f"\n== how plans end, by corridor width (mean +- SD over {per['participant'].nunique()} "
          f"participants; trigger-ended plans only) ==")
    m, s = per.groupby("width_mm")[cols].mean(), per.groupby("width_mm")[cols].std(ddof=0)
    for w in m.index:
        print(f"  W={w:g} mm: lead {m.loc[w, 'lead_mm']:.1f} +- {s.loc[w, 'lead_mm']:.1f} mm; "
              f"executed {m.loc[w, 'exec_s']:.2f} +- {s.loc[w, 'exec_s']:.2f} s; ended by "
              f"arrival {m.loc[w, 'pct_arrival']:.1f} +- {s.loc[w, 'pct_arrival']:.1f}%, "
              f"deviation {m.loc[w, 'pct_deviation']:.1f} +- {s.loc[w, 'pct_deviation']:.1f}%, "
              f"exhausted {m.loc[w, 'pct_exhausted']:.1f} +- {s.loc[w, 'pct_exhausted']:.1f}% "
              f"({m.loc[w, 'n_plans']:.0f} plans per participant)")
    print("\n== deviation-ended plans (%) per participant ==")
    print(per.pivot(index="participant", columns="width_mm", values="pct_deviation").round(1).to_string())
    runs = d.groupby(["participant", "trial_id", "round"]).ngroups
    print(f"\n(plans {len(d)}; runs {runs}; last-of-run or path-end plans left out: "
          f"{int(((d['ended_by'] == 'end') | d['at_path_end']).sum())})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "model", "stats"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--config-dir", default=None, help="a run's fit/stages/base")
    ap.add_argument("--config", default=None, help="ONE persona for every participant (pooled fit)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--letters", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--trials", nargs="+", type=int, default=None,
                    help="quick check on a subset of trial ids (the replan-latency stream then "
                         "differs from a full run, so do not mix with full outputs)")
    a = ap.parse_args()
    if not (a.config or a.config_dir) and a.stage != "stats":
        ap.error("give --config-dir or --config")
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    letters = list(a.letters) if a.letters else list(q.LETTERS)
    if a.stage in ("all", "model"):
        stage_model(out, letters, a.seed, a.runs, a.workers,
                    (str(Path(a.config_dir).resolve()) if a.config_dir else None),
                    (str(Path(a.config).resolve()) if a.config else None),
                    (set(a.trials) if a.trials else None))
    if a.stage in ("all", "stats"):
        stage_stats(out)


if __name__ == "__main__":
    main()
