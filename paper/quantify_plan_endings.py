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
  run_summary.csv            one row per simulated run: duration, number of
                             plans, and how far the cursor strayed from the
                             corridor (share of samples farther than W/2 from
                             the centerline, largest excess in mm). At the
                             outer side of a corner a point can be farther
                             than W/2 from the centerline and still inside,
                             so read corner corridors with that in mind.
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


def _dist_to_polyline(pts, line):
    """Distance of each point (n x 2) to the polyline (m x 2)."""
    a, b = line[:-1], line[1:]
    ab = b - a
    den = np.maximum((ab ** 2).sum(axis=1), 1e-18)
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        t = np.clip(((p - a) * ab).sum(axis=1) / den, 0.0, 1.0)
        out[i] = np.sqrt((((a + t[:, None] * ab) - p) ** 2).sum(axis=1).min())
    return out


def _simulate(sim, task_config):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(task_config, tf)
        task_file = tf.name
    traj, ref_path = sim.generate_trajectory_with_waypoints(
        task_file=task_file, target_radius=task_config["target_radius"],
        max_steps=task_config.get("max_steps", q.mg.MAX_STEPS),
        return_reference_path=True)
    events = sorted(sim.last_diagnostics["replan_events"], key=lambda e: e["step"])
    pts = np.array([[x * q.mg.SCALE, y * q.mg.SCALE] for x, y, _ in traj], dtype=float).reshape(-1, 2)
    return events, pts, float(ref_path.total_length)


def _letter(args):
    """Plan rows of one participant's persona: same trial order, seeding and
    simulator state as quantify_gaze_cycles._model_letter."""
    L, seed, n_runs, config_dir, config_file, only = args
    rows, runs = [], []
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
        tc, cl = built
        cl = np.asarray(cl, dtype=float).reshape(-1, 2)
        n0 = len(rows)
        for run in range(n_runs):
            np.random.seed((seed * 1000003 + int(L[1:]) * 10007
                            + tid * 101 + run) % (2 ** 32))
            events, pts, total = _simulate(sim, tc)
            n_traj = len(pts)
            if n_traj:
                dist = _dist_to_polyline(pts, cl)
                half = 0.5 * w / 1000.0
                runs.append(dict(
                    participant=L, type_label=lab, trial_id=tid, width_mm=w, round=run + 1,
                    duration_s=n_traj * q.mg.DT, n_plans=len(events),
                    n_deviation=sum(e["trigger"] == "deviation" for e in events),
                    frac_outside=float((dist > half).mean()),
                    max_excess_mm=float(max(dist.max() - half, 0.0) * 1000),
                    max_dist_over_halfwidth=float(dist.max() / half)))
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
    return rows, runs


def stage_model(out, letters, seed, n_runs, workers, config_dir, config_file, only):
    jobs = [(L, seed, n_runs, config_dir, config_file, only) for L in letters]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        with multiprocessing.Pool(processes=min(workers, len(jobs))) as pool:
            parts = pool.map(_letter, jobs, chunksize=1)
    else:
        parts = [_letter(j) for j in jobs]
    d = pd.DataFrame([r for part in parts for r in part[0]])
    d.to_csv(out / "plan_events.csv", index=False, float_format="%.6f")
    pd.DataFrame([r for part in parts for r in part[1]]).to_csv(
        out / "run_summary.csv", index=False, float_format="%.6f")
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
    if (out / "run_summary.csv").exists():
        rs = pd.read_csv(out / "run_summary.csv")
        rs["any_outside"] = rs["frac_outside"] > 0
        pr = rs.groupby(["participant", "width_mm"]).agg(
            pct_runs_outside=("any_outside", lambda x: x.mean() * 100),
            pct_time_outside=("frac_outside", lambda x: x.mean() * 100),
            max_excess_mm=("max_excess_mm", "mean"), duration_s=("duration_s", "mean")).reset_index()
        pr.to_csv(out / "corridor_excursions_by_width.csv", index=False, float_format="%.4f")
        print("\n== leaving the corridor (cursor farther than W/2 from the centerline), by width "
              "(mean +- SD over participants) ==")
        m2 = pr.groupby("width_mm")[["pct_runs_outside", "pct_time_outside", "max_excess_mm", "duration_s"]]
        mm, ss = m2.mean(), m2.std(ddof=0)
        for w in mm.index:
            print(f"  W={w:g} mm: runs with any excursion {mm.loc[w, 'pct_runs_outside']:.1f} +- "
                  f"{ss.loc[w, 'pct_runs_outside']:.1f}%; time outside {mm.loc[w, 'pct_time_outside']:.2f} +- "
                  f"{ss.loc[w, 'pct_time_outside']:.2f}%; largest excess {mm.loc[w, 'max_excess_mm']:.2f} +- "
                  f"{ss.loc[w, 'max_excess_mm']:.2f} mm; run duration {mm.loc[w, 'duration_s']:.2f} s")
        nc = rs[rs["type_label"] != "corner"]
        print("  without corner corridors, time outside by width (%): "
              + ", ".join(f"{w:g}: {v * 100:.2f}" for w, v in nc.groupby("width_mm")["frac_outside"].mean().items()))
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
