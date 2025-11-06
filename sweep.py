# sweep.py
# Sweep script: runs configs WITH and WITHOUT random events, R=100 replications per config.
import itertools
import math
import numpy as np
import pandas as pd
from scipy import stats
from simulation import PharmacySimulation

# -------------------------
# USER CONFIG
# -------------------------
R = 100  

num_pharmacists_list = [1, 2, 3, 4]
arrival_list = [8, 12, 16, 20, 24]
service_list = [4, 6, 8]

# Burst / break template (applied only when enable_events True)
burst_template = {"start_minute": 60, "duration_min": 120, "multiplier": 2.0}
break_template = {"break_minute": 240, "break_duration_min": 30, "num_pharmacists_on_break": 1}

# Costs / sim time
SIM_TIME_MIN = 480
BUDGET = 500
PHARM_COST = 100.0
WAIT_PENALTY = 0.5

# -------------------------
# Helper functions
# -------------------------
def run_one(cfg, seed):
    sim = PharmacySimulation(
        num_pharmacists=cfg["num_pharmacists"],
        arrival_rate_per_hour=cfg["arrival_rate"],
        service_rate_per_hour=cfg["service_rate"],
        sim_time_minutes=cfg.get("sim_time", SIM_TIME_MIN),
        budget=cfg.get("budget", BUDGET),
        pharmacist_cost_per_hour=cfg.get("pharmacist_cost", PHARM_COST),
        waiting_penalty_per_minute=cfg.get("waiting_penalty", WAIT_PENALTY),
        random_seed=seed,
        burst_config=cfg.get("burst_cfg"),
        break_config=cfg.get("break_cfg"),
    )
    res = sim.run(enable_random_events=cfg.get("enable_events", True))
    rec = {
        "num_pharmacists": cfg["num_pharmacists"],
        "arrival_rate": cfg["arrival_rate"],
        "service_rate": cfg["service_rate"],
        "enable_events": cfg.get("enable_events", True),
        "seed": seed,
        "customers_served": res["customers_served"],
        "avg_wait_time": res["avg_wait_time"],
        "median_wait_time": res["median_wait_time"],
        "max_wait_time": res["max_wait_time"],
        "avg_queue_length": res["avg_queue_length"],
        "utilization": res["utilization"],
        "total_cost": res["total_cost"],
        "satisfaction_score": res["satisfaction_score"]
    }
    return rec

def aggregate_results(df, group_cols, metric_cols):
    records = []
    grouped = df.groupby(group_cols)
    for name, grp in grouped:
        rec = {}
        if isinstance(name, tuple):
            for k, v in zip(group_cols, name):
                rec[k] = v
        else:
            rec[group_cols[0]] = name
        n = len(grp)
        rec["n"] = n
        for m in metric_cols:
            vals = grp[m].values
            mean = float(np.mean(vals)) if n > 0 else 0.0
            sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci95 = 0.0
            if n > 1:
                se = sd / math.sqrt(n)
                t = stats.t.ppf(0.975, n - 1)
                ci95 = t * se
            rec[f"{m}_mean"] = mean
            rec[f"{m}_sd"] = sd
            rec[f"{m}_ci95"] = ci95
        records.append(rec)
    return pd.DataFrame(records)

def pareto_front(df, x_col, y_col):
    pts = df[[x_col, y_col]].values
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if j == i: continue
            if (pts[j][0] <= pts[i][0] and pts[j][1] <= pts[i][1]) and (pts[j][0] < pts[i][0] or pts[j][1] < pts[i][1]):
                is_pareto[i] = False
                break
    return df[is_pareto]

# -------------------------
# Main
# -------------------------
def main():
    configs = []
    # include both modes: True (with events) and False (without events)
    for np_h, arr, srv, ev in itertools.product(num_pharmacists_list, arrival_list, service_list, [True, False]):
        cfg = {
            "num_pharmacists": np_h,
            "arrival_rate": arr,
            "service_rate": srv,
            "enable_events": ev,
            "sim_time": SIM_TIME_MIN,
            "budget": BUDGET,
            "pharmacist_cost": PHARM_COST,
            "waiting_penalty": WAIT_PENALTY,
            "burst_cfg": (burst_template if ev else None),
            "break_cfg": (break_template if ev else None),
        }
        configs.append(cfg)

    total = len(configs) * R
    print(f"Running {len(configs)} configs × {R} replications = {total} runs.")

    rows = []
    run_count = 0
    for cfg in configs:
        for seed in range(1, R + 1):
            run_count += 1
            if run_count % 200 == 0 or run_count == 1:
                print(f"Run {run_count}/{total} -> cfg pharmacists={cfg['num_pharmacists']} arr={cfg['arrival_rate']} srv={cfg['service_rate']} events={cfg['enable_events']} seed={seed}")
            rec = run_one(cfg, seed)
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv("sweep_raw.csv", index=False)
    print("Saved sweep_raw.csv")

    # Aggregate by parameters including enable_events
    group_cols = ["num_pharmacists", "arrival_rate", "service_rate", "enable_events"]
    metric_cols = ["avg_wait_time", "total_cost", "utilization", "customers_served"]
    agg = aggregate_results(df, group_cols, metric_cols)
    agg.to_csv("sweep_aggregated.csv", index=False)
    print("Saved sweep_aggregated.csv")

    # Split pareto for modes
    for mode in [True, False]:
        subset = agg[agg["enable_events"] == mode]
        if subset.empty:
            continue
        pf = pareto_front(subset, "avg_wait_time_mean", "total_cost_mean")
        filename = "pareto_with_events.csv" if mode else "pareto_without_events.csv"
        pf.to_csv(filename, index=False)
        print(f"Saved {filename}")

if __name__ == "__main__":
    main()
