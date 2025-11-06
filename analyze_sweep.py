# analyze_sweep.py
import pandas as pd
import numpy as np

agg = pd.read_csv("sweep_aggregated.csv")

# Quick function to show top candidates by avg_wait_time_mean under budget and stable
BUDGET = 500

def analyze_mode(mode_bool):
    mode_df = agg[agg["enable_events"] == mode_bool].copy()
    # compute rho (traffic intensity) approximate: lambda/(c*mu)
    # arrival_rate, service_rate are per hour in original config
    mode_df["rho"] = mode_df["arrival_rate"] / (mode_df["num_pharmacists"] * mode_df["service_rate"])
    mode_df["unstable"] = mode_df["rho"] >= 1.0
    # filter feasible
    feasible = mode_df[(mode_df["total_cost_mean"] <= BUDGET) & (~mode_df["unstable"])]
    if feasible.empty:
        print(f"No feasible configs for mode={mode_bool}")
        return pd.DataFrame()
    top5 = feasible.sort_values("avg_wait_time_mean").head(5)
    print(f"\nTop 5 configs (mode={mode_bool}):")
    print(top5[["num_pharmacists","arrival_rate","service_rate","avg_wait_time_mean","avg_wait_time_ci95","total_cost_mean","utilization_mean","rho"]])
    outname = f"top5_mode_{int(mode_bool)}.csv"
    top5.to_csv(outname, index=False)
    print(f"Saved {outname}")
    return top5

top_with = analyze_mode(True)
top_without = analyze_mode(False)
