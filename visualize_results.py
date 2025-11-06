import streamlit as st
import pandas as pd
import numpy as np
import os

st.set_page_config(page_title="Top-N — Sequential Filters with Rollback", layout="wide")

INPUT = "sweep_aggregated.csv"
if not os.path.exists(INPUT):
    st.error(f"{INPUT} not found. Run sweep.py first.")
    st.stop()

df_all = pd.read_csv(INPUT)

# derived metrics
if set(["arrival_rate","num_pharmacists","service_rate"]).issubset(df_all.columns):
    df_all["rho"] = df_all["arrival_rate"] / (df_all["num_pharmacists"] * df_all["service_rate"])
else:
    df_all["rho"] = np.nan

# normalize enable_events to boolean if needed
if "enable_events" in df_all.columns and df_all["enable_events"].dtype != bool:
    df_all["enable_events"] = df_all["enable_events"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False}).fillna(df_all["enable_events"])
    try:
        df_all["enable_events"] = df_all["enable_events"].astype(int).astype(bool)
    except Exception:
        pass

df_all["mode"] = np.where(df_all.get("enable_events", False), "With Events", "Without Events")

st.title("Top-N Configurations — Sequential Filters with Rollback")
st.markdown("Apply filters one-by-one. If a filter would leave **zero** candidates, it is rolled back and we stop.")

# Sidebar: filter order & parameters
st.sidebar.header("Filter order & parameters")

# Provide the list of available filters in default order
available_filters = [
    ("Stability (rho < 1)", "stability"),
    ("Cost (total_cost_mean <= budget)", "cost"),
    ("Utilization band (utilization_mean in [low,high])", "util_band"),
    ("Minimum service_rate (service_rate >= min_srv)", "min_service"),
    ("Max average wait (avg_wait_time_mean <= max_wait)", "max_wait")
]

filter_names = [label for label, key in available_filters]
order = st.sidebar.multiselect("Choose and order filters (top to bottom)", filter_names, default=filter_names[:3])

# mapping for convenience
label_to_key = {label: key for label, key in available_filters}

# parameters for filters
budget = st.sidebar.number_input("Budget ($) for Cost filter", min_value=0, value=500, step=50)
util_low = st.sidebar.slider("Utilization lower bound (%)", 0, 100, 60)
util_high = st.sidebar.slider("Utilization upper bound (%)", 0, 100, 80)
min_srv = st.sidebar.number_input("Minimum service_rate (for filter)", min_value=1, value=6)
max_wait = st.sidebar.number_input("Max avg wait (min) (for filter)", min_value=0.0, value=15.0, step=0.5)
top_n = st.sidebar.slider("Top N to display", 1, 20, 5)

st.sidebar.markdown("---")
st.sidebar.markdown("Note: Filters are applied in the order you select. If a filter would eliminate all candidates, it is rolled back and no further filters are applied.")

# Helper: apply single filter to df and return filtered df
def apply_filter(df, filter_key):
    if filter_key == "stability":
        return df[df["rho"] < 1.0]
    if filter_key == "cost":
        return df[df["total_cost_mean"] <= budget]
    if filter_key == "util_band":
        if "utilization_mean" not in df.columns:
            return df  # can't apply; return same DF
        return df[(df["utilization_mean"] >= util_low) & (df["utilization_mean"] <= util_high)]
    if filter_key == "min_service":
        if "service_rate" not in df.columns:
            return df
        return df[df["service_rate"] >= min_srv]
    if filter_key == "max_wait":
        if "avg_wait_time_mean" not in df.columns:
            return df
        return df[df["avg_wait_time_mean"] <= max_wait]
    return df

# Function to process one mode
def sequential_filter_mode(df_mode, ordered_filters_keys):
    applied = []
    rolled_back = []
    current = df_mode.copy()
    for label in ordered_filters_keys:
        key = label_to_key.get(label)
        if key is None:
            continue
        new_df = apply_filter(current, key)
        if new_df.empty:
            # rollback this filter and stop further filtering
            rolled_back.append(label)
            break
        else:
            # accept filter and continue
            applied.append(label)
            current = new_df
    # After loop, current holds the final candidates
    # sort by avg_wait_time_mean (if available)
    if "avg_wait_time_mean" in current.columns:
        final_sorted = current.sort_values("avg_wait_time_mean").head(top_n)
    else:
        final_sorted = current.head(top_n)
    return final_sorted, applied, rolled_back

# Main display: for both modes
st.header("Results")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Without Random Events")
    df_no = df_all[df_all["mode"] == "Without Events"].copy()
    final_no, applied_no, rolled_no = sequential_filter_mode(df_no, order)
    st.markdown(f"**Filters applied (in order):** {applied_no if applied_no else 'None applied'}")
    st.markdown(f"**Filter rolled back (first failure):** {rolled_no if rolled_no else 'None'}")
    if final_no.empty:
        st.info("No candidates after applying filters (or no configs existed for this mode). Try relaxing order or parameters.")
    else:
        cols_show = [c for c in ["num_pharmacists","arrival_rate","service_rate","avg_wait_time_mean","avg_wait_time_ci95","total_cost_mean","utilization_mean","rho"] if c in final_no.columns]
        st.dataframe(final_no[cols_show].reset_index(drop=True))
        st.download_button("Download top (Without Events)", final_no.to_csv(index=False), file_name="top_filtered_without.csv")

with col2:
    st.subheader("With Random Events")
    df_w = df_all[df_all["mode"] == "With Events"].copy()
    final_w, applied_w, rolled_w = sequential_filter_mode(df_w, order)
    st.markdown(f"**Filters applied (in order):** {applied_w if applied_w else 'None applied'}")
    st.markdown(f"**Filter rolled back (first failure):** {rolled_w if rolled_w else 'None'}")
    if final_w.empty:
        st.info("No candidates after applying filters (or no configs existed for this mode). Try relaxing order or parameters.")
    else:
        cols_show = [c for c in ["num_pharmacists","arrival_rate","service_rate","avg_wait_time_mean","avg_wait_time_ci95","total_cost_mean","utilization_mean","rho"] if c in final_w.columns]
        st.dataframe(final_w[cols_show].reset_index(drop=True))
        st.download_button("Download top (With Events)", final_w.to_csv(index=False), file_name="top_filtered_with.csv")

# Show brief summary of chosen order & guidance
st.markdown("---")
st.markdown("### Guidance")
st.write("""
- Recommended starting order: **Stability → Cost → Utilization band → Min service_rate → Max avg_wait**.  
- If a filter is rolled back, try loosening its parameter (e.g., increase budget, widen util band, reduce min service_rate).  
- The app always ensures at least one candidate survives; filters stop being applied when they would eliminate all options.
""")
