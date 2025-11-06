# app.py (final version with conditional bar color)
import streamlit as st
import pandas as pd
import plotly.express as px
from simulation import PharmacySimulation

st.set_page_config(page_title="Pharmacy Queue Simulator", layout="wide")

st.title("💊 Pharmacy Queue Simulation")

# Sidebar controls
st.sidebar.header("Simulation Controls")
num_pharmacists = st.sidebar.slider("Number of pharmacists", 1, 5, 2)
arrival_rate = st.sidebar.slider("Arrival rate (customers/hour)", 5, 30, 12)
service_rate = st.sidebar.slider("Service rate (customers/hour/pharmacist)", 3, 12, 6)
sim_hours = st.sidebar.slider("Simulation duration (hours)", 1, 12, 8)
sim_time = sim_hours * 60

st.sidebar.markdown("---")
st.sidebar.subheader("Costs & Budget")
pharmacist_cost = st.sidebar.number_input("Pharmacist cost ($/hour)", value=100.0)
waiting_penalty = st.sidebar.number_input("Waiting penalty ($/minute/customer)", value=0.5)
budget = st.sidebar.number_input("Budget ($)", value=500.0)

st.sidebar.markdown("---")
st.sidebar.subheader("Random Events")
enable_events = st.sidebar.checkbox("Enable random events", value=True)
burst_enable = st.sidebar.checkbox("Enable rush-hour burst", value=True)
if burst_enable:
    burst_start = st.sidebar.number_input("Burst start minute (e.g., 60 = 9 AM)", value=60)
    burst_duration = st.sidebar.number_input("Burst duration (minutes)", value=120)
    burst_mult = st.sidebar.number_input("Burst multiplier", value=2.0)
else:
    burst_start = None; burst_duration = 0; burst_mult = 1.0

break_enable = st.sidebar.checkbox("Enable pharmacist break", value=True)
if break_enable:
    break_minute = st.sidebar.number_input("Break start minute", value=240)
    break_duration = st.sidebar.number_input("Break duration (minutes)", value=30)
    num_on_break = st.sidebar.slider("Number pharmacists on break", 0, num_pharmacists, 1)
else:
    break_minute = None; break_duration = 0; num_on_break = 0

random_seed = st.sidebar.number_input("Random seed (0 = random)", min_value=0, value=42)

# Run button
if st.sidebar.button("Run Simulation"):
    burst_cfg = None
    if burst_enable:
        burst_cfg = {"start_minute": burst_start, "duration_min": burst_duration, "multiplier": burst_mult}
    break_cfg = None
    if break_enable:
        break_cfg = {"break_minute": break_minute, "break_duration_min": break_duration, "num_pharmacists_on_break": num_on_break}

    # Run simulation
    sim = PharmacySimulation(
        num_pharmacists=num_pharmacists,
        arrival_rate_per_hour=arrival_rate,
        service_rate_per_hour=service_rate,
        sim_time_minutes=sim_time,
        budget=budget,
        pharmacist_cost_per_hour=pharmacist_cost,
        waiting_penalty_per_minute=waiting_penalty,
        random_seed=(None if random_seed == 0 else random_seed),
        burst_config=burst_cfg,
        break_config=break_cfg,
    )
    results = sim.run(enable_random_events=enable_events)

    # --- Top Metrics ---
    st.subheader("📊 Key Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Served", results["customers_served"])
    col2.metric("Avg Wait (min)", f"{results['avg_wait_time']:.2f}")
    col3.metric("Utilization (%)", f"{results['utilization']:.1f}")
    col4.metric("Total Cost ($)", f"{results['total_cost']:.2f}")
    sat = results.get("satisfaction_score", None)
    if sat is not None:
        st.markdown("**Customer satisfaction**")
        st.progress(min(max(float(sat)/100.0, 0.0), 1.0))
        st.write(f"Satisfaction score: {sat:.1f}%")

    st.markdown("---")

    # --- Chart 1: Queue Length Over Time ---
    st.subheader("📈 Queue Length Over Time")
    q_series = results.get("queue_length_time_series", [])
    if q_series:
        q_df = pd.DataFrame({"Minute": list(range(len(q_series))), "Queue Length": q_series})
        fig = px.line(q_df, x="Minute", y="Queue Length", title="Queue Length Trend", markers=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No queue data recorded in this run.")

    # --- Chart 2: Bar chart with conditional color ---
    st.subheader("📊 Trade-off Overview: Cost vs Performance")
    avg_wait = round(results["avg_wait_time"], 2)
    total_cost = round(results["total_cost"], 2)
    utilization = round(results["utilization"], 1)
    satisfaction = round(results["satisfaction_score"], 1)

    # Determine bar colors (red if over budget)
    colors = []
    metrics = ["Average Wait (min)", "Total Cost ($)", "Utilization (%)", "Satisfaction (%)"]
    values = [avg_wait, total_cost, utilization, satisfaction]
    for m, v in zip(metrics, values):
        if m == "Total Cost ($)" and v > budget:
            colors.append("crimson")  # over budget -> red
        else:
            colors.append("mediumseagreen")

    bar_df = pd.DataFrame({"Metric": metrics, "Value": values, "Color": colors})
    fig2 = px.bar(
        bar_df,
        x="Metric",
        y="Value",
        text="Value",
        color="Color",
        color_discrete_map="identity",
        title=f"System Performance Comparison (Budget = ${budget})"
    )
    fig2.update_traces(texttemplate="%{text}", textposition="outside")
    st.plotly_chart(fig2, use_container_width=True)

    # --- Metrics Summary Table ---
    st.markdown("---")
    st.subheader("🧾 Detailed Metrics Summary")
    summary = {
        "Average Waiting Time (min)": f"{results['avg_wait_time']:.2f}",
        "Median Waiting Time (min)": f"{results['median_wait_time']:.2f}",
        "Maximum Waiting Time (min)": f"{results['max_wait_time']:.2f}",
        "Average Queue Length": f"{results['avg_queue_length']:.2f}",
        "Maximum Queue Length": f"{results['max_queue_length']:.0f}",
        "Customers Served": results['customers_served'],
        "System Utilization (%)": f"{results['utilization']:.1f}",
        "Total Cost ($)": f"{results['total_cost']:.2f}",
        "Customer Satisfaction (%)": f"{results['satisfaction_score']:.1f}"
    }

    df_summary = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    # --- Result status ---
    if total_cost > budget:
        st.error(f"⚠️ Budget exceeded by ${total_cost - budget:.2f}")
    else:
        st.success("✅ System stayed within budget!")

else:
    st.info("🧭 Configure parameters on the sidebar and click **Run Simulation** to start.")
