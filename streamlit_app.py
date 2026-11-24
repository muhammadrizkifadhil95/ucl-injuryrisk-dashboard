import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="UCL Injury Risk & Biomechanics Explorer",
    page_icon="⚾",
    layout="wide",
)


@st.cache_data
def load_data():
    if os.path.exists("data/window_metrics.csv"):
        metrics = pd.read_csv("data/window_metrics.csv")
    else:
        metrics = pd.DataFrame(
            {
                "cohort": ["MLB + AAA"] * 5 + ["MLB Only"] * 5,
                "window_days": [20, 40, 60, 80, 100] * 2,
                "mean_precision": [0.46, 0.49, 0.54, 0.50, 0.45, 0.48, 0.50, 0.52, 0.49, 0.44],
                "mean_recall": [0.36, 0.35, 0.33, 0.38, 0.34, 0.32, 0.33, 0.35, 0.36, 0.31],
                "peak_recall": [0.63, 0.70, 0.78, 0.72, 0.58, 0.55, 0.62, 0.68, 0.64, 0.52],
            }
        )

    if os.path.exists("data/feature_correlations.csv"):
        corrs = pd.read_csv("data/feature_correlations.csv")
    else:
        corrs = pd.DataFrame(
            {
                "feature": [
                    "Vertical Break (pfx_z)",
                    "Command / Location Error",
                    "Release Point Z",
                    "Raw Velocity (mph)",
                ],
                "pearson_r": [0.42, 0.39, -0.31, -0.11],
                "p_value": [0.001, 0.004, 0.018, 0.410],
                "interpretation": [
                    "Loss of pitch movement / life prior to ligament failure",
                    "Declining command and location consistency",
                    "Mechanical shift / arm-slot compensation",
                    "Weak standalone signal compared to movement & command",
                ],
            }
        )

    if os.path.exists("data/sample_pitcher_series.csv"):
        series = pd.read_csv("data/sample_pitcher_series.csv")
    else:
        days = list(range(-80, 5, 5))
        series = pd.DataFrame(
            {
                "pitcher_label": ["MLB Case A (Pre-Injury)"] * len(days)
                + ["AAA Case B (Pre-Injury)"] * len(days),
                "league": ["MLB"] * len(days) + ["AAA"] * len(days),
                "days_to_event": days * 2,
                "vertical_break": [16.5 - (0.02 * (d + 80)) for d in days]
                + [15.0 + ((-1) ** i * 1.4) - (0.015 * (d + 80)) for i, d in enumerate(days)],
                "command_error": [1.1 + (0.008 * (d + 80)) for d in days]
                + [1.4 + ((-1) ** i * 0.25) + (0.01 * (d + 80)) for i, d in enumerate(days)],
            }
        )

    return metrics, corrs, series


metrics_df, corr_df, series_df = load_data()

st.title("⚾ UCL Injury Risk & Kinematic Degradation Explorer")
st.markdown(
    "Interactive research showcase integrating **MLB** and **Triple-A (AAA)** Statcast data, "
    "rolling-window sensitivity (`20–100` days), and **Vision Transformer (ViT)** interpretability."
)

st.sidebar.header("Analysis Controls")
selected_cohort = st.sidebar.selectbox("Competition Cohort", metrics_df["cohort"].unique())
selected_window = st.sidebar.select_slider(
    "Rolling Window (Days Before Event)",
    options=[20, 40, 60, 80, 100],
    value=60,
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Core Takeaways:**\n"
    "- **60–80 days:** Strong balance for cumulative fatigue & peak recall (0.78).\n"
    "- **20 days:** Sharp, consistent acute signal with lower variance.\n"
    "- **MLB vs. AAA:** Subtle deviation from stability vs. developmental volatility."
)

tab1, tab2, tab3 = st.tabs([
    "📊 Window Sensitivity",
    "📈 Pitcher Biomechanics",
    "🔍 ViT Interpretability",
])

with tab1:
    st.subheader(f"Evaluation Across Rolling Windows ({selected_cohort})")
    cohort_df = metrics_df[metrics_df["cohort"] == selected_cohort]
    row = cohort_df[cohort_df["window_days"] == selected_window].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Precision", f"{row['mean_precision']:.2f}")
    c2.metric("Mean Recall", f"{row['mean_recall']:.2f}")
    c3.metric("Peak Recall", f"{row['peak_recall']:.2f}")

    fig_win = px.line(
        cohort_df,
        x="window_days",
        y=["mean_precision", "mean_recall", "peak_recall"],
        markers=True,
        labels={"value": "Score", "window_days": "Rolling Window (Days)", "variable": "Metric"},
        title="Precision & Recall Trade-offs Across Windows",
    )
    fig_win.add_vline(x=selected_window, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_win, use_container_width=True)

with tab2:
    st.subheader("Kinematic Trajectories Leading to Event")
    pitcher_choice = st.selectbox("Select Profile", series_df["pitcher_label"].unique())
    metric_choice = st.selectbox("Select Kinematic Metric", ["vertical_break", "command_error"])

    p_df = series_df[series_df["pitcher_label"] == pitcher_choice]
    fig_ts = px.line(
        p_df,
        x="days_to_event",
        y=metric_choice,
        markers=True,
        labels={
            "days_to_event": "Days Relative to Event (0 = Event Date)",
            metric_choice: metric_choice.replace("_", " ").title(),
        },
        title=f"{pitcher_choice} — {metric_choice.replace('_', ' ').title()}",
    )
    fig_ts.add_vrect(
        x0=-32,
        x1=-16,
        fillcolor="red",
        opacity=0.12,
        line_width=0,
        annotation_text="16–32d Acute Window",
        annotation_position="top left",
    )
    st.plotly_chart(fig_ts, use_container_width=True)

with tab3:
    st.subheader("Feature Correlations & Vision Transformer Attention")
    st.dataframe(corr_df, use_container_width=True, hide_index=True)

    img_path = "assets/attention_map.png"
    if os.path.exists(img_path):
        st.image(
            img_path,
            caption="ViT Attention Map highlighting temporal focus prior to injury",
            use_container_width=True,
        )
    else:
        st.info("Add a saved attention map at `assets/attention_map.png` whenever you're ready to display it here.")