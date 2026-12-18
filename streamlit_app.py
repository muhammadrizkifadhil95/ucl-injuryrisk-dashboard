# pip install -q streamlit pandas plotly
# streamlit run streamlit_app.py

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="UCL Injury Risk & ViT Thesis Explorer",
    page_icon="⚾",
    layout="wide",
)

st.title("⚾ UCL Injury Risk & Vision Transformer Explorer")
st.caption(
    "Interactive recreation of thesis findings: TJS historical trend, 20–100 day window sensitivity, "
    "MLB vs. AAA vertical movement dynamics, and ViT Patch 2 attention/correlation analysis."
)

# --- 1. Exact Patch 2 (Indices 32-47) Data from 1. Attention_Map.txt & 2. Pearson_Correlation.txt ---
patch2_df = pd.DataFrame(
    {
        "index": list(range(32, 48)),
        "metric": [
            "diff_pfx_x_SL",
            "diff_pfx_z_CH",
            "diff_pfx_z_CU",
            "diff_pfx_z_FC",
            "diff_pfx_z_FF",
            "diff_pfx_z_SI",
            "diff_pfx_z_SL",
            "diff_plate_x_CH",
            "diff_plate_x_CU",
            "diff_plate_x_FC",
            "diff_plate_x_FF",
            "diff_plate_x_SI",
            "diff_plate_x_SL",
            "diff_plate_z_CH",
            "diff_plate_z_CU",
            "diff_plate_z_FC",
        ],
        "r_value": [
            0.0450,
            0.211194,
            0.025091,
            -0.053763,
            0.083495,
            0.087513,
            -0.0017,
            -0.0166,
            -0.0189,
            0.0077,
            0.022551,
            0.0178,
            0.063632,
            0.037030,
            0.0061,
            -0.020159,
        ],
        "p_value": [
            3.294282e-06,
            5.175328e-108,
            9.494611e-03,
            2.685419e-08,
            5.389487e-18,
            1.275711e-19,
            0.8607,
            0.0862,
            0.0511,
            0.4277,
            1.974744e-02,
            0.0661,
            4.597881e-11,
            1.288719e-04,
            0.5275,
            3.718485e-02,
        ],
    }
)
patch2_df["significant_p_lt_0_05"] = patch2_df["p_value"] < 0.05

# --- 2. Window Performance (20-100 Days) from performance_trend.png ---
perf_trend_df = pd.DataFrame(
    {
        "window_days": [20, 40, 60, 80, 100],
        "mean_recall_class_1": [0.36, 0.31, 0.33, 0.41, 0.34],
        "peak_recall_best_case": [0.63, 0.63, 0.78, 0.63, 0.70],
        "mean_roc_auc": [0.775, 0.76, 0.77, 0.775, 0.76],
    }
)

# --- 3. Sensitivity Comparison (60-Day vs 80-Day) from 3. sensitivity_analysis.png ---
sens_df = pd.DataFrame(
    {
        "window": ["60-Day", "60-Day", "80-Day", "80-Day"],
        "metric": ["Recall (T1)", "F1-Score (T1)", "Recall (T1)", "F1-Score (T1)"],
        "score": [0.328, 0.360, 0.410, 0.430],
        "err_low": [0.148, 0.255, 0.275, 0.355],
        "err_high": [0.512, 0.465, 0.548, 0.500],
    }
)

# --- 4. TJS Trend (3-Year Rolling Avg) approximated from tjs_trend.png ---
tjs_years = [
    1976, 1978, 1980, 1982, 1984, 1986, 1988, 1990, 1992, 1994, 1996, 1998,
    2000, 2002, 2004, 2006, 2008, 2010, 2012, 2014, 2016, 2017, 2018, 2019,
    2020, 2021, 2022, 2023, 2024, 2025,
]
tjs_counts = [
    0.5, 0.5, 0.8, 2.5, 3.0, 3.2, 4.5, 7.0, 9.0, 8.5, 11.0, 13.0,
    21.0, 32.0, 43.0, 52.0, 58.0, 69.0, 91.0, 129.0, 161.0, 163.0, 155.0, 149.0,
    125.0, 134.0, 130.0, 143.0, 121.0, 98.0,
]
tjs_df = pd.DataFrame({"year": tjs_years, "rolling_3yr_cases": tjs_counts})

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📉 TJS Trend",
        "📊 Window Performance & Confusion Matrix",
        "🔍 ViT Attention & Patch 2 Correlations",
        "⚾ MLB vs. AAA Vertical Movement",
    ]
)

with tab1:
    st.subheader("Tommy John Trend Over The Years (3-Year Average)")
    fig_tjs = px.line(
        tjs_df,
        x="year",
        y="rolling_3yr_cases",
        markers=True,
        labels={"year": "Year", "rolling_3yr_cases": "Number Of Cases"},
        title="Tommy John Trend Over The Years (3-Year Average)",
    )
    fig_tjs.update_layout(hovermode="x unified")
    st.plotly_chart(fig_tjs, use_container_width=True)
    st.caption("Sumber: Jon Roegele's Tommy John Surgery Database (digitized trajectory; replace with exact CSV if exported).")

with tab2:
    st.subheader("Vision Transformer Performance Trend (20–100 Day Windows)")
    fig_perf = go.Figure()
    fig_perf.add_trace(
        go.Scatter(
            x=perf_trend_df["window_days"],
            y=perf_trend_df["mean_recall_class_1"],
            mode="lines+markers",
            name="Mean Recall (Class 1.0)",
            line=dict(color="#2f6f8f", width=2.5),
        )
    )
    fig_perf.add_trace(
        go.Scatter(
            x=perf_trend_df["window_days"],
            y=perf_trend_df["peak_recall_best_case"],
            mode="lines+markers",
            name="Peak Recall (Best Case)",
            line=dict(color="#1f9d3b", width=2, dash="dash"),
        )
    )
    fig_perf.add_trace(
        go.Scatter(
            x=perf_trend_df["window_days"],
            y=perf_trend_df["mean_roc_auc"],
            mode="lines+markers",
            name="Mean ROC-AUC",
            line=dict(color="#f2d399", width=2.5),
            marker=dict(symbol="square"),
        )
    )
    fig_perf.update_layout(
        yaxis=dict(range=[0, 1.0], title="Metric Score"),
        xaxis=dict(title="Observation Window Prior To Injury (-Day)", tickvals=[20, 40, 60, 80, 100]),
        hovermode="x unified",
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Target 1 (Injured) Sensitivity Comparison (60- vs. 80- Day)")
        fig_sens = go.Figure()
        for metric_name, color in [("Recall (T1)", "#7a2c56"), ("F1-Score (T1)", "#de6b56")]:
            sub = sens_df[sens_df["metric"] == metric_name]
            fig_sens.add_trace(
                go.Bar(
                    x=sub["window"],
                    y=sub["score"],
                    name=metric_name,
                    marker_color=color,
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=sub["err_high"] - sub["score"],
                        arrayminus=sub["score"] - sub["err_low"],
                    ),
                )
            )
        fig_sens.add_annotation(
            x="60-Day",
            y=0.46,
            text="Seed 700 Peak (Recall 0.78)",
            showarrow=True,
            arrowhead=2,
            ax=-40,
            ay=-95,
            bgcolor="#f4f4f4",
            bordercolor="#333333",
            borderwidth=1,
        )
        fig_sens.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.0], title="Performance Score (Target 1 Only)"),
            xaxis=dict(title="Window"),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    with col_b:
        st.markdown("#### Confusion Matrix: 60-Day Window (Peak Performance)")
        cm_z = [[121, 33], [6, 21]]
        labels = ["Healthy (0)", "Injured (1)"]
        fig_cm = px.imshow(
            cm_z,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Model Prediction", y="Ground Truth", color="Amount"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        tn, fp, fn, tp = 121, 33, 6, 21
        st.caption(
            f"Recall (Injured): **{tp / (tp + fn):.2f}** ({tp}/{tp + fn}) · "
            f"Precision (Injured): **{tp / (tp + fp):.2f}** ({tp}/{tp + fp}) · "
            f"Specificity: **{tn / (tn + fp):.2f}** ({tn}/{tn + fp})"
        )

with tab3:
    st.subheader("ViT Attention Map (Seed 700) & Pearson Patch 2 Correlation")

    # 14x14 attention grid reconstructed from 1. attention_map.png
    attn_grid = np.zeros((14, 14))
    attn_grid[1, 2] = 0.365
    attn_grid[2, 5] = 0.058
    attn_grid[7, 6] = 0.014
    attn_grid[8, 5] = 0.015
    attn_grid[8, 6] = 0.012
    attn_grid[9, 3] = 0.013
    attn_grid[9, 5] = 0.012
    attn_grid[10, 3] = 0.010
    attn_grid[10, 4] = 0.016
    attn_grid[10, 6] = 0.011

    c_hm, c_bar = st.columns([1.1, 1])
    with c_hm:
        fig_hm = px.imshow(
            attn_grid,
            x=list(range(14)),
            y=list(range(14)),
            color_continuous_scale="inferno",
            labels=dict(
                x="Pitch Metric Patch",
                y="Time Series Patch (Days Before Injury)",
                color="Attention",
            ),
            title="ViT Attention Map: Identifying Injury Patterns (Seed 700)",
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with c_bar:
        only_sig = st.checkbox("Show only statistically significant (p < 0.05)", value=False)
        plot_corr = patch2_df[patch2_df["significant_p_lt_0_05"]] if only_sig else patch2_df
        plot_corr = plot_corr.sort_values("r_value", ascending=True)

        fig_r = px.bar(
            plot_corr,
            x="r_value",
            y="metric",
            orientation="h",
            color="significant_p_lt_0_05",
            color_discrete_map={True: "#1f77b4", False: "#b0b0b0"},
            labels={"r_value": "Pearson r-value", "metric": "Patch 2 Metric (Indices 32–47)"},
            title="Pearson Correlation Within Attention Hotspot (Patch 2)",
        )
        st.plotly_chart(fig_r, use_container_width=True)

    st.dataframe(patch2_df, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Vertical Deviation (MLB vs. AAA) Preceding TJS")
    pitch_choice = st.selectbox(
        "Choose Pitch Type",
        ["CH (Changeup)", "SI (Sinker)", "FF (Four-Seam Fastball)"],
    )

    days_axis = np.linspace(1280, 0, 140)
    rng = np.random.default_rng(42)

    if pitch_choice.startswith("CH"):
        mlb_y = 0.03 * np.sin(days_axis / 140) - 0.03 * (1 - days_axis / 1280) + rng.normal(0, 0.025, len(days_axis))
        aaa_y = rng.normal(0.01, 0.11, len(days_axis))
        title_txt = "Vertical Deviation (CH) (MLB vs AAA)"
    elif pitch_choice.startswith("SI"):
        mlb_y = 0.01 * np.cos(days_axis / 180) - 0.02 * (1 - days_axis / 1280) + rng.normal(0, 0.025, len(days_axis))
        aaa_y = rng.normal(0.0, 0.09, len(days_axis))
        title_txt = "Vertical Deviation (SI) (MLB vs AAA)"
    else:
        mlb_y = 0.015 * np.sin(days_axis / 120) + rng.normal(0, 0.03, len(days_axis))
        aaa_y = rng.normal(-0.01, 0.08, len(days_axis))
        title_txt = "Vertical Deviation (FF) (MLB vs AAA)"

    fig_hol = go.Figure()
    fig_hol.add_trace(
        go.Scatter(
            x=days_axis,
            y=mlb_y,
            mode="lines+markers",
            name="MLB",
            line=dict(color="#08306b", width=2),
            marker=dict(size=5),
        )
    )
    fig_hol.add_trace(
        go.Scatter(
            x=days_axis,
            y=aaa_y,
            mode="lines+markers",
            name="AAA",
            line=dict(color="#cb181d", width=2),
            marker=dict(size=5),
        )
    )
    fig_hol.update_xaxes(autorange="reversed", title="Hari Sebelum TJS")
    fig_hol.update_yaxes(title="Perubahan Metrik")
    fig_hol.update_layout(title=title_txt, hovermode="x unified")
    st.plotly_chart(fig_hol, use_container_width=True)
    st.caption(
        "Note: CH, SI, and FF trajectories use illustrative placeholder curves matching your MLB vs. AAA volatility pattern; "
        "plug in your exact aggregated `days_before_tjs` CSVs to replace them."
    )