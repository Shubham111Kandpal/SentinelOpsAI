SENTINEL_OPS_DB.DASHBOARD_OPS.WRITE_STREAMLIT_APPimport streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from snowflake.snowpark.context import get_active_session

session = get_active_session()

st.set_page_config(page_title="Sentinel Anomaly Detection", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1rem; padding-bottom: 0rem;}
    div[data-testid="stMetric"] {background: #0e1117; border: 1px solid #262730; border-radius: 8px; padding: 12px 16px;}
    div[data-testid="stMetric"] label {color: #8b949e; font-size: 0.85rem;}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {color: #f0f6fc; font-size: 1.8rem;}
    .anomaly-alert {background: linear-gradient(135deg, #ff4b4b22, #ff6b6b11); border-left: 4px solid #ff4b4b; padding: 12px; border-radius: 4px; margin: 4px 0;}
    .normal-status {background: linear-gradient(135deg, #21c35422, #21c35411); border-left: 4px solid #21c354; padding: 12px; border-radius: 4px; margin: 4px 0;}
</style>
""", unsafe_allow_html=True)

ANOMALY_COLOR = "#E53E3E"
NORMAL_COLOR = "#38A169"
ACCENT_BLUE = "#4A90D9"
ACCENT_ORANGE = "#ED8936"
GRID_COLOR = "#EDF2F7"
CHART_FONT = "#2D3748"
CHART_BG = "#FFFFFF"
CRIT_COLORS = {"CRITICAL": "#E53E3E", "HIGH": "#ED8936", "MEDIUM": "#ECC94B", "LOW": "#38A169"}
STATUS_COLORS = {"ANOMALY": ANOMALY_COLOR, "NORMAL": NORMAL_COLOR}
MACHINE_PALETTE = ["#4A90D9", "#ED8936", "#38A169", "#E53E3E", "#9F7AEA",
                    "#38B2AC", "#ED64A6", "#ECC94B", "#667EEA", "#FC8181", "#4FD1C5", "#F6AD55"]


def styled_layout(fig, height=400, **kwargs):
    fig.update_layout(
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        font=dict(color=CHART_FONT, size=12),
        margin=dict(l=44, r=20, t=44, b=40),
        hoverlabel=dict(bgcolor=CHART_BG, font_size=12, font_color=CHART_FONT, bordercolor="#CBD5E0"),
        height=height, **kwargs
    )
    return fig


@st.cache_data(ttl=30)
def load_kpi():
    return session.sql("SELECT * FROM SENTINEL_OPS_DB.DASHBOARD_OPS.V_REALTIME_KPI").to_pandas()

@st.cache_data(ttl=30)
def load_anomaly_results():
    return session.sql("""
        SELECT TS, MACHINE_ID, MACHINE_TYPE, LOCATION_ZONE, CRITICALITY,
               RMS_VELOCITY, SPINDLE_TEMP, BEARING_TEMP, CURRENT_DRAW_AMPS,
               SYSTEM_PRESSURE_BAR, SPINDLE_RPM, SPINDLE_LOAD_PCT, TOOL_WEAR_INDEX,
               HEALTH_SCORE, ANOMALY_SCORE, IS_ANOMALY, BATCH_ID
        FROM SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_RESULTS ORDER BY TS
    """).to_pandas()

@st.cache_data(ttl=30)
def load_scatter_data():
    return session.sql("""
        SELECT HEALTH_SCORE, RMS_VELOCITY, SPINDLE_TEMP, CURRENT_DRAW_AMPS,
               BEARING_TEMP, SYSTEM_PRESSURE_BAR, MACHINE_ID, MACHINE_TYPE,
               CASE WHEN IS_ANOMALY THEN 'ANOMALY' ELSE 'NORMAL' END AS STATUS
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY IS_ANOMALY ORDER BY RANDOM()) AS RN
            FROM SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_RESULTS
        )
        WHERE (STATUS = 'ANOMALY' AND RN <= 800) OR (STATUS = 'NORMAL' AND RN <= 1200)
    """).to_pandas()

@st.cache_data(ttl=30)
def load_batch_tracking():
    return session.sql("""
        SELECT BATCH_TIMESTAMP, BATCH_ID, RECORDS_PROCESSED, ANOMALIES_FOUND,
               ROUND(ANOMALY_RATE * 100, 2) AS ANOMALY_RATE_PCT, PROCESSING_TIME_MS
        FROM SENTINEL_OPS_DB.DASHBOARD_OPS.BATCH_TRACKING
        WHERE STATUS = 'SUCCESS' ORDER BY BATCH_TIMESTAMP
    """).to_pandas()

@st.cache_data(ttl=30)
def load_alerts():
    return session.sql("SELECT * FROM SENTINEL_OPS_DB.DASHBOARD_OPS.V_ANOMALY_ALERTS LIMIT 100").to_pandas()


st.markdown("## :rotating_light: Sentinel Anomaly Detection Dashboard")
st.caption("Isolation Forest Model  |  1,000 records/batch  |  Auto-refresh every 30s")

kpi = load_kpi()
df = load_anomaly_results()
scatter_df = load_scatter_data()
batch_df = load_batch_tracking()
alerts_df = load_alerts()

if kpi.empty or df.empty:
    st.warning("No data yet. Refresh in a minute.")
    st.stop()

df["IS_ANOMALY"] = df["IS_ANOMALY"].astype(bool)
df["STATUS"] = df["IS_ANOMALY"].map({True: "ANOMALY", False: "NORMAL"})

k = kpi.iloc[0]
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Records Scored", f"{int(k['TOTAL_RECORDS_SCORED']):,}")
col2.metric("Anomalies", f"{int(k['TOTAL_ANOMALIES']):,}")
col3.metric("Anomaly Rate", f"{k['OVERALL_ANOMALY_RATE_PCT']}%")
col4.metric("Batches Done", int(k['BATCHES_COMPLETED']))
col5.metric("Machines", int(k['MACHINES_MONITORED']))
col6.metric("Avg Health", f"{k['AVG_HEALTH_SCORE']:.3f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    ":chart_with_upwards_trend: Time Series",
    ":bar_chart: Machine Analysis",
    ":world_map: Heatmap & Distribution",
    ":red_circle: Anomaly Alerts",
    ":gear: Batch Monitor"
])

with tab1:
    st.subheader("Multi-Metric Health Dashboard")
    st.caption("Health score trend with anomaly rate overlay per machine — reveals degradation patterns before failures.")

    machines = sorted(df["MACHINE_ID"].unique())
    n_machines = len(machines)
    hourly = df.copy()
    hourly["HOUR"] = pd.to_datetime(hourly["TS"]).dt.floor("h")

    fig_multi = make_subplots(
        rows=n_machines, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[1] * n_machines,
        subplot_titles=machines,
        specs=[[{"secondary_y": True}]] * n_machines
    )

    for i, machine in enumerate(machines):
        mdf = hourly[hourly["MACHINE_ID"] == machine]
        mh = mdf.groupby("HOUR").agg(
            HEALTH=("HEALTH_SCORE", "mean"),
            ANOMALY_SCORE=("ANOMALY_SCORE", "mean"),
            ANOMALIES=("IS_ANOMALY", "sum"),
            TOTAL=("IS_ANOMALY", "count")
        ).reset_index()
        mh["ANOMALY_RATE"] = (mh["ANOMALIES"] / mh["TOTAL"] * 100).round(2)

        color = MACHINE_PALETTE[i % len(MACHINE_PALETTE)]

        fig_multi.add_trace(go.Scatter(
            x=mh["HOUR"].tolist(), y=mh["HEALTH"].tolist(),
            mode="lines", name=f"{machine} Health", showlegend=(i == 0),
            line=dict(color=color, width=2),
            hovertemplate=f"{machine}<br>Time: %{{x}}<br>Health: %{{y:.3f}}<extra></extra>"
        ), row=i+1, col=1, secondary_y=False)

        fig_multi.add_trace(go.Bar(
            x=mh["HOUR"].tolist(), y=mh["ANOMALY_RATE"].tolist(),
            name=f"{machine} Anomaly Rate %", showlegend=(i == 0),
            marker=dict(color=ANOMALY_COLOR, opacity=0.3),
            hovertemplate=f"{machine}<br>Time: %{{x}}<br>Anomaly Rate: %{{y:.1f}}%<extra></extra>"
        ), row=i+1, col=1, secondary_y=True)

        fig_multi.update_yaxes(showticklabels=True, showgrid=False, zeroline=False, range=[0, 1], row=i+1, col=1, secondary_y=False)
        fig_multi.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[0, 100], row=i+1, col=1, secondary_y=True)

    for ann in fig_multi["layout"]["annotations"]:
        ann["font"] = dict(size=11, color=CHART_FONT)
        ann["x"] = -0.02
        ann["xanchor"] = "right"

    fig_multi.update_layout(
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        font=dict(color=CHART_FONT, size=11),
        height=100 + n_machines * 80,
        margin=dict(l=100, r=20, t=20, b=40),
        hoverlabel=dict(bgcolor=CHART_BG, font_size=11, font_color=CHART_FONT, bordercolor="#CBD5E0"),
        barmode="overlay",
        showlegend=True,
        legend=dict(orientation="h", y=1.02, bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT))
    )
    fig_multi.update_xaxes(gridcolor=GRID_COLOR, linecolor="#CBD5E0")
    st.plotly_chart(fig_multi, use_container_width=True)

    st.subheader("3D Anomaly Eruption Surface")
    st.caption("Anomaly intensity across machines and time — peaks reveal correlated failure clusters.")

    all_hourly = hourly.groupby(["HOUR", "MACHINE_ID"]).agg(
        ANOMALIES=("IS_ANOMALY", "sum"),
        AVG_HEALTH=("HEALTH_SCORE", "mean")
    ).reset_index()

    time_vals = sorted(all_hourly["HOUR"].unique())
    machine_vals = sorted(all_hourly["MACHINE_ID"].unique())
    z_eruption = []
    for m in machine_vals:
        row = []
        for t in time_vals:
            match = all_hourly[(all_hourly["MACHINE_ID"] == m) & (all_hourly["HOUR"] == t)]
            row.append(int(match["ANOMALIES"].iloc[0]) if len(match) > 0 else 0)
        z_eruption.append(row)

    time_labels = [str(t) for t in time_vals]
    fig_surface = go.Figure(data=[go.Surface(
        z=z_eruption, x=time_labels, y=machine_vals,
        colorscale=[[0, "#EBF8FF"], [0.3, "#90CDF4"], [0.6, "#F6AD55"], [1, "#E53E3E"]],
        hovertemplate="Time: %{x}<br>Machine: %{y}<br>Anomalies: %{z}<extra></extra>",
        colorbar=dict(title="Anomalies", tickfont=dict(color=CHART_FONT))
    )])
    fig_surface.update_layout(
        paper_bgcolor=CHART_BG, font=dict(color=CHART_FONT, size=11),
        height=550, margin=dict(l=0, r=0, t=40, b=0),
        title="Anomaly Count Surface: Machine x Time",
        scene=dict(
            xaxis=dict(title="Time", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
            yaxis=dict(title="Machine", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
            zaxis=dict(title="Anomalies", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
            bgcolor=CHART_BG
        )
    )
    st.plotly_chart(fig_surface, use_container_width=True)

    st.subheader("3D Anomaly Landscape")
    c1, c2 = st.columns(2)
    normal_s = scatter_df[scatter_df["STATUS"] == "NORMAL"]
    anomaly_s = scatter_df[scatter_df["STATUS"] == "ANOMALY"]
    with c1:
        health_vals = scatter_df["HEALTH_SCORE"].tolist()
        temp_vals = scatter_df["SPINDLE_TEMP"].tolist()
        vibration_vals = scatter_df["RMS_VELOCITY"].tolist()

        n_bins = 20
        h_min, h_max = min(health_vals), max(health_vals)
        t_min, t_max = min(temp_vals), max(temp_vals)
        h_edges = [h_min + (h_max - h_min) * i / n_bins for i in range(n_bins + 1)]
        t_edges = [t_min + (t_max - t_min) * i / n_bins for i in range(n_bins + 1)]

        z_surf = []
        for ti in range(n_bins):
            row = []
            for hi in range(n_bins):
                vals = [vibration_vals[k] for k in range(len(health_vals))
                        if h_edges[hi] <= health_vals[k] < h_edges[hi+1]
                        and t_edges[ti] <= temp_vals[k] < t_edges[ti+1]]
                row.append(sum(vals)/len(vals) if vals else 0)
            z_surf.append(row)

        h_centers = [(h_edges[i] + h_edges[i+1])/2 for i in range(n_bins)]
        t_centers = [(t_edges[i] + t_edges[i+1])/2 for i in range(n_bins)]

        fig3d = go.Figure()
        fig3d.add_trace(go.Surface(
            z=z_surf, x=h_centers, y=t_centers,
            colorscale=[[0, "#4A90D9"], [0.5, "#ECC94B"], [1, "#E53E3E"]],
            opacity=0.7, showscale=True,
            colorbar=dict(title="Avg Vibration", tickfont=dict(color=CHART_FONT)),
            hovertemplate="Health: %{x:.2f}<br>Temp: %{y:.1f}<br>Vibration: %{z:.3f}<extra></extra>"
        ))
        fig3d.add_trace(go.Scatter3d(
            x=anomaly_s["HEALTH_SCORE"].tolist(), y=anomaly_s["SPINDLE_TEMP"].tolist(),
            z=anomaly_s["RMS_VELOCITY"].tolist(), mode="markers", name="ANOMALY",
            marker=dict(size=3, color=ANOMALY_COLOR, symbol="diamond", opacity=0.9)
        ))
        fig3d.update_layout(
            paper_bgcolor=CHART_BG, font=dict(color=CHART_FONT, size=11),
            height=500, margin=dict(l=0, r=0, t=30, b=0),
            title="3D Surface: Health x Temp x Vibration",
            scene=dict(
                xaxis=dict(title="Health", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                yaxis=dict(title="Spindle Temp", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                zaxis=dict(title="RMS Velocity", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                bgcolor=CHART_BG
            ),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT))
        )
        st.plotly_chart(fig3d, use_container_width=True)
    with c2:
        c_vals = scatter_df["CURRENT_DRAW_AMPS"].tolist()
        b_vals = scatter_df["BEARING_TEMP"].tolist()
        p_vals = scatter_df["SYSTEM_PRESSURE_BAR"].tolist()

        c_min, c_max = min(c_vals), max(c_vals)
        b_min, b_max = min(b_vals), max(b_vals)
        c_edges = [c_min + (c_max - c_min) * i / n_bins for i in range(n_bins + 1)]
        b_edges = [b_min + (b_max - b_min) * i / n_bins for i in range(n_bins + 1)]

        z_surf2 = []
        for bi in range(n_bins):
            row = []
            for ci in range(n_bins):
                vals = [p_vals[k] for k in range(len(c_vals))
                        if c_edges[ci] <= c_vals[k] < c_edges[ci+1]
                        and b_edges[bi] <= b_vals[k] < b_edges[bi+1]]
                row.append(sum(vals)/len(vals) if vals else 0)
            z_surf2.append(row)

        c_centers = [(c_edges[i] + c_edges[i+1])/2 for i in range(n_bins)]
        b_centers = [(b_edges[i] + b_edges[i+1])/2 for i in range(n_bins)]

        fig3d2 = go.Figure()
        fig3d2.add_trace(go.Surface(
            z=z_surf2, x=c_centers, y=b_centers,
            colorscale=[[0, "#4A90D9"], [0.5, "#ECC94B"], [1, "#E53E3E"]],
            opacity=0.7, showscale=True,
            colorbar=dict(title="Avg Pressure", tickfont=dict(color=CHART_FONT)),
            hovertemplate="Current: %{x:.1f}A<br>Bearing Temp: %{y:.1f}<br>Pressure: %{z:.2f}<extra></extra>"
        ))
        fig3d2.add_trace(go.Scatter3d(
            x=anomaly_s["CURRENT_DRAW_AMPS"].tolist(), y=anomaly_s["BEARING_TEMP"].tolist(),
            z=anomaly_s["SYSTEM_PRESSURE_BAR"].tolist(), mode="markers", name="ANOMALY",
            marker=dict(size=3, color=ANOMALY_COLOR, symbol="diamond", opacity=0.9)
        ))
        fig3d2.update_layout(
            paper_bgcolor=CHART_BG, font=dict(color=CHART_FONT, size=11),
            height=500, margin=dict(l=0, r=0, t=30, b=0), title="3D Surface: Current x Bearing Temp x Pressure",
            scene=dict(
                xaxis=dict(title="Current (A)", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                yaxis=dict(title="Bearing Temp", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                zaxis=dict(title="Pressure (bar)", backgroundcolor=CHART_BG, gridcolor=GRID_COLOR),
                bgcolor=CHART_BG
            ),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT))
        )
        st.plotly_chart(fig3d2, use_container_width=True)

    st.subheader("Sensor Correlation Radar")
    st.caption("Compare average sensor profiles between anomalous and normal readings — shape differences reveal failure signatures.")

    sensor_cols = ["RMS_VELOCITY", "SPINDLE_TEMP", "BEARING_TEMP", "CURRENT_DRAW_AMPS", "SYSTEM_PRESSURE_BAR", "HEALTH_SCORE"]
    sensor_labels = ["Vibration", "Spindle Temp", "Bearing Temp", "Current Draw", "Pressure", "Health Score"]

    anomaly_means = []
    normal_means = []
    for col in sensor_cols:
        a_val = df[df["IS_ANOMALY"]][col].mean()
        n_val = df[~df["IS_ANOMALY"]][col].mean()
        anomaly_means.append(a_val)
        normal_means.append(n_val)

    all_vals = anomaly_means + normal_means
    max_val = max(all_vals) if all_vals else 1
    anomaly_norm = [v / max_val for v in anomaly_means]
    normal_norm = [v / max_val for v in normal_means]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=normal_norm + [normal_norm[0]],
        theta=sensor_labels + [sensor_labels[0]],
        fill="toself", name="Normal",
        line=dict(color=NORMAL_COLOR, width=2),
        fillcolor="rgba(56,161,105,0.15)"
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=anomaly_norm + [anomaly_norm[0]],
        theta=sensor_labels + [sensor_labels[0]],
        fill="toself", name="Anomaly",
        line=dict(color=ANOMALY_COLOR, width=2),
        fillcolor="rgba(229,62,62,0.15)"
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor=CHART_BG,
            radialaxis=dict(visible=True, range=[0, 1.1], gridcolor=GRID_COLOR, linecolor=GRID_COLOR),
            angularaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0")
        ),
        paper_bgcolor=CHART_BG, font=dict(color=CHART_FONT, size=12),
        height=450, margin=dict(l=60, r=60, t=40, b=40),
        title="Anomaly vs Normal Sensor Profile",
        legend=dict(orientation="h", y=-0.1, bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=CHART_FONT)),
        showlegend=True
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with tab2:
    st.subheader("Anomaly Count by Machine")

    machine_agg = df.groupby(["MACHINE_ID", "CRITICALITY"]).agg(
        ANOMALY_COUNT=("IS_ANOMALY", "sum"), TOTAL=("IS_ANOMALY", "count"),
        AVG_HEALTH=("HEALTH_SCORE", "mean")
    ).reset_index()
    machine_agg["ANOMALY_RATE"] = (machine_agg["ANOMALY_COUNT"] / machine_agg["TOTAL"] * 100).round(2)
    machine_agg = machine_agg.sort_values("ANOMALY_COUNT", ascending=False)
    fig_bar = px.bar(machine_agg, x="MACHINE_ID", y="ANOMALY_COUNT", color="CRITICALITY",
                     color_discrete_map=CRIT_COLORS, title="Anomalies per Machine", text="ANOMALY_COUNT")
    styled_layout(fig_bar, 420, xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        yaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
    fig_bar.update_traces(textposition="outside", textfont_size=11, textfont_color=CHART_FONT)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Anomaly Rate by Machine")
    fig_rate = px.bar(machine_agg.sort_values("ANOMALY_RATE", ascending=True),
                      x="ANOMALY_RATE", y="MACHINE_ID", orientation="h", color="CRITICALITY",
                      color_discrete_map=CRIT_COLORS, title="Anomaly Rate %")
    styled_layout(fig_rate, 420, xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        yaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
    st.plotly_chart(fig_rate, use_container_width=True)

    st.subheader("Sensor Comparison: Anomaly vs Normal")
    sensor_data = []
    for col_name, label in [("RMS_VELOCITY", "RMS Velocity"), ("SPINDLE_TEMP", "Spindle Temp"),
                             ("BEARING_TEMP", "Bearing Temp"), ("CURRENT_DRAW_AMPS", "Current Draw"),
                             ("SYSTEM_PRESSURE_BAR", "Pressure"), ("HEALTH_SCORE", "Health Score")]:
        for sv, sl in [(True, "ANOMALY"), (False, "NORMAL")]:
            val = df[df["IS_ANOMALY"] == sv][col_name].mean()
            sensor_data.append({"Sensor": label, "Status": sl, "Value": round(val, 3)})
    sensor_df = pd.DataFrame(sensor_data)
    fig_sensor = px.bar(sensor_df, x="Sensor", y="Value", color="Status", barmode="group",
                        color_discrete_map=STATUS_COLORS, title="Avg Sensor Readings: Anomaly vs Normal")
    styled_layout(fig_sensor, 400, xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        yaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
    st.plotly_chart(fig_sensor, use_container_width=True)

with tab3:
    st.subheader("Zone x Machine Type Heatmap")
    heatmap_data = session.sql("""
        SELECT LOCATION_ZONE, MACHINE_TYPE,
               ROUND(SUM(CASE WHEN IS_ANOMALY THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 2) AS ANOMALY_RATE
        FROM SENTINEL_OPS_DB.DASHBOARD_OPS.ANOMALY_DETECTION_RESULTS
        GROUP BY LOCATION_ZONE, MACHINE_TYPE ORDER BY LOCATION_ZONE, MACHINE_TYPE
    """).to_pandas()
    zones = sorted(heatmap_data["LOCATION_ZONE"].unique())
    machines_list = sorted(heatmap_data["MACHINE_TYPE"].unique())
    z_matrix = []
    for zone in zones:
        row = []
        for machine in machines_list:
            match = heatmap_data[(heatmap_data["LOCATION_ZONE"] == zone) & (heatmap_data["MACHINE_TYPE"] == machine)]
            row.append(float(match["ANOMALY_RATE"].iloc[0]) if len(match) > 0 else 0.0)
        z_matrix.append(row)
    fig_heat = go.Figure(data=go.Heatmap(
        z=z_matrix, x=machines_list, y=zones,
        colorscale=[[0, "#EBF8FF"], [0.4, "#90CDF4"], [0.7, "#F6AD55"], [1, "#FC8181"]],
        text=[[f"{v:.1f}%" for v in row] for row in z_matrix],
        texttemplate="%{text}", textfont=dict(size=14, color="#2D3748"),
        hovertemplate="Zone: %{y}<br>Machine: %{x}<br>Rate: %{z:.2f}%<extra></extra>",
        colorbar=dict(title="Rate %", tickfont=dict(color=CHART_FONT))
    ))
    styled_layout(fig_heat, 450, title="Anomaly Rate % by Zone & Machine Type",
        xaxis=dict(gridcolor=GRID_COLOR, dtick=1, linecolor="#CBD5E0"),
        yaxis=dict(gridcolor=GRID_COLOR, dtick=1, linecolor="#CBD5E0"))
    st.plotly_chart(fig_heat, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Anomalies by Criticality")
        crit_agg = df[df["IS_ANOMALY"]].groupby("CRITICALITY").size().reset_index(name="COUNT")
        fig_pie = px.pie(crit_agg, values="COUNT", names="CRITICALITY", color="CRITICALITY",
                         color_discrete_map=CRIT_COLORS, hole=0.45, title="By Criticality")
        fig_pie.update_layout(paper_bgcolor=CHART_BG, font=dict(color=CHART_FONT), height=380)
        fig_pie.update_traces(textinfo="label+percent+value", textfont_size=12)
        st.plotly_chart(fig_pie, use_container_width=True)
    with c2:
        st.subheader("Hourly Anomaly vs Normal")
        hs = df.copy()
        hs["HOUR"] = pd.to_datetime(hs["TS"]).dt.floor("h")
        hcounts = hs.groupby(["HOUR", "STATUS"]).size().reset_index(name="COUNT")
        fig_stack = px.bar(hcounts, x="HOUR", y="COUNT", color="STATUS",
                           color_discrete_map=STATUS_COLORS, barmode="stack", title="Hourly Stacked")
        styled_layout(fig_stack, 380, xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            yaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
        st.plotly_chart(fig_stack, use_container_width=True)

with tab4:
    st.subheader(":rotating_light: Live Anomaly Alerts")
    if not alerts_df.empty:
        ac = alerts_df.groupby("CRITICALITY").size().reset_index(name="COUNT")
        cc = int(ac[ac["CRITICALITY"] == "CRITICAL"]["COUNT"].sum())
        hc = int(ac[ac["CRITICALITY"] == "HIGH"]["COUNT"].sum())
        oc = int(ac[~ac["CRITICALITY"].isin(["CRITICAL", "HIGH"])]["COUNT"].sum())
    else:
        cc, hc, oc = 0, 0, 0
    a1, a2, a3 = st.columns(3)
    a1.metric(":red_circle: Critical", cc)
    a2.metric(":orange_circle: High", hc)
    a3.metric(":yellow_circle: Other", oc)
    st.divider()
    if not alerts_df.empty:
        for _, row in alerts_df.head(20).iterrows():
            sev = row.get("ALERT_SEVERITY", "ANOMALY")
            st.markdown(f"""<div class="anomaly-alert"><strong>{sev}</strong> | <strong>{row['MACHINE_ID']}</strong> ({row['MACHINE_TYPE']}) | Zone: {row['LOCATION_ZONE']} | Health: {row['HEALTH_SCORE']} | Vibration: {row['RMS_VELOCITY']} | Temp: {row['SPINDLE_TEMP']}C | {row['ALERT_TIME']}</div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="normal-status"><strong>All Clear</strong></div>', unsafe_allow_html=True)

with tab5:
    st.subheader("Batch Processing Monitor")
    if not batch_df.empty:
        b1, b2, b3 = st.columns(3)
        b1.metric("Total Batches", len(batch_df))
        b2.metric("Avg Anomalies/Batch", f"{batch_df['ANOMALIES_FOUND'].mean():.0f}")
        b3.metric("Avg Latency", f"{batch_df['PROCESSING_TIME_MS'].mean():.0f} ms")
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(
            x=batch_df["BATCH_TIMESTAMP"], y=batch_df["ANOMALIES_FOUND"],
            name="Anomalies Found", mode="lines+markers",
            line=dict(color=ANOMALY_COLOR, width=2), marker=dict(size=5, color=ANOMALY_COLOR)
        ))
        fig_b.add_trace(go.Scatter(
            x=batch_df["BATCH_TIMESTAMP"], y=batch_df["PROCESSING_TIME_MS"],
            name="Processing Time (ms)", mode="lines",
            line=dict(color=ACCENT_BLUE, width=1.5, dash="dot"), yaxis="y2"
        ))
        styled_layout(fig_b, 400, title="Batch Anomalies & Processing Latency",
            xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            yaxis=dict(title="Anomalies Found", gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            yaxis2=dict(title="Processing Time (ms)", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
        st.plotly_chart(fig_b, use_container_width=True)
        fig_rt = px.line(batch_df, x="BATCH_TIMESTAMP", y="ANOMALY_RATE_PCT",
                         title="Anomaly Rate % per Batch", markers=True)
        fig_rt.update_traces(line_color=ACCENT_ORANGE, marker=dict(size=5, color=ACCENT_ORANGE))
        styled_layout(fig_rt, 350, xaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            yaxis=dict(gridcolor=GRID_COLOR, linecolor="#CBD5E0"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_FONT)))
        st.plotly_chart(fig_rt, use_container_width=True)

st.divider()
st.caption(f"Last refreshed: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} | Task running every 1 min")
