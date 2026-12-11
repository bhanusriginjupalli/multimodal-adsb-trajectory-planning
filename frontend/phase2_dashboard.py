import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ADS-B 4D Trajectory Intelligence",
    page_icon="✈️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = BASE_DIR / "data" / "processed" / "trajectories" / "adsb_cleaned.csv"
DEMO_DIR = BASE_DIR / "outputs" / "phase2_demo"
DFT_DEMO_PATH = DEMO_DIR / "dft_demo.npz"
FLIGHT_PREDICTIONS_PATH = DEMO_DIR / "flight_predictions.npz"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL RESULTS - HELD-OUT TEST SET
# ============================================================

MODEL_RESULTS = pd.DataFrame(
    [
        {
            "Model": "GRU",
            "Latitude MAE (°)": 0.136385,
            "Longitude MAE (°)": 0.608044,
            "Altitude MAE (ft)": 418.9404,
            "Latitude RMSE (°)": 0.254531,
            "Longitude RMSE (°)": 0.957928,
            "Altitude RMSE (ft)": 1798.7683,
            "ADE (km)": 57.502583,
            "FDE (km)": 56.644047,
        },
        {
            "Model": "GRU + FFT",
            "Latitude MAE (°)": 0.136838,
            "Longitude MAE (°)": 0.565999,
            "Altitude MAE (ft)": 412.2401,
            "Latitude RMSE (°)": 0.254109,
            "Longitude RMSE (°)": 0.938446,
            "Altitude RMSE (ft)": 1796.5872,
            "ADE (km)": 54.115913,
            "FDE (km)": 53.721882,
        },
        {
            "Model": "GRU + GAT + FFT",
            "Latitude MAE (°)": 0.135479,
            "Longitude MAE (°)": 0.541850,
            "Altitude MAE (ft)": 403.7137,
            "Latitude RMSE (°)": 0.252554,
            "Longitude RMSE (°)": 0.913678,
            "Altitude RMSE (ft)": 1796.1033,
            "ADE (km)": 52.132866,
            "FDE (km)": 52.139004,
        },
        {
            "Model": "GRU + GAT + DFT-FreMLP-IDFT",
            "Latitude MAE (°)": 0.086460,
            "Longitude MAE (°)": 0.277717,
            "Altitude MAE (ft)": 378.8670,
            "Latitude RMSE (°)": 0.203258,
            "Longitude RMSE (°)": 0.741866,
            "Altitude RMSE (ft)": 1795.5260,
            "ADE (km)": 27.553623,
            "FDE (km)": 28.630070,
        },
    ]
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading cleaned ADS-B trajectories...")
def load_adsb_data(path_string):
    df = pd.read_csv(path_string)

    required = {
        "trajectory_id", "icao24", "time", "lat", "lon",
        "altitude_ft", "velocity"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"ADS-B file is missing columns: {sorted(missing)}")

    df = df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    for col in ["lat", "lon", "altitude_ft", "velocity"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "lat", "lon"])
    df = df[
        df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
    ]
    df["time"] = df["time"].astype("int64")
    df["icao24"] = df["icao24"].astype(str)
    df = df.sort_values("time").reset_index(drop=True)
    return df


@st.cache_data(show_spinner="Loading prediction example...")
def load_dft_demo(path_string):
    data = np.load(path_string)
    return {key: data[key] for key in data.files}


@st.cache_data(show_spinner="Loading flight prediction library...")
def load_flight_predictions(path_string):
    data = np.load(path_string, allow_pickle=False)
    return {key: data[key] for key in data.files}


def format_timestamp(unix_time):
    return pd.to_datetime(unix_time, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")


# ============================================================
# HEADER AND NAVIGATION
# ============================================================

st.title("✈️ ADS-B 4D Aircraft Trajectory Intelligence")
st.caption(
    "Historical ADS-B traffic replay • Multimodal trajectory prediction "
    "• Frequency-domain model comparison"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🛰️ Live Traffic Replay",
        "🔮 Trajectory Prediction",
        "📊 Model Comparison",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Data source: cleaned ADS-B trajectory dataset")
st.sidebar.caption("Traffic view is a historical replay, not a live external feed.")


# ============================================================
# PAGE 1 - TRAFFIC REPLAY
# ============================================================

if page == "🛰️ Live Traffic Replay":
    st.header("🛰️ Multi-Aircraft Traffic Monitor")
    st.caption(
        "Replay the recorded ADS-B traffic snapshots. Move through time to "
        "watch aircraft positions and their historical trails."
    )

    if not CSV_PATH.exists():
        st.error(f"Could not find the cleaned ADS-B dataset:\n{CSV_PATH}")
        st.stop()

    try:
        df = load_adsb_data(str(CSV_PATH))
    except Exception as exc:
        st.exception(exc)
        st.stop()

    timestamps = np.sort(df["time"].unique())
    if len(timestamps) == 0:
        st.error("No valid timestamps were found in the ADS-B dataset.")
        st.stop()

    if "traffic_frame" not in st.session_state:
        st.session_state.traffic_frame = 0

    st.sidebar.subheader("Replay controls")
    autoplay = st.sidebar.checkbox("Play replay automatically", value=False)
    if autoplay:
        if st_autorefresh is None:
            st.sidebar.warning(
                "Install streamlit-autorefresh to enable automatic playback."
            )
        else:
            st_autorefresh(interval=1000, key="traffic_autorefresh")
            st.session_state.traffic_frame = (
                st.session_state.traffic_frame + 1
            ) % len(timestamps)

    frame_index = st.sidebar.slider(
        "Time frame",
        min_value=0,
        max_value=len(timestamps) - 1,
        value=min(st.session_state.traffic_frame, len(timestamps) - 1),
        key="traffic_frame_slider",
    )
    st.session_state.traffic_frame = frame_index

    selected_time = int(timestamps[frame_index])
    current = df[df["time"] == selected_time].copy()

    if current.empty:
        st.warning("No aircraft records at this timestamp.")
        st.stop()

    current = current.drop_duplicates(subset=["icao24"], keep="last")

    aircraft_ids = sorted(current["icao24"].unique().tolist())
    selected_aircraft = st.sidebar.selectbox(
        "Highlight aircraft",
        aircraft_ids,
        index=0,
    )

    selected_trail = (
        df[(df["icao24"] == selected_aircraft) & (df["time"] <= selected_time)]
        .sort_values("time")
        .tail(60)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Aircraft in frame", f"{len(current):,}")
    c2.metric("Recorded frames", f"{len(timestamps):,}")
    c3.metric("Selected aircraft", selected_aircraft)
    c4.metric("Replay timestamp", format_timestamp(selected_time))

    fig = go.Figure()

    # All aircraft at the selected timestamp
    fig.add_trace(
        go.Scattermap(
            lat=current["lat"],
            lon=current["lon"],
            mode="markers",
            name="Aircraft",
            marker=dict(size=7, opacity=0.65),
            customdata=np.column_stack(
                [
                    current["icao24"],
                    current["altitude_ft"].fillna(0),
                    current["velocity"].fillna(0),
                ]
            ),
            hovertemplate=(
                "ICAO: %{customdata[0]}<br>"
                "Altitude: %{customdata[1]:,.0f} ft<br>"
                "Velocity: %{customdata[2]:.1f} m/s<br>"
                "Lat: %{lat:.4f}<br>Lon: %{lon:.4f}<extra></extra>"
            ),
        )
    )

    # Highlighted aircraft trail
    if not selected_trail.empty:
        fig.add_trace(
            go.Scattermap(
                lat=selected_trail["lat"],
                lon=selected_trail["lon"],
                mode="lines+markers",
                name=f"{selected_aircraft} trail",
                line=dict(width=4),
                marker=dict(size=5),
            )
        )

        latest = selected_trail.iloc[-1]
        fig.add_trace(
            go.Scattermap(
                lat=[latest["lat"]],
                lon=[latest["lon"]],
                mode="markers+text",
                name="Selected aircraft",
                text=[f"✈ {selected_aircraft}"],
                textposition="top right",
                marker=dict(size=17),
                hovertemplate=(
                    f"ICAO: {selected_aircraft}<br>"
                    f"Altitude: {latest['altitude_ft']:,.0f} ft<br>"
                    f"Velocity: {latest['velocity']:.1f} m/s"
                    "<extra></extra>"
                ),
            )
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Latitude", f"{latest['lat']:.4f}°")
        m2.metric("Longitude", f"{latest['lon']:.4f}°")
        m3.metric("Altitude", f"{latest['altitude_ft']:,.0f} ft")

    center_lat = float(current["lat"].mean())
    center_lon = float(current["lon"].mean())

    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=2,
        ),
        height=650,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=0.01, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Showing {len(current):,} aircraft at {format_timestamp(selected_time)}. "
        "The highlighted trail contains up to the last 60 recorded observations."
    )


# ============================================================
# PAGE 2 - TRAJECTORY PREDICTION
# ============================================================

elif page == "🔮 Trajectory Prediction":
    st.header("🔮 12-Step Aircraft Trajectory Prediction")
    st.caption(
        "Choose an aircraft from the held-out test flights and compare its "
        "observed history, actual future, GRU forecast, and DFT-enhanced forecast."
    )

    if not FLIGHT_PREDICTIONS_PATH.exists():
        st.warning(
            "The multi-flight prediction library has not been exported yet. "
            "Run the notebook export cell for flight_predictions.npz, then "
            "restart or refresh this dashboard."
        )
        st.code("outputs/phase2_demo/flight_predictions.npz", language="text")
        st.stop()

    try:
        flight_data = load_flight_predictions(str(FLIGHT_PREDICTIONS_PATH))
        flight_ids = flight_data["flight_ids"].astype(str)
        histories = flight_data["history"]
        actual_all = flight_data["actual"]
        gru_all = flight_data["gru"]
        dft_all = flight_data["dft"]
        flight_times = flight_data["timestamp"] if "timestamp" in flight_data else None
    except Exception as exc:
        st.error(f"Could not read multi-flight predictions: {exc}")
        st.stop()

    if len(flight_ids) == 0:
        st.error("The exported prediction library contains no flights.")
        st.stop()

    selected_flight = st.selectbox(
        "Choose flight (ICAO24)",
        options=list(range(len(flight_ids))),
        format_func=lambda i: flight_ids[i],
        help="Only flights represented in the held-out test set are listed.",
    )

    history = histories[selected_flight]
    actual = actual_all[selected_flight]
    gru_prediction = gru_all[selected_flight]
    dft_prediction = dft_all[selected_flight]
    last = history[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected flight", flight_ids[selected_flight])
    c2.metric("Current latitude", f"{last[0]:.4f}°")
    c3.metric("Current longitude", f"{last[1]:.4f}°")
    c4.metric("Current altitude", f"{last[2]:,.0f} ft")

    if flight_times is not None:
        st.caption(f"Forecast origin: {format_timestamp(int(flight_times[selected_flight]))}")
    st.caption("Forecast horizon: 12 steps (approximately 120 seconds at 10-second sampling)")

    st.subheader("Observed history and predicted trajectories")
    fig = go.Figure()
    fig.add_trace(
        go.Scattermap(
            lat=history[:, 0], lon=history[:, 1], mode="lines+markers",
            name="Observed ADS-B history", line=dict(width=4), marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=actual[:, 0], lon=actual[:, 1], mode="lines+markers",
            name="Actual future", line=dict(width=4), marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=gru_prediction[:, 0], lon=gru_prediction[:, 1], mode="lines+markers",
            name="Standalone GRU", line=dict(width=3), marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=dft_prediction[:, 0], lon=dft_prediction[:, 1], mode="lines+markers",
            name="GRU + GAT + DFT-FreMLP-IDFT", line=dict(width=4), marker=dict(size=7),
        )
    )
    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=float(last[0]), lon=float(last[1])),
            zoom=5,
        ),
        height=650,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=0.01, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Each selectable flight has a precomputed prediction from the same "
        "held-out test split. The model comparison page reports aggregate "
        "metrics across the full held-out test set."
    )

    with st.expander("View forecast coordinates"):
        forecast_table = pd.DataFrame(
            {
                "Step": np.arange(1, len(actual) + 1),
                "Actual latitude": actual[:, 0],
                "Actual longitude": actual[:, 1],
                "GRU latitude": gru_prediction[:, 0],
                "GRU longitude": gru_prediction[:, 1],
                "DFT latitude": dft_prediction[:, 0],
                "DFT longitude": dft_prediction[:, 1],
                "Actual altitude (ft)": actual[:, 2],
                "DFT altitude (ft)": dft_prediction[:, 2],
            }
        )
        st.dataframe(forecast_table, use_container_width=True, hide_index=True)


# PAGE 3 - MODEL COMPARISON
# ============================================================

else:
    st.header("📊 Frequency and Multimodal Model Comparison")
    st.caption(
        "Held-out test-set metrics. All four models were evaluated on the "
        "same test windows using inverse-scaled targets."
    )

    best = MODEL_RESULTS.loc[
        MODEL_RESULTS["ADE (km)"].idxmin()
    ]

    c1, c2, c3 = st.columns(3)
    c1.metric("Best model", "GRU + GAT + DFT")
    c2.metric("Best ADE", f"{best['ADE (km)']:.2f} km", "-52.08% vs GRU")
    c3.metric("Best FDE", f"{best['FDE (km)']:.2f} km", "-49.46% vs GRU")

    st.subheader("Overall test-set results")
    st.dataframe(
        MODEL_RESULTS,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Horizontal trajectory error")
    error_choice = st.selectbox(
        "Select metric",
        ["ADE (km)", "FDE (km)", "Longitude MAE (°)", "Latitude MAE (°)"],
    )

    chart_df = MODEL_RESULTS[["Model", error_choice]].set_index("Model")
    st.bar_chart(chart_df)

    st.subheader("Improvement over standalone GRU")

    baseline = MODEL_RESULTS.iloc[0]
    improvement_rows = []
    for _, row in MODEL_RESULTS.iterrows():
        improvement_rows.append(
            {
                "Model": row["Model"],
                "ADE reduction vs GRU (%)": (
                    (baseline["ADE (km)"] - row["ADE (km)"])
                    / baseline["ADE (km)"] * 100
                ),
                "FDE reduction vs GRU (%)": (
                    (baseline["FDE (km)"] - row["FDE (km)"])
                    / baseline["FDE (km)"] * 100
                ),
                "Longitude MAE reduction (%)": (
                    (baseline["Longitude MAE (°)"] - row["Longitude MAE (°)"])
                    / baseline["Longitude MAE (°)"] * 100
                ),
            }
        )

    improvement_df = pd.DataFrame(improvement_rows)
    st.dataframe(
        improvement_df.round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Interpretation")
    st.markdown(
        """
        - The **GRU + FFT** residual branch improves ADE and FDE over the
          standalone GRU.
        - Adding **GAT** produces a further improvement in horizontal
          trajectory error.
        - The **DFT–FreMLP–IDFT** model currently has the lowest measured
          latitude, longitude, altitude MAE, ADE, and FDE.
        - Altitude RMSE changes only slightly, so large altitude errors
          remain an area for further investigation.
        """
    )

    st.warning(
        "These are the current measured test results. Treat them as final "
        "research results only after the checkpoint, data-alignment, and "
        "GAT training-provenance audits are complete."
    )

st.sidebar.divider()
st.sidebar.caption("FYP • Multimodal Spatio-Temporal Graph Learning")
