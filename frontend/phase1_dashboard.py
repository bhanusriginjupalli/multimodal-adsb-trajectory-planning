import os
import json
import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="ADS-B 4D Trajectory Prediction",
    page_icon="✈️",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DEMO_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "phase1_demo"
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_metadata():

    with open(
        os.path.join(
            DEMO_DIR,
            "metadata.json"
        ),
        "r"
    ) as f:

        return json.load(f)


@st.cache_data
def load_sample(name):

    path = os.path.join(
        DEMO_DIR,
        f"{name}.npz"
    )

    data = np.load(path)

    return {
        "history": data["history"],
        "actual": data["actual"],
        "gru": data["gru"],
        "bigru": data["bigru"],
        "gat": data["gat"]
    }


metadata = load_metadata()


# ============================================================
# HEADER
# ============================================================

st.title(
    "✈️ Multimodal 4D Aircraft Trajectory Prediction"
)

st.caption(
    "Historical ADS-B replay • 60-observation input • "
    "12-step future prediction"
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Simulation")

mode = st.sidebar.radio(
    "Visualization Mode",
    [
        "Model Comparison",
        "Representative Cases"
    ]
)


# ============================================================
# COMMON MAP FUNCTION
# ============================================================

def build_animation(
    history,
    actual,
    predictions,
    prediction_names,
    aircraft_name
):

    # --------------------------------------------------------
    # Display only last 20 historical points
    # --------------------------------------------------------

    HISTORY_DISPLAY = 20

    display_history = history[
        -HISTORY_DISPLAY:
    ]

    history_lat = display_history[:, 0]
    history_lon = display_history[:, 1]

    actual_lat = actual[:, 0]
    actual_lon = actual[:, 1]


    # --------------------------------------------------------
    # Prediction coordinates
    # --------------------------------------------------------

    prediction_arrays = []

    for prediction in predictions:

        prediction_arrays.append(
            prediction
        )


    # --------------------------------------------------------
    # Map center = prediction boundary
    # --------------------------------------------------------

    center_lat = history[-1, 0]
    center_lon = history[-1, 1]


    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    fig = go.Figure()


    # ========================================================
    # OBSERVED HISTORY
    # ========================================================

    fig.add_trace(
        go.Scattermap(
            lat=history_lat,
            lon=history_lon,
            mode="lines+markers",
            name="Observed ADS-B",
            line=dict(width=5),
            marker=dict(size=5)
        )
    )


    # ========================================================
    # ACTUAL FUTURE
    # ========================================================

    fig.add_trace(
        go.Scattermap(
            lat=[],
            lon=[],
            mode="lines+markers",
            name="Actual Future",
            line=dict(width=5),
            marker=dict(size=7)
        )
    )


    # ========================================================
    # MODEL PREDICTIONS
    # ========================================================

    for name, prediction in zip(
        prediction_names,
        prediction_arrays
    ):

        fig.add_trace(
            go.Scattermap(
                lat=[],
                lon=[],
                mode="lines+markers",
                name=name,
                line=dict(width=4),
                marker=dict(size=7)
            )
        )


    # ========================================================
    # AIRCRAFT
    # ========================================================

    fig.add_trace(
        go.Scattermap(
            lat=[history_lat[-1]],
            lon=[history_lon[-1]],
            mode="markers+text",
            name="Aircraft",
            text=["✈"],
            textposition="top right",
            marker=dict(size=18)
        )
    )


    # ========================================================
    # FRAMES
    # ========================================================

    frames = []


    # --------------------------------------------------------
    # HISTORY REPLAY
    # --------------------------------------------------------

    for t in range(len(display_history)):

        traces = [

            # History
            go.Scattermap(
                lat=history_lat[:t + 1],
                lon=history_lon[:t + 1]
            ),

            # Actual hidden
            go.Scattermap(
                lat=[],
                lon=[]
            )
        ]


        # Predictions hidden
        for _ in prediction_arrays:

            traces.append(
                go.Scattermap(
                    lat=[],
                    lon=[]
                )
            )


        # Aircraft
        traces.append(
            go.Scattermap(
                lat=[history_lat[t]],
                lon=[history_lon[t]]
            )
        )


        frames.append(
            go.Frame(
                name=f"history_{t}",
                data=traces
            )
        )


    # --------------------------------------------------------
    # FUTURE PREDICTION
    # --------------------------------------------------------

    for t in range(12):

        traces = [

            # Complete history
            go.Scattermap(
                lat=history_lat,
                lon=history_lon
            ),

            # Actual future
            go.Scattermap(
                lat=actual_lat[:t + 1],
                lon=actual_lon[:t + 1]
            )
        ]


        # Model predictions
        for prediction in prediction_arrays:

            traces.append(
                go.Scattermap(
                    lat=prediction[:t + 1, 0],
                    lon=prediction[:t + 1, 1]
                )
            )


        # Aircraft follows actual future
        traces.append(
            go.Scattermap(
                lat=[actual_lat[t]],
                lon=[actual_lon[t]]
            )
        )


        frames.append(
            go.Frame(
                name=f"future_{t}",
                data=traces
            )
        )


    fig.frames = frames


    # ========================================================
    # SLIDER
    # ========================================================

    slider_steps = []


    # History
    for t in range(len(display_history)):

        slider_steps.append(
            dict(
                label=str(t + 1),
                method="animate",
                args=[
                    [f"history_{t}"],
                    dict(
                        mode="immediate",
                        frame=dict(
                            duration=100,
                            redraw=True
                        ),
                        transition=dict(duration=0)
                    )
                ]
            )
        )


    # Future
    for t in range(12):

        slider_steps.append(
            dict(
                label=f"F{t + 1}",
                method="animate",
                args=[
                    [f"future_{t}"],
                    dict(
                        mode="immediate",
                        frame=dict(
                            duration=300,
                            redraw=True
                        ),
                        transition=dict(duration=0)
                    )
                ]
            )
        )


    # ========================================================
    # LAYOUT
    # ========================================================

    fig.update_layout(

        title=dict(
            text=(
                f"<b>Aircraft {aircraft_name}</b>"
                "<br>"
                "Historical ADS-B Replay → Future Prediction"
            ),
            x=0.5
        ),

        map=dict(
            style="open-street-map",
            center=dict(
                lat=center_lat,
                lon=center_lon
            ),
            zoom=8
        ),

        height=700,

        margin=dict(
            l=0,
            r=0,
            t=80,
            b=80
        ),

        sliders=[
            dict(
                active=len(display_history) - 1,
                x=0.15,
                y=0.02,
                len=0.70,

                currentvalue=dict(
                    prefix="Step: "
                ),

                steps=slider_steps
            )
        ],

        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.02,
                y=0.02,

                buttons=[

                    dict(
                        label="▶ PLAY",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(
                                    duration=250,
                                    redraw=True
                                ),
                                transition=dict(
                                    duration=100
                                ),
                                fromcurrent=True,
                                mode="immediate"
                            )
                        ]
                    ),

                    dict(
                        label="⏸ PAUSE",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(
                                    duration=0,
                                    redraw=False
                                ),
                                mode="immediate"
                            )
                        ]
                    )
                ]
            )
        ],

        legend=dict(
            orientation="h",
            y=0.08,
            x=0.5,
            xanchor="center"
        )
    )


    return fig


# ============================================================
# MODEL COMPARISON
# ============================================================

if mode == "Model Comparison":

    info = metadata["comparison"]

    data = load_sample("comparison")

    history = data["history"]
    actual = data["actual"]
    gru = data["gru"]
    bigru = data["bigru"]
    gat = data["gat"]


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    st.subheader(
        f"Aircraft {info['icao24']}"
    )

    st.caption(
        "Same 60-observation history → "
        "GRU vs BiGRU vs GAT + BiGRU + Attention"
    )


    # --------------------------------------------------------
    # Current aircraft state
    # --------------------------------------------------------

    last = history[-1]

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Latitude",
            f"{last[0]:.4f}°"
        )

    with c2:

        st.metric(
            "Longitude",
            f"{last[1]:.4f}°"
        )

    with c3:

        st.metric(
            "Altitude",
            f"{last[2]:,.0f} ft"
        )

    with c4:

        st.metric(
            "Velocity",
            f"{last[3]:.1f} m/s"
        )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    st.subheader("Model Performance")

    metrics = info["metrics"]

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("### GRU")

        st.metric(
            "ADE",
            f"{metrics['gru_ade']:.2f} km"
        )

        st.metric(
            "FDE",
            f"{metrics['gru_fde']:.2f} km"
        )

    with c2:

        st.markdown("### BiGRU")

        st.metric(
            "ADE",
            f"{metrics['bigru_ade']:.2f} km"
        )

        st.metric(
            "FDE",
            f"{metrics['bigru_fde']:.2f} km"
        )

    with c3:

        st.markdown("### GAT + BiGRU")

        st.metric(
            "ADE",
            f"{metrics['gat_ade']:.2f} km"
        )

        st.metric(
            "FDE",
            f"{metrics['gat_fde']:.2f} km"
        )


    # --------------------------------------------------------
    # Animated map
    # --------------------------------------------------------

    st.subheader(
        "Live Historical Replay"
    )

    fig = build_animation(
        history,
        actual,
        [
            gru,
            bigru,
            gat
        ],
        [
            "GRU Prediction",
            "BiGRU Prediction",
            "GAT + BiGRU Prediction"
        ],
        info["icao24"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.info(
        "The animation replays real ADS-B observations. "
        "At the prediction boundary, the trained models "
        "generate a 12-step future trajectory and the "
        "recorded future is revealed for comparison."
    )


# ============================================================
# REPRESENTATIVE CASES
# ============================================================

else:

    st.subheader(
        "Representative Real-Data Cases"
    )

    case = st.selectbox(
        "Select model case",
        [
            "GRU — ad935b",
            "BiGRU — 3949ea",
            "GAT — acb0fc"
        ]
    )


    # --------------------------------------------------------
    # Select dataset
    # --------------------------------------------------------

    if case.startswith("GRU"):

        name = "gru"
        model_name = "GRU"
        prediction_key = "gru"

    elif case.startswith("BiGRU"):

        name = "bigru"
        model_name = "BiGRU"
        prediction_key = "bigru"

    else:

        name = "gat"
        model_name = "GAT + BiGRU + Attention"
        prediction_key = "gat"


    info = metadata[name]

    data = load_sample(name)

    history = data["history"]
    actual = data["actual"]
    prediction = data[prediction_key]


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    if model_name == "GRU":

        ade = info["metrics"]["gru_ade"]
        fde = info["metrics"]["gru_fde"]

    elif model_name == "BiGRU":

        ade = info["metrics"]["bigru_ade"]
        fde = info["metrics"]["bigru_fde"]

    else:

        ade = info["metrics"]["gat_ade"]
        fde = info["metrics"]["gat_fde"]


    # --------------------------------------------------------
    # Metrics row
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Aircraft",
            info["icao24"]
        )

    with c2:

        st.metric(
            "Prediction Horizon",
            "120 sec"
        )

    with c3:

        st.metric(
            "ADE",
            f"{ade:.2f} km"
        )

    with c4:

        st.metric(
            "FDE",
            f"{fde:.2f} km"
        )


    # --------------------------------------------------------
    # Animated map
    # --------------------------------------------------------

    fig = build_animation(
        history,
        actual,
        [prediction],
        [f"{model_name} Prediction"],
        info["icao24"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    if model_name == "GRU":

        st.success(
            f"Representative GRU case: "
            f"ADE = {ade:.2f} km, "
            f"FDE = {fde:.2f} km."
        )

    elif model_name == "GAT + BiGRU + Attention":

        st.success(
            f"Representative GAT case: "
            f"ADE = {ade:.2f} km, "
            f"FDE = {fde:.2f} km."
        )

    else:

        st.warning(
            f"Representative BiGRU failure case: "
            f"ADE = {ade:.2f} km, "
            f"FDE = {fde:.2f} km."
        )