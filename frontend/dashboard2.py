# ============================================================
# PHASE 1 - ADS-B 4D AIRCRAFT TRAJECTORY DASHBOARD
# ============================================================
#
# Real ADS-B historical replay
# Multi-aircraft traffic monitoring
# GRU / BiGRU / GAT trajectory prediction
# Actual-vs-predicted trajectory comparison
#
# Run:
#     streamlit run frontend/phase1_dashboard.py
#
# ============================================================


import os
import json
import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ADS-B 4D Trajectory Planning",
    page_icon="✈️",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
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

TRAFFIC_DIR = os.path.join(
    DEMO_DIR,
    "traffic"
)

PREDICTION_DIR = os.path.join(
    DEMO_DIR,
    "traffic_predictions"
)


# ============================================================
# CONSTANTS
# ============================================================

TRAFFIC_AIRCRAFT = [
    "7c6ddf",
    "7c5302",
    "7c5322"
]

HISTORY_DISPLAY = 20
PREDICTION_STEPS = 12


# ============================================================
# FILE VALIDATION
# ============================================================

def check_required_files():

    required_files = [

        os.path.join(
            TRAFFIC_DIR,
            "metadata.json"
        ),

        os.path.join(
            TRAFFIC_DIR,
            "7c6ddf.npy"
        ),

        os.path.join(
            TRAFFIC_DIR,
            "7c5302.npy"
        ),

        os.path.join(
            TRAFFIC_DIR,
            "7c5322.npy"
        ),

        os.path.join(
            PREDICTION_DIR,
            "7c6ddf.npz"
        ),

        os.path.join(
            PREDICTION_DIR,
            "7c5302.npz"
        ),

        os.path.join(
            PREDICTION_DIR,
            "7c5322.npz"
        )
    ]

    missing = [
        path
        for path in required_files
        if not os.path.exists(path)
    ]

    return missing


missing_files = check_required_files()


if missing_files:

    st.error(
        "Some Phase 1 demo files are missing."
    )

    st.write(
        "Run the notebook export cells first."
    )

    st.code(
        "\n".join(missing_files)
    )

    st.stop()


# ============================================================
# DATA LOADERS
# ============================================================

@st.cache_data
def load_traffic_metadata():

    path = os.path.join(
        TRAFFIC_DIR,
        "metadata.json"
    )

    with open(
        path,
        "r"
    ) as f:

        return json.load(f)


@st.cache_data
def load_traffic_histories():

    histories = {}

    for icao in TRAFFIC_AIRCRAFT:

        path = os.path.join(
            TRAFFIC_DIR,
            f"{icao}.npy"
        )

        histories[icao] = np.load(
            path
        )

    return histories


@st.cache_data
def load_prediction(icao):

    path = os.path.join(
        PREDICTION_DIR,
        f"{icao}.npz"
    )

    data = np.load(path)

    return {
        "history": data["history"],
        "actual": data["actual"],
        "gru": data["gru"],
        "bigru": data["bigru"],
        "gat": data["gat"]
    }


@st.cache_data
def load_evaluation_metadata():

    path = os.path.join(
        DEMO_DIR,
        "metadata.json"
    )

    if not os.path.exists(path):

        return {}

    with open(
        path,
        "r"
    ) as f:

        return json.load(f)


# ============================================================
# LOAD DATA
# ============================================================

traffic_metadata = load_traffic_metadata()

traffic_histories = load_traffic_histories()

evaluation_metadata = load_evaluation_metadata()


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2
):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2.0) ** 2
        +
        np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2.0) ** 2
    )

    c = 2.0 * np.arcsin(
        np.sqrt(
            np.clip(
                a,
                0,
                1
            )
        )
    )

    return 6371.0 * c


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_ade_fde(
    actual,
    prediction
):

    distances = haversine_km(
        actual[:, 0],
        actual[:, 1],
        prediction[:, 0],
        prediction[:, 1]
    )

    ade = float(
        np.mean(distances)
    )

    fde = float(
        distances[-1]
    )

    return ade, fde


# ============================================================
# HEADER
# ============================================================

st.title(
    "✈️ ADS-B 4D Aircraft Trajectory Monitoring"
)

st.caption(
    "Real ADS-B historical replay • "
    "Multi-aircraft monitoring • "
    "4D trajectory prediction"
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "System Navigation"
)

page = st.sidebar.radio(
    "System View",
    [
        "🛰️ Traffic Monitor",
        "🔮 Trajectory Prediction",
        "📊 Model Evaluation"
    ]
)


# ============================================================
# ============================================================
# PAGE 1 — MULTI-AIRCRAFT TRAFFIC MONITOR
# ============================================================
# ============================================================

if page == "🛰️ Traffic Monitor":

    st.header(
        "🛰️ Multi-Aircraft Traffic Monitor"
    )

    st.caption(
        "Real historical ADS-B traffic replay"
    )


    # ========================================================
    # ACTIVE AIRCRAFT CARDS
    # ========================================================

    st.subheader(
        "Active Aircraft"
    )

    cols = st.columns(
        len(TRAFFIC_AIRCRAFT)
    )


    for col, icao in zip(
        cols,
        TRAFFIC_AIRCRAFT
    ):

        history = traffic_histories[icao]

        current = history[-1]

        with col:

            st.metric(
                f"✈ {icao}",
                f"{current[2]:,.0f} ft"
            )

            st.caption(
                f"Latitude: {current[0]:.4f}°"
            )

            st.caption(
                f"Longitude: {current[1]:.4f}°"
            )

            st.caption(
                f"Velocity: {current[3]:.1f} m/s"
            )


    # ========================================================
    # TRAFFIC MAP
    # ========================================================

    st.subheader(
        "ADS-B Historical Traffic Replay"
    )

    fig = go.Figure()


    # --------------------------------------------------------
    # INITIAL TRACES
    # --------------------------------------------------------

    for icao in TRAFFIC_AIRCRAFT:

        history = traffic_histories[icao]

        visible = history[
            -HISTORY_DISPLAY:
        ]


        # ----------------------------------------------------
        # Trail
        # ----------------------------------------------------

        fig.add_trace(
            go.Scattermap(
                lat=visible[:, 0],
                lon=visible[:, 1],
                mode="lines",
                name=f"{icao} Trail",
                line=dict(
                    width=4
                )
            )
        )


        # ----------------------------------------------------
        # Aircraft
        # ----------------------------------------------------

        fig.add_trace(
            go.Scattermap(
                lat=[visible[-1, 0]],
                lon=[visible[-1, 1]],
                mode="markers+text",
                name=icao,
                text=[
                    f"✈ {icao}"
                ],
                textposition="top right",
                marker=dict(
                    size=18
                )
            )
        )


    # ========================================================
    # TRAFFIC ANIMATION FRAMES
    # ========================================================

    traffic_frames = []


    for t in range(
        HISTORY_DISPLAY
    ):

        frame_data = []


        for icao in TRAFFIC_AIRCRAFT:

            visible = traffic_histories[
                icao
            ][-HISTORY_DISPLAY:]


            # ------------------------------------------------
            # Moving trail
            # ------------------------------------------------

            frame_data.append(
                go.Scattermap(
                    lat=visible[
                        :t + 1,
                        0
                    ],
                    lon=visible[
                        :t + 1,
                        1
                    ]
                )
            )


            # ------------------------------------------------
            # Moving aircraft
            # ------------------------------------------------

            frame_data.append(
                go.Scattermap(
                    lat=[
                        visible[t, 0]
                    ],
                    lon=[
                        visible[t, 1]
                    ]
                )
            )


        traffic_frames.append(
            go.Frame(
                name=f"traffic_{t}",
                data=frame_data
            )
        )


    fig.frames = traffic_frames


    # ========================================================
    # TRAFFIC SLIDER
    # ========================================================

    traffic_slider_steps = []


    for t in range(
        HISTORY_DISPLAY
    ):

        traffic_slider_steps.append(
            dict(
                label=f"T{t + 1}",

                method="animate",

                args=[
                    [f"traffic_{t}"],

                    {
                        "mode": "immediate",

                        "frame": {
                            "duration": 300,
                            "redraw": True
                        },

                        "transition": {
                            "duration": 100
                        }
                    }
                ]
            )
        )


    # ========================================================
    # TRAFFIC MAP CENTER
    # ========================================================

    all_positions = np.concatenate(
        [
            traffic_histories[
                icao
            ][-HISTORY_DISPLAY:]
            for icao in TRAFFIC_AIRCRAFT
        ],
        axis=0
    )


    center_lat = float(
        np.mean(
            all_positions[:, 0]
        )
    )

    center_lon = float(
        np.mean(
            all_positions[:, 1]
        )
    )


    # ========================================================
    # TRAFFIC MAP LAYOUT
    # ========================================================

    fig.update_layout(

        map=dict(

            style="open-street-map",

            center=dict(
                lat=center_lat,
                lon=center_lon
            ),

            zoom=7
        ),

        height=700,

        margin=dict(
            l=0,
            r=0,
            t=30,
            b=90
        ),

        sliders=[
            dict(

                active=HISTORY_DISPLAY - 1,

                x=0.15,
                y=0.02,
                len=0.70,

                currentvalue=dict(
                    prefix="Replay: "
                ),

                steps=traffic_slider_steps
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

                            {
                                "frame": {
                                    "duration": 350,
                                    "redraw": True
                                },

                                "transition": {
                                    "duration": 100
                                },

                                "fromcurrent": True,

                                "mode": "immediate"
                            }
                        ]
                    ),

                    dict(
                        label="⏸ PAUSE",

                        method="animate",

                        args=[
                            [None],

                            {
                                "frame": {
                                    "duration": 0,
                                    "redraw": False
                                },

                                "mode": "immediate"
                            }
                        ]
                    ),

                    dict(
                        label="↻ RESET",

                        method="animate",

                        args=[
                            ["traffic_0"],

                            {
                                "frame": {
                                    "duration": 0,
                                    "redraw": True
                                },

                                "mode": "immediate"
                            }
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


    # ========================================================
    # DISPLAY
    # ========================================================

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.success(
        "Monitoring 3 real ADS-B aircraft."
    )

    st.caption(
        "Aircraft positions are replayed from the "
        "held-out ADS-B trajectories."
    )


# ============================================================
# ============================================================
# PAGE 2 — TRAJECTORY PREDICTION
# ============================================================
# ============================================================

elif page == "🔮 Trajectory Prediction":

    st.header(
        "🔮 Predictive 4D Trajectory"
    )

    st.caption(
        "60 ADS-B observations → "
        "12 future prediction steps"
    )


    # ========================================================
    # AIRCRAFT SELECTOR
    # ========================================================

    aircraft = st.selectbox(
        "Select Aircraft",

        TRAFFIC_AIRCRAFT
    )


    # ========================================================
    # LOAD SELECTED AIRCRAFT
    # ========================================================

    data = load_prediction(
        aircraft
    )


    history = data["history"]

    actual = data["actual"]

    gru = data["gru"]

    bigru = data["bigru"]

    gat = data["gat"]


    # ========================================================
    # CURRENT AIRCRAFT STATE
    # ========================================================

    current = history[-1]


    st.subheader(
        f"Aircraft {aircraft}"
    )


    state_cols = st.columns(4)


    with state_cols[0]:

        st.metric(
            "Latitude",
            f"{current[0]:.4f}°"
        )


    with state_cols[1]:

        st.metric(
            "Longitude",
            f"{current[1]:.4f}°"
        )


    with state_cols[2]:

        st.metric(
            "Altitude",
            f"{current[2]:,.0f} ft"
        )


    with state_cols[3]:

        st.metric(
            "Velocity",
            f"{current[3]:.1f} m/s"
        )


    # ========================================================
    # MODEL SELECTION
    # ========================================================

    selected_models = st.multiselect(

        "Models to display",

        [
            "GRU",
            "BiGRU",
            "GAT + BiGRU + Attention"
        ],

        default=[
            "GRU",
            "BiGRU",
            "GAT + BiGRU + Attention"
        ]
    )


    # ========================================================
    # MODEL ARRAY LIST
    # ========================================================

    model_arrays = []


    if "GRU" in selected_models:

        model_arrays.append(
            (
                "GRU Prediction",
                gru
            )
        )


    if "BiGRU" in selected_models:

        model_arrays.append(
            (
                "BiGRU Prediction",
                bigru
            )
        )


    if "GAT + BiGRU + Attention" in selected_models:

        model_arrays.append(
            (
                "GAT + BiGRU + Attention",
                gat
            )
        )


    # ========================================================
    # MAP
    # ========================================================

    st.subheader(
        "Animated Trajectory Prediction"
    )


    fig = go.Figure()


    # ========================================================
    # OBSERVED HISTORY
    # ========================================================

    history_display = history[
        -HISTORY_DISPLAY:
    ]


    fig.add_trace(
        go.Scattermap(

            lat=history_display[:, 0],

            lon=history_display[:, 1],

            mode="lines+markers",

            name="Observed ADS-B",

            line=dict(
                width=5
            ),

            marker=dict(
                size=5
            )
        )
    )


    # ========================================================
    # ACTUAL FUTURE INITIAL TRACE
    # ========================================================

    fig.add_trace(
        go.Scattermap(

            lat=[],

            lon=[],

            mode="lines+markers",

            name="Actual Future",

            line=dict(
                width=5
            ),

            marker=dict(
                size=7
            )
        )
    )


    # ========================================================
    # MODEL INITIAL TRACES
    # ========================================================

    for name, prediction in model_arrays:

        fig.add_trace(
            go.Scattermap(

                lat=[],

                lon=[],

                mode="lines+markers",

                name=name,

                line=dict(
                    width=4
                ),

                marker=dict(
                    size=7
                )
            )
        )


    # ========================================================
    # AIRCRAFT MARKER
    # ========================================================

    fig.add_trace(
        go.Scattermap(

            lat=[
                history_display[-1, 0]
            ],

            lon=[
                history_display[-1, 1]
            ],

            mode="markers+text",

            name="Aircraft",

            text=[
                f"✈ {aircraft}"
            ],

            textposition="top right",

            marker=dict(
                size=18
            )
        )
    )


    # ========================================================
    # BUILD PREDICTION FRAMES
    # ========================================================

    prediction_frames = []


    # ========================================================
    # HISTORY REPLAY FRAMES
    # ========================================================

    for t in range(
        len(history_display)
    ):

        frame_data = []


        # ----------------------------------------------------
        # Observed trajectory
        # ----------------------------------------------------

        frame_data.append(
            go.Scattermap(

                lat=history_display[
                    :t + 1,
                    0
                ],

                lon=history_display[
                    :t + 1,
                    1
                ]
            )
        )


        # ----------------------------------------------------
        # Hide actual future
        # ----------------------------------------------------

        frame_data.append(
            go.Scattermap(
                lat=[],
                lon=[]
            )
        )


        # ----------------------------------------------------
        # Hide predictions
        # ----------------------------------------------------

        for _name, _prediction in model_arrays:

            frame_data.append(
                go.Scattermap(
                    lat=[],
                    lon=[]
                )
            )


        # ----------------------------------------------------
        # Aircraft
        # ----------------------------------------------------

        frame_data.append(
            go.Scattermap(

                lat=[
                    history_display[
                        t,
                        0
                    ]
                ],

                lon=[
                    history_display[
                        t,
                        1
                    ]
                ]
            )
        )


        prediction_frames.append(
            go.Frame(

                name=f"history_{t}",

                data=frame_data
            )
        )


    # ========================================================
    # FUTURE PREDICTION FRAMES
    # ========================================================

    for t in range(
        PREDICTION_STEPS
    ):

        frame_data = []


        # ----------------------------------------------------
        # Complete observed history
        # ----------------------------------------------------

        frame_data.append(
            go.Scattermap(

                lat=history_display[:, 0],

                lon=history_display[:, 1]
            )
        )


        # ----------------------------------------------------
        # Actual future
        # --------------------------------------------------------

        frame_data.append(
            go.Scattermap(

                lat=actual[
                    :t + 1,
                    0
                ],

                lon=actual[
                    :t + 1,
                    1
                ]
            )
        )


        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        for _name, prediction in model_arrays:

            frame_data.append(
                go.Scattermap(

                    lat=prediction[
                        :t + 1,
                        0
                    ],

                    lon=prediction[
                        :t + 1,
                        1
                    ]
                )
            )


        # ----------------------------------------------------
        # Aircraft marker
        # ----------------------------------------------------

        frame_data.append(
            go.Scattermap(

                lat=[
                    actual[t, 0]
                ],

                lon=[
                    actual[t, 1]
                ]
            )
        )


        prediction_frames.append(
            go.Frame(

                name=f"future_{t}",

                data=frame_data
            )
        )


    fig.frames = prediction_frames


    # ========================================================
    # SLIDER
    # ========================================================

    slider_steps = []


    # --------------------------------------------------------
    # History steps
    # --------------------------------------------------------

    for t in range(
        len(history_display)
    ):

        slider_steps.append(

            dict(

                label=f"H{t + 1}",

                method="animate",

                args=[
                    [f"history_{t}"],

                    {
                        "mode": "immediate",

                        "frame": {
                            "duration": 180,
                            "redraw": True
                        },

                        "transition": {
                            "duration": 0
                        }
                    }
                ]
            )
        )


    # --------------------------------------------------------
    # Future steps
    # --------------------------------------------------------

    for t in range(
        PREDICTION_STEPS
    ):

        slider_steps.append(

            dict(

                label=f"F{t + 1}",

                method="animate",

                args=[
                    [f"future_{t}"],

                    {
                        "mode": "immediate",

                        "frame": {
                            "duration": 500,
                            "redraw": True
                        },

                        "transition": {
                            "duration": 100
                        }
                    }
                ]
            )
        )


    # ========================================================
    # MAP BOUNDS
    # ========================================================

    all_coordinates = [
        history_display[:, :2],
        actual[:, :2],
        gru[:, :2],
        bigru[:, :2],
        gat[:, :2]
    ]


    all_coordinates = np.concatenate(
        all_coordinates,
        axis=0
    )


    min_lat = float(
        np.min(
            all_coordinates[:, 0]
        )
    )

    max_lat = float(
        np.max(
            all_coordinates[:, 0]
        )
    )

    min_lon = float(
        np.min(
            all_coordinates[:, 1]
        )
    )

    max_lon = float(
        np.max(
            all_coordinates[:, 1]
        )
    )


    center_lat = (
        min_lat + max_lat
    ) / 2.0

    center_lon = (
        min_lon + max_lon
    ) / 2.0


    # ========================================================
    # ZOOM
    # ========================================================

    lat_span = max_lat - min_lat

    lon_span = max_lon - min_lon

    max_span = max(
        lat_span,
        lon_span
    )


    if max_span < 0.5:

        zoom = 8

    elif max_span < 1.0:

        zoom = 7

    elif max_span < 3.0:

        zoom = 6

    elif max_span < 6.0:

        zoom = 5

    else:

        zoom = 4


    # ========================================================
    # MAP LAYOUT
    # ========================================================

    fig.update_layout(

        map=dict(

            style="open-street-map",

            center=dict(

                lat=center_lat,

                lon=center_lon
            ),

            zoom=zoom
        ),

        height=700,

        margin=dict(

            l=0,

            r=0,

            t=30,

            b=90
        ),

        sliders=[

            dict(

                active=HISTORY_DISPLAY - 1,

                x=0.15,

                y=0.02,

                len=0.70,

                currentvalue=dict(

                    prefix="Simulation step: "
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

                    # ========================================
                    # PLAY
                    # ========================================

                    dict(

                        label="▶ PLAY",

                        method="animate",

                        args=[

                            None,

                            {

                                "frame": {

                                    "duration": 450,

                                    "redraw": True
                                },

                                "transition": {

                                    "duration": 100
                                },

                                "fromcurrent": True,

                                "mode": "immediate"
                            }
                        ]
                    ),


                    # ========================================
                    # PAUSE
                    # ========================================

                    dict(

                        label="⏸ PAUSE",

                        method="animate",

                        args=[

                            [None],

                            {

                                "frame": {

                                    "duration": 0,

                                    "redraw": False
                                },

                                "mode": "immediate"
                            }
                        ]
                    ),


                    # ========================================
                    # RESET
                    # ========================================

                    dict(

                        label="↻ RESET",

                        method="animate",

                        args=[

                            ["history_0"],

                            {

                                "frame": {

                                    "duration": 0,

                                    "redraw": True
                                },

                                "mode": "immediate"
                            }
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


    # ========================================================
    # DISPLAY MAP
    # ========================================================

    st.plotly_chart(

        fig,

        use_container_width=True,

        key=f"trajectory_map_{aircraft}"
    )


    # ========================================================
    # PREDICTION METRICS
    # ========================================================

    st.subheader(
        "Prediction Performance"
    )


    if len(model_arrays) == 0:

        st.warning(
            "Select at least one model."
        )

    else:

        result_cols = st.columns(
            len(model_arrays)
        )


        for col, (
            name,
            prediction
        ) in zip(
            result_cols,
            model_arrays
        ):

            ade, fde = calculate_ade_fde(
                actual,
                prediction
            )


            with col:

                st.metric(
                    name,
                    f"ADE: {ade:.2f} km"
                )

                st.caption(
                    f"FDE: {fde:.2f} km"
                )


    # ========================================================
    # FUTURE TABLE
    # ========================================================

    with st.expander(
        "View 12-step prediction values"
    ):

        rows = []


        for step in range(
            PREDICTION_STEPS
        ):

            row = {

                "Step": step + 1,

                "Actual Lat":
                    float(
                        actual[
                            step,
                            0
                        ]
                    ),

                "Actual Lon":
                    float(
                        actual[
                            step,
                            1
                        ]
                    ),

                "Actual Alt":
                    float(
                        actual[
                            step,
                            2
                        ]
                    )
            }


            if "GRU" in selected_models:

                row["GRU Lat"] = float(
                    gru[
                        step,
                        0
                    ]
                )

                row["GRU Lon"] = float(
                    gru[
                        step,
                        1
                    ]
                )


            if "BiGRU" in selected_models:

                row["BiGRU Lat"] = float(
                    bigru[
                        step,
                        0
                    ]
                )

                row["BiGRU Lon"] = float(
                    bigru[
                        step,
                        1
                    ]
                )


            if "GAT + BiGRU + Attention" in selected_models:

                row["GAT Lat"] = float(
                    gat[
                        step,
                        0
                    ]
                )

                row["GAT Lon"] = float(
                    gat[
                        step,
                        1
                    ]
                )


            rows.append(row)


        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# ============================================================
# PAGE 3 — MODEL EVALUATION
# ============================================================
# ============================================================

else:

    st.header(
        "📊 Model Evaluation"
    )

    st.caption(
        "Representative real-data cases and "
        "overall held-out test-set performance"
    )


    # ========================================================
    # REPRESENTATIVE CASES
    # ========================================================

    st.subheader(
        "Representative Real-Data Cases"
    )


    representative_rows = [

        {

            "Model":
                "GRU",

            "Aircraft":
                "ad935b",

            "ADE (km)":
                2.10,

            "FDE (km)":
                2.82
        },

        {

            "Model":
                "BiGRU",

            "Aircraft":
                "3949ea",

            "ADE (km)":
                140.46,

            "FDE (km)":
                126.56
        },

        {

            "Model":
                "GAT + BiGRU + Attention",

            "Aircraft":
                "acb0fc",

            "ADE (km)":
                0.28,

            "FDE (km)":
                0.55
        }
    ]


    st.dataframe(

        representative_rows,

        use_container_width=True,

        hide_index=True
    )


    # ========================================================
    # OVERALL TEST METRICS
    # ========================================================

    st.subheader(
        "Overall Test-Set Metrics"
    )


    overall_rows = [

        {

            "Model":
                "GRU",

            "Latitude MAE (°)":
                0.1364,

            "Longitude MAE (°)":
                0.6079,

            "Altitude MAE (ft)":
                418.91,

            "Overall MAE":
                139.8563,

            "Overall RMSE":
                1038.5311
        },

        {

            "Model":
                "BiGRU",

            "Latitude MAE (°)":
                0.1640,

            "Longitude MAE (°)":
                0.5711,

            "Altitude MAE (ft)":
                435.38,

            "Overall MAE":
                145.35,

            "Overall RMSE":
                1073.31
        },

        {

            "Model":
                "GAT + BiGRU + Attention",

            "Latitude MAE (°)":
                1.0397,

            "Longitude MAE (°)":
                1.8917,

            "Altitude MAE (ft)":
                579.41,

            "Overall MAE":
                194.1124,

            "Overall RMSE":
                1033.3323
        }
    ]


    st.dataframe(

        overall_rows,

        use_container_width=True,

        hide_index=True
    )


    # ========================================================
    # INTERPRETATION
    # ========================================================

    st.subheader(
        "Interpretation"
    )


    st.info(
        "The GRU provides the strongest overall baseline "
        "MAE among the three models in the current Phase 1 "
        "evaluation. The GAT-based model has the lowest "
        "overall RMSE, but its average coordinate errors "
        "are larger in the current formulation."
    )


    st.warning(
        "Representative-case ADE/FDE values should not be "
        "interpreted as overall model performance. They "
        "illustrate individual successful or failure cases."
    )


    # ========================================================
    # PHASE 1 PIPELINE
    # ========================================================

    st.subheader(
        "Phase 1 Pipeline"
    )


    st.markdown(
        """
        **ADS-B Data**
        → **60-Step Historical Observation**
        → **GRU / BiGRU / GAT**
        → **12-Step 4D Trajectory Prediction**
        → **Actual vs Predicted Comparison**
        → **ADE / FDE Evaluation**
        """
    )