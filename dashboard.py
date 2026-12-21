
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from string import ascii_uppercase


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CIPS | Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "random_forest_model.pkl"
)


# =========================================================
# 2. CONSTANTS
# =========================================================

FACTORS = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

FACTOR_LABELS = {
    "teacher_preparedness": "Teacher Preparedness",
    "learning_materials": "Learning Materials",
    "school_infrastructure": "School Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision"
}

PRIVATE_COLUMNS = [
    "school_id",
    "school_name",
    "necta_centre_code"
]

PHOTO_URLS = [
    "https://images.unsplash.com/photo-1509062522246-3755977927d7?w=1200",
    "https://images.unsplash.com/photo-1524178232363-1fb2b075b655?w=1200",
    "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=1200",
    "https://images.unsplash.com/photo-1588072432836-e10032774350?w=1200",
    "https://images.unsplash.com/photo-1497633762265-9d179a990aa6?w=1200",
    "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=1200"
]


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #101c36;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.hero {
    background: linear-gradient(
        120deg,
        #101c36,
        #173f70,
        #176b87
    );
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(16, 28, 54, 0.15);
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    font-size: 15px;
    color: #e4edf8;
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #14233f;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    border: 1px solid #e8edf4;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(20, 35, 63, 0.04);
}

.metric-label {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #14233f;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #8290a5;
    font-size: 12px;
    margin-top: 5px;
}

.info-card {
    background: white;
    border: 1px solid #e8edf4;
    border-radius: 16px;
    padding: 23px;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #64748b;
    font-size: 12px;
    border-top: 1px solid #e2e8f0;
    margin-top: 40px;
}

.small-note {
    color: #64748b;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def excel_label(number):
    """Generate anonymous labels: School A, School B ..."""
    result = ""

    while number >= 0:
        result = ascii_uppercase[number % 26] + result
        number = number // 26 - 1

    return "School " + result


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def clean_level(value):
    if pd.isna(value):
        return "Not available"

    return str(value).replace("_", " ").title()


def format_prediction(value):
    if isinstance(value, (np.integer, int)):
        return str(value)

    if isinstance(value, (np.floating, float)):
        if float(value).is_integer():
            return str(int(value))

    return clean_level(value)


# =========================================================
# 5. LOAD DATA
# =========================================================

@st.cache_data
def load_data(path):
    data = pd.read_csv(path)

    required_columns = FACTORS + [
        "implementation_score"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    for column in FACTORS + ["implementation_score"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=FACTORS + ["implementation_score"]
    ).copy()

    data = data.reset_index(drop=True)

    data["school_label"] = [
        excel_label(i) for i in range(len(data))
    ]

    return data


@st.cache_resource
def load_model(path):
    return joblib.load(path)


# =========================================================
# 6. DATA AND MODEL INITIALIZATION
# =========================================================

if not DATA_PATH.exists():
    st.error("Dataset file was not found.")
    st.code(str(DATA_PATH))
    st.stop()

try:
    df = load_data(DATA_PATH)
except Exception as error:
    st.error("Unable to load the dataset.")
    st.exception(error)
    st.stop()

model = None
model_error = None

if MODEL_PATH.exists():
    try:
        model = load_model(MODEL_PATH)
    except Exception as error:
        model_error = str(error)


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center;padding:15px 5px;">
            <div style="font-size:42px;">🎓</div>
            <h2 style="margin:0;">CIPS</h2>
            <p style="font-size:12px;color:#b8c9df;">
                Intelligence Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Overview",
            "School Analytics",
            "Prediction Studio",
            "Education Gallery",
            "Data Explorer",
            "About CIPS"
        ]
    )

    st.divider()

    st.markdown("### Platform Status")

    st.success("Dataset loaded")

    if model is not None:
        st.success("Prediction model loaded")
    else:
        st.warning("Prediction model unavailable")

    st.markdown(
        """
        <div style="font-size:11px;color:#b8c9df;padding-top:20px;">
        CIPS Intelligence Platform<br>
        Education Data Science & AI
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 8. HERO HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <h1>Curriculum Implementation</h1>
        <h1>Prediction System</h1>
        <p>
            An intelligent analytical platform for exploring
            curriculum implementation indicators and
            predictive insights.
        </p>
        <p>
            <b>Founder & Developer: Enzi Jasper</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Research and demonstration platform | "
    "Synthetic dataset | Not official school performance data"
)


# =========================================================
# 9. EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    st.markdown(
        '<div class="section-title">Executive Overview</div>',
        unsafe_allow_html=True
    )

    total_schools = len(df)

    average_score = df["implementation_score"].mean()

    highest_score = df["implementation_score"].max()

    lowest_score = df["implementation_score"].min()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Schools in Dataset",
            f"{total_schools}",
            "Anonymous school records"
        )

    with col2:
        metric_card(
            "Average Score",
            f"{average_score:.1f}",
            "Mean implementation score"
        )

    with col3:
        metric_card(
            "Highest Score",
            f"{highest_score:.1f}",
            "Highest recorded score"
        )

    with col4:
        metric_card(
            "Lowest Score",
            f"{lowest_score:.1f}",
            "Lowest recorded score"
        )

    st.markdown("### Implementation Score Distribution")

    fig = px.histogram(
        df,
        x="implementation_score",
        nbins=10,
        color_discrete_sequence=["#176b87"],
        labels={
            "implementation_score": "Implementation Score",
            "count": "Number of Schools"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=380
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Average Performance by Factor")

        factor_means = pd.DataFrame({
            "Factor": [
                FACTOR_LABELS[x] for x in FACTORS
            ],
            "Average Score": [
                df[x].mean() for x in FACTORS
            ]
        })

        fig = px.bar(
            factor_means,
            x="Average Score",
            y="Factor",
            orientation="h",
            color="Average Score",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.markdown("### Score Distribution")

        fig = px.box(
            df,
            y="implementation_score",
            points="all",
            color_discrete_sequence=["#176b87"]
        )

        fig.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "All figures shown on this platform are generated "
        "from synthetic demonstration data. They should not "
        "be interpreted as verified school performance."
    )


# =========================================================
# 10. SCHOOL ANALYTICS
# =========================================================

elif page == "School Analytics":

    st.markdown(
        '<div class="section-title">School Analytics</div>',
        unsafe_allow_html=True
    )

    selected_school = st.selectbox(
        "Select a school",
        df["school_label"].tolist()
    )

    school_data = df[
        df["school_label"] == selected_school
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Selected School",
            selected_school,
            "Anonymous identifier"
        )

    with col2:
        metric_card(
            "Implementation Score",
            f"{school_data['implementation_score']:.1f}",
            "Synthetic score"
        )

    with col3:

        level = school_data.get(
            "implementation_level",
            "Not available"
        )

        metric_card(
            "Implementation Level",
            clean_level(level),
            "Dataset classification"
        )

    st.markdown("### School Assessment Profile")

    profile = pd.DataFrame({
        "Assessment Factor": [
            FACTOR_LABELS[x] for x in FACTORS
        ],
        "Score": [
            float(school_data[x]) for x in FACTORS
        ]
    })

    fig = px.bar(
        profile,
        x="Assessment Factor",
        y="Score",
        color="Assessment Factor",
        text_auto=".1f"
    )

    fig.update_layout(
        template="plotly_white",
        height=420,
        showlegend=False,
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Factor Comparison")

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=[
                float(school_data[x])
                for x in FACTORS
            ],
            theta=[
                FACTOR_LABELS[x] for x in FACTORS
            ],
            fill="toself",
            name=selected_school
        )
    )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=False,
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 11. PREDICTION STUDIO
# =========================================================

elif page == "Prediction Studio":

    st.markdown(
        '<div class="section-title">Prediction Studio</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select a school to load its demonstration assessment "
        "values, or enter your own factor scores."
    )

    if model is None:

        st.error(
            "The prediction model could not be loaded. "
            "Please check that the model file exists at:"
        )

        st.code(str(MODEL_PATH))

        if model_error:
            st.code(model_error)

    else:

        selected_school = st.selectbox(
            "Choose a school record",
            df["school_label"].tolist(),
            key="prediction_school"
        )

        selected_row = df[
            df["school_label"] == selected_school
        ].iloc[0]

        st.markdown("### Assessment Factors")

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            input_values = {}

            for index, factor in enumerate(FACTORS):

                default_value = float(
                    np.clip(
                        selected_row[factor],
                        0,
                        100
                    )
                )

                if index % 2 == 0:
                    with col1:
                        input_values[factor] = st.slider(
                            FACTOR_LABELS[factor],
                            min_value=0.0,
                            max_value=100.0,
                            value=default_value,
                            step=1.0,
                            key=f"input_{factor}"
                        )
                else:
                    with col2:
                        input_values[factor] = st.slider(
                            FACTOR_LABELS[factor],
                            min_value=0.0,
                            max_value=100.0,
                            value=default_value,
                            step=1.0,
                            key=f"input_{factor}"
                        )

            submitted = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        if submitted:

            input_df = pd.DataFrame(
                [[input_values[x] for x in FACTORS]],
                columns=FACTORS
            )

            try:

                prediction = model.predict(input_df)[0]

                st.markdown("### Prediction Result")

                st.success(
                    "Prediction generated successfully."
                )

                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="metric-label">
                            Predicted Implementation Category
                        </div>
                        <div class="metric-value">
                            {format_prediction(prediction)}
                        </div>
                        <div class="metric-note">
                            Model-generated result based on entered factors
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_df
                    )[0]

                    classes = model.classes_

                    probability_df = pd.DataFrame({
                        "Predicted Category": [
                            format_prediction(x) for x in classes
                        ],
                        "Probability": probabilities * 100
                    })

                    fig = px.bar(
                        probability_df,
                        x="Predicted Category",
                        y="Probability",
                        color="Probability",
                        color_continuous_scale="Blues",
                        text_auto=".1f"
                    )

                    fig.update_layout(
                        template="plotly_white",
                        yaxis_title="Probability (%)",
                        height=350,
                        yaxis_range=[0, 100]
                    )

                    st.markdown(
                        "### Prediction Probability"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.markdown("### Submitted Assessment Profile")

                result_profile = pd.DataFrame({
                    "Factor": [
                        FACTOR_LABELS[x] for x in FACTORS
                    ],
                    "Score": [
                        input_values[x] for x in FACTORS
                    ]
                })

                fig = px.bar(
                    result_profile,
                    x="Factor",
                    y="Score",
                    color="Factor"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=350,
                    showlegend=False,
                    yaxis_range=[0, 100]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.warning(
                    "This is a model-generated demonstration "
                    "prediction using synthetic data. It is not "
                    "an official assessment or verified conclusion "
                    "about any real school."
                )

            except Exception as error:

                st.error(
                    "Prediction could not be generated."
                )

                st.exception(error)


# =========================================================
# 12. EDUCATION GALLERY
# =========================================================

elif page == "Education Gallery":

    st.m
