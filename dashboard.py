
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CIPS | Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"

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

PHOTO_URLS = [
    "https://images.unsplash.com/photo-1509062522246-3755977927d7?w=1000",
    "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=1000",
    "https://images.unsplash.com/photo-1523050854058-8df90110c9f1?w=1000",
    "https://images.unsplash.com/photo-1588072432836-e10032774350?w=1000",
    "https://images.unsplash.com/photo-1497633762265-9d179a990aa6?w=1000",
    "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=1000"
]

GALLERY_TITLES = [
    "Modern Learning Environment",
    "Student Learning",
    "Academic Excellence",
    "Classroom Experience",
    "Books and Knowledge",
    "Digital Education"
]

GALLERY_DESCRIPTIONS = [
    "A supportive environment for effective teaching and learning.",
    "Learners actively participating in education.",
    "Promoting quality and excellence in education.",
    "The classroom as a centre of learning.",
    "Learning resources support curriculum implementation.",
    "Technology and digital transformation in education."
]

# =========================================================
# 3. SESSION STATE AND NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"


def go_to_dashboard():
    st.session_state.page = "Executive Overview"


def go_home():
    st.session_state.page = "Home"


# =========================================================
# 4. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background:
        linear-gradient(
            rgba(247,250,255,0.91),
            rgba(247,250,255,0.94)
        ),
        url("https://images.unsplash.com/photo-1509062522246-3755977927d7?w=1800");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    background-repeat: no-repeat;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071a35, #102e59);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #071a35, #174b83);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.13);
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #e4edf8;
    font-size: 16px;
}

.landing {
    background:
        linear-gradient(
            100deg,
            rgba(4,20,43,0.94),
            rgba(13,54,97,0.78)
        ),
        url("https://images.unsplash.com/photo-1509062522246-3755977927d7?w=1800");

    background-size: cover;
    background-position: center;
    padding: 65px 40px;
    border-radius: 22px;
    color: white;
    min-height: 440px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.landing h1 {
    color: white;
    font-size: 46px;
    font-weight: 850;
}

.landing p {
    color: #edf5ff;
    font-size: 18px;
    max-width: 750px;
}

.section-title {
    color: #102e59;
    font-size: 25px;
    font-weight: 800;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: rgba(255,255,255,0.95);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e1e8f0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    min-height: 120px;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #102e59;
    font-size: 27px;
    font-weight: 850;
    margin-top: 8px;
}

.info-card {
    background: rgba(255,255,255,0.95);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e1e8f0;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

div[data-testid="stForm"] {
    background: rgba(255,255,255,0.90);
    padding: 20px;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def clean_level(value):
    return str(value).replace("_", " ").title()


def excel_label(index):
    result = ""
    number = index + 1

    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result

    return f"School {result}"


def format_prediction(value):
    if isinstance(value, str):
        return clean_level(value)
    return str(value)


def load_data():

    if not DATA_PATH.exists():
        st.error("Dataset file was not found. Check the data/processed folder.")
        st.stop()

    data = pd.read_csv(DATA_PATH)

    required = FACTORS + ["implementation_score"]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    for col in required:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=required
    ).reset_index(drop=True)

    if data.empty:
        st.error("No valid observations found.")
        st.stop()

    data["School_Label"] = [
        excel_label(i) for i in range(len(data))
    ]

    return data


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


# =========================================================
# 6. LANDING PAGE
# =========================================================

def landing_page():

    st.markdown(
        """
        <div class="landing">
            <div style="font-size:55px;">🎓</div>

            <h1>
                CIPS
            </h1>

            <h2 style="color:white;">
                Curriculum Implementation
                Prediction System
            </h2>

            <p>
                Transforming Education Through
                Data Science and Artificial Intelligence.
            </p>

            <p>
                An intelligent education analytics platform
                designed to explore curriculum implementation
                indicators and support evidence-informed
                educational decisions.
            </p>

            <p>
                <b>Founder & Developer: Enzi Jasper</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h3>📊 Education Analytics</h3>
                <p>
                Explore education indicators through
                interactive data visualisations.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h3>🤖 Machine Learning</h3>
                <p>
                Demonstrate predictive analytics
                using machine learning technology.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h3>🎓 Curriculum Insights</h3>
                <p>
                Explore factors associated with
                curriculum implementation.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Explore the CIPS Platform</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the intelligence platform to explore its "
        "analytics, school profiles and prediction tools."
    )

    st.button(
        "🚀 Explore CIPS Dashboard",
        on_click=go_to_dashboard,
        type="primary",
        use_container_width=True
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="info-card">
            <h3>Our Vision</h3>
            <p>
            To demonstrate how education data science and
            artificial intelligence can support better
            understanding of curriculum implementation.
            </p>

            <h3>Founder & Developer</h3>
            <h2 style="color:#102e59;">Enzi Jasper</h2>

            <p>
            <i>
            Designed and developed with a passion for
            Education Data Science and Artificial Intelligence.
            </i>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "CIPS currently uses synthetic demonstration data. "
        "It does not represent verified real-world school performance."
    )


# =========================================================
# 7. MAIN APPLICATION
# =========================================================

# HOME PAGE DOES NOT NEED TO LOAD THE DATASET OR MODEL

if st.session_state.page == "Home":

    with st.sidebar:

        st.markdown(
            """
            <div style="text-align:center;padding:20px 5px;">
                <div style="font-size:48px;">🎓</div>
                <h2 style="margin:0;">CIPS</h2>
                <p style="font-size:12px;">INTELLIGENCE PLATFORM</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        st.markdown("### WELCOME")

        st.write("Home")

        st.button(
            "Explore Dashboard →",
            on_click=go_to_dashboard,
            use_container_width=True
        )

        st.divider()

        st.caption("Founder & Developer")
        st.caption("Enzi Jasper")

    landing_page()

else:

    # =====================================================
    # 8. LOAD DATA AND MODEL
    # =====================================================

    df = load_data()
    model = load_model()

    # =====================================================
    # 9. DASHBOARD SIDEBAR
    # =====================================================

    with st.sidebar:

        st.markdown(
            """
            <div style="text-align:center;padding:20px 5px;">
                <div style="font-size:48px;">🎓</div>
                <h2 style="margin:0;">CIPS</h2>
                <p style="font-size:12px;">INTELLIGENCE PLATFORM</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        st.button(
            "← Back to Home",
            on_click=go_home,
            use_container_width=True
        )

        st.divider()

        pages = [
            "Executive Overview",
            "School Analytics",
            "Prediction Studio",
            "Education Gallery",
            "Data Explorer",
            "About CIPS"
        ]

        if st.session_state.page not in pages:
            st.session_state.page = "Executive Overview"

        page = st.radio(
            "NAVIGATION",
            pages,
            key="page"
        )

        st.divider()

        st.markdown("### PLATFORM STATUS")

        st.success("Dataset Loaded")

        if model is not None:
            st.success("Prediction Model Loaded")
        else:
            st.warning("Prediction Model Unavailable")

        st.caption("Founder & Developer: Enzi Jasper")

    # =====================================================
    # 10. DASHBOARD HERO
    # =====================================================

    st.markdown(
        """
        <div class="hero">
            <h1>Curriculum Implementation Prediction System</h1>
            <p>
            An intelligent education analytics platform
            for exploring curriculum implementation indicators.
            </p>
            <hr style="border-color:rgba(255,255,255,0.25);">
            <p><b>Founder & Developer:</b> Enzi Jasper</p>
            <p><i>
            Designed and developed with a passion for Education
            Data Science and Artificial Intelligence.
            </i></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # =====================================================
    # 11. EXECUTIVE OVERVIEW
    # =====================================================

    if page == "Executive Overview":

        st.markdown(
            '<div class="section-title">Executive Overview</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Explore the available indicators and the overall dataset."
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            metric_card("Schools Analysed", len(df))

        with col2:
            metric_card("Key Factors", len(FACTORS))

        with col3:
            metric_card(
                "Average Implementation Score",
                f"{df['implementation_score'].mean():.2f}"
            )

        with col4:
            metric_card(
                "Model Status",
                "Ready" if model is not None else "Unavailable"
            )

        st.markdown("---")

        left, right = st.columns(2)

        with left:

            st.markdown("### Implementation Score Distribution")

            fig = px.histogram(
                df,
                x="implementation_score",
                nbins=15,
                title="Distribution of Implementation Scores"
            )

            fig.update_layout(
                template="plotly_white",
                height=380
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.markdown("### Average Performance by Factor")

            factor_means = pd.DataFrame({
                "Factor": [
                    FACTOR_LABELS[f] for f in FACTORS
                ],
                "Average Score": [
                    df[f].mean() for f in FACTORS
                ]
            })

            fig = px.bar(
                factor_means,
                x="Average Score",
                y="Factor",
                orientation="h",
                title="Average Factor Scores",
                text="Average Score"
            )

            fig.update_layout(
                template="plotly_white",
                height=380
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("### School-Level Overview")

        overview = df[
            ["School_Label", "implementation_score"]
        ].copy()

        overview = overview.sort_values(
            "implementation_score",
            ascending=False
        )

        fig = px.bar(
            overview,
            x="School_Label",
            y="implementation_score",
            title="Implementation Score by School",
            color="implementation_score",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            template="plotly_white",
            height=430,
            xaxis_title="Anonymous School Labels",
            yaxis_title="Implementation Score"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =====================================================
    # 12. SCHOOL ANALYTICS
    # =====================================================

    elif page == "School Analytics":

        st.markdown(
            '<div class="section-title">School Analytics</div>',
            unsafe_allow_html=True
        )

        selected_school = st.selectbox(
            "Select School",
            df["School_Label"].tolist()
        )

        school_data = df[
            df["School_Label"] == selected_school
        ].iloc[0]

        st.markdown(f"### Analytics for {selected_school}")

        col1, col2 = st.columns(2)

        with col1:
            metric_card(
                "Implementation Score",
                f"{school_data['implementation_score']:.2f}"
            )

        with col2:
            metric_card(
                "Selected School",
                selected_school
            )

        st.markdown("### Factor Performance")

        factor_values = pd.DataFrame({
            "Factor": [
                FACTOR_LABELS[f] for f in FACTORS
            ],
            "Score": [
                school_data[f] for f in FACTORS
            ]
        })

        fig = px.bar(
            factor_values,
            x="Factor",
            y="Score",
            color="Score",
            color_continuous_scale="Blues",
            title="School Factor Performance"
        )

        fig.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Factor Radar Analysis")

        radar = go.Figure()

        radar.add_trace(
            go.Scatterpolar(
                r=[school_data[f] for f in FACTORS],
                theta=[
                    FACTOR_LABELS[f] for f in FACTORS
                ],
                fill="toself",
                name=selected_school
            )
        )

        radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True)
            ),
            template="plotly_white",
            height=450
        )

        st.plotly_chart(
            radar,
            use_container_width=True
        )

    # =====================================================
    # 13. PREDICTION STUDIO
    # =====================================================

    elif page == "Prediction Studio":

        st.markdown(
            '<div class="section-title">Prediction Studio</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Adjust the education indicators to explore a model prediction."
        )

        if model is None:

            st.error(
                "Prediction model could not be loaded. "
                "Check models/random_forest_model.pkl."
            )

        else:

            selected_school = st.selectbox(
                "Choose a reference school",
                df["School_Label"].tolist()
            )

            selected_row = df[
                df["School_Label"] == selected_school
            ].iloc[0]

            st.info(
                "The sliders start with the selected school's "
                "factor values. You can adjust them."
            )

            input_values = {}

            with st.form("prediction_form"):

                st.markdown("### Adjust Education Indicators")

                for factor in FACTORS:

                    default_value = float(selected_row[factor])
                    minimum = float(df[factor].min())
                    maximum = float(df[factor].max())

                    if minimum == maximum:
                        maximum = minimum + 1.0

                    input_values[factor] = st.slider(
                        FACTOR_LABELS[factor],
                        min_value=minimum,
                        max_value=maximum,
                        value=min(
                            max(default_value, minimum),
                            maximum
                        )
                    )

                submitted = st.form_submit_button(
                    "Generate Prediction",
                    use_container_width=True
                )

            if submitted:

                try:

                    prediction_input = pd.DataFrame(
                        [input_values],
                        columns=FACTORS
                    )

                    prediction = model.predict(
                        prediction_input
                    )[0]

                    st.markdown("---")
                    st.markdown("### Prediction Result")

                    st.success(
                        "Predicted Implementation Level: "
                        f"{format_prediction(prediction)}"
                    )

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            prediction_input
                        )[0]

                        classes = getattr(
                            model,
                            "classes_",
                            list(range(len(probabilities)))
                        )

                        probability_df = pd.DataFrame({
                            "Implementation Level": [
                                format_prediction(c) for c in classes
                            ],
                            "Probability": probabilities
                        })

                        fig = px.bar(
                            probability_df,
                            x="Implementation Level",
                            y="Probability",
                            color="Probability",
                            color_continuous_scale="Blues",
                            title="Prediction Probability Distribution"
                        )

                        fig.update_layout(
                            template="plotly_white",
                            height=350
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

    # =====================================================
    # 14. EDUCATION GALLERY
    # =====================================================

    elif page == "Education Gallery":

        st.markdown(
            '<div class="section-title">Education Gallery</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Visual inspiration from classrooms, learning resources, "
            "educators and digital education environments."
        )

        st.info(
            "Gallery images are illustrative and are not evidence "
            "of actual school conditions."
        )

        for start in range(0, len(PHOTO_URLS), 2):

            columns = st.columns(2)

            for offset, column in enumerate(columns):

                index = start + offset

                if index < len(PHOTO_URLS):

                    with column:

                        st.markdown(
                            f"### {GALLERY_TITLES[index]}"
                        )

                        st.image(
                            PHOTO_URLS[index],
                            use_container_width=True
                        )

                        st.caption(
                            GALLERY_DESCRIPTIONS[index]
                        )

    # =====================================================
    # 15. DATA EXPLORER
    # =====================================================

    elif page == "Data Explorer":

        st.markdown(
            '<div class="section-title">Data Explorer</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Explore the anonymised dataset used by the platform."
        )

        public_columns = [
            "School_Label",
            "implementation_score"
        ] + FACTORS

        public_df = df[public_columns].copy()

        st.dataframe(
            public_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Descriptive Statistics")

        st.dataframe(
            public_df[
                FACTORS + ["implementation_score"]
            ].describe(),
            use_container_width=True
        )

        csv_data = public_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Anonymised Dataset",
            data=csv_data,
            file_name="CIPS_Anonymised_Data.csv",
            mime="text/csv",
            use_container_width=True
        )

    # =====================================================
    # 16. ABOUT CIPS
    # =====================================================

    elif page == "About CIPS":

        st.title("About CIPS")

        st.subheader(
            "Curriculum Implementation Prediction System"
        )

        st.write(
            "CIPS is an education data analytics platform designed "
            "to explore factors associated with curriculum "
            "implementation and demonstrate the application of "
            "machine learning in educational decision support."
        )

        st.divider()

        st.subheader("Core Analytical Dimensions")

        for factor in FACTORS:
            st.markdown(
                f"- **{FACTOR_LABELS[factor]}**"
            )

        st.divider()

        st.subheader("Technology Stack")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            metric_card("Language", "Python")

        with col2:
            metric_card("Interface", "Streamlit")

        with col3:
            metric_card("Analytics", "Pandas")

        with col4:
            metric_card("Machine Learning", "Random Forest")

        st.divider()

        st.subheader("Founder & Developer")

        st.markdown("## Enzi Jasper")

        st.write(
            "Founder and Developer of the CIPS Intelligence Platform."
        )

        st.info(
            "Designed and developed with a passion for Education "
            "Data Science and Artificial Intelligence."
        )

        st.divider()

        st.subheader("Data Transparency")

        st.warning(
            "The current dataset is synthetic (hypothetical). "
            "It is intended for demonstration, software development "
            "and analytical testing. It must not be interpreted as "
            "verified real-world school performance."
        )

    # =====================================================
    # 17. DASHBOARD FOOTER
    # =====================================================

    st.markdown(
        """
        <div class="footer">
            <hr>
            <b>CIPS | Intelligence Platform</b><br>
            Founder & Developer: Enzi Jasper<br>
            Designed and developed with a passion for Education
            Data Science and Artificial Intelligence.<br><br>
            © 2026 CIPS. All rights reserved.
        </div>
        """,
        unsafe_allow_html=True
    )
