
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor


# =========================================================
# CIPS-BUCHOSA
# Curriculum Implementation Prediction System
# Founder & Developer: Enzi Jasper Enzi Mbwambo
# =========================================================

st.set_page_config(
    page_title="CIPS-BUCHOSA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# BRAND COLORS
# =========================================================

NAVY = "#101B36"
BLUE = "#176B87"
TEAL = "#18A999"
GOLD = "#F4B942"
LIGHT = "#F4F7FB"

DATA_PATH = "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
MODEL_PATH = "models/random_forest_model.pkl"


FEATURES = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]


FEATURE_LABELS = {
    "teacher_preparedness": "Teacher Preparedness",
    "learning_materials": "Teaching & Learning Materials",
    "school_infrastructure": "School Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision"
}


PAGES = [
    "Home",
    "Prediction Studio",
    "School Analytics",
    "Data Explorer",
    "Gallery",
    "About"
]


if "page" not in st.session_state:
    st.session_state.page = "Landing"


# =========================================================
# CSS DESIGN
# =========================================================

landing_css = """
<style>

.stApp {
    background: #F4F7FB;
    color: #101B36;
}

[data-testid="stSidebar"] {
    display: none;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    background: linear-gradient(
        125deg,
        #101B36,
        #176B87,
        #18A999
    );
    padding: 65px 40px;
    border-radius: 22px;
    color: white;
    margin: 15px 0 25px;
}

.hero h1 {
    color: white;
    font-size: 48px;
    font-weight: 850;
}

.hero h2 {
    color: #F4B942;
}

.hero p {
    color: #F0F7FC;
    font-size: 17px;
    line-height: 1.7;
}

.feature {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border-top: 4px solid #18A999;
    box-shadow: 0 4px 15px rgba(0,0,0,.07);
    min-height: 145px;
}

</style>
"""


dashboard_css = """
<style>

.stApp {
    background: #F4F7FB;
    color: #101B36;
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101B36,
        #172B4D
    );
}

[data-testid="stSidebar"] * {
    color: #F4F7FB;
}

.block-container {
    padding-top: 1.5rem;
}

.page-banner {
    background: linear-gradient(
        110deg,
        #101B36,
        #176B87
    );
    padding: 25px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}

.page-banner h1 {
    color: white;
}

.page-banner p {
    color: #E5F2F9;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border-left: 4px solid #18A999;
    box-shadow: 0 3px 12px rgba(0,0,0,.06);
}

</style>
"""


is_landing = st.session_state.page == "Landing"

st.markdown(
    landing_css if is_landing else dashboard_css,
    unsafe_allow_html=True
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)

    return pd.DataFrame()


@st.cache_resource
def load_classifier():

    if os.path.exists(MODEL_PATH):

        try:
            return joblib.load(MODEL_PATH)

        except Exception:
            return None

    return None


df = load_data()
model = load_classifier()


# =========================================================
# TRAIN SCORE REGRESSOR
# =========================================================

@st.cache_resource
def train_score_model(data):

    required = FEATURES + ["implementation_score"]

    if data.empty:
        return None

    if not all(col in data.columns for col in required):
        return None

    training_data = data[required].copy()

    for col in required:
        training_data[col] = pd.to_numeric(
            training_data[col],
            errors="coerce"
        )

    training_data = training_data.dropna()

    if len(training_data) < 2:
        return None

    regressor = RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )

    X = training_data[FEATURES]
    y = training_data["implementation_score"]

    regressor.fit(X, y)

    return regressor


score_model = train_score_model(df)


# =========================================================
# COMMON HEADER
# =========================================================

def header(title, subtitle):

    st.markdown(
        f"""
        <div class="page-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# LANDING PAGE
# =========================================================

if st.session_state.page == "Landing":

    st.markdown("""
    <div class="hero">

        <h1>CIPS-BUCHOSA</h1>

        <h2>
        Curriculum Implementation
        Prediction System
        </h2>

        <p>
        <b>
        Transforming Education Through Data Science.
        </b>
        </p>

        <p>
        A data-driven platform for assessing and predicting
        the implementation of Tanzania's 2023 Ordinary
        Secondary Education Curriculum.
        </p>

        <p>
        DATA • ANALYTICS • PREDICTION • EDUCATION
        </p>

    </div>
    """, unsafe_allow_html=True)


    _, center, _ = st.columns([1, 2, 1])

    with center:

        if st.button(
            "🚀 EXPLORE DASHBOARD",
            type="primary",
            use_container_width=True
        ):

            st.session_state.page = "Home"
            st.rerun()


    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="feature">
        <h3>📊 Data Analytics</h3>
        <p>
        Explore school-level education indicators.
        </p>
        </div>
        """, unsafe_allow_html=True)


    with c2:

        st.markdown("""
        <div class="feature">
        <h3>🤖 Predictive Modelling</h3>
        <p>
        Predict curriculum implementation outcomes.
        </p>
        </div>
        """, unsafe_allow_html=True)


    with c3:

        st.markdown("""
        <div class="feature">
        <h3>🏫 Education Insights</h3>
        <p>
        Understand factors affecting curriculum implementation.
        </p>
        </div>
        """, unsafe_allow_html=True)


    st.markdown("---")

    st.markdown("""
    <div style="text-align:center;color:#176B87;padding:15px;">

    <b>Founder & Developer: Enzi Jasper Enzi Mbwambo</b>

    <br>

    Transforming Education Through Data Science.

    </div>
    """, unsafe_allow_html=True)

    st.stop()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px;">

    <h2 style="color:white;">
    CIPS-BUCHOSA
    </h2>

    <p style="color:#18A999;">
    Education Intelligence Platform
    </p>

    </div>
    """, unsafe_allow_html=True)


    st.markdown("### NAVIGATION")

    current_index = (
        PAGES.index(st.session_state.page)
        if st.session_state.page in PAGES
        else 0
    )


    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=current_index,
        label_visibility="collapsed",
        key="navigation_menu"
    )


    if selected_page != st.session_state.page:

        st.session_state.page = selected_page
        st.rerun()


    st.markdown("---")


    if st.button(
        "← Back to Landing Page",
        use_container_width=True
    ):

        st.session_state.page = "Landing"
        st.rerun()


    st.markdown("---")

    st.caption("FOUNDER & DEVELOPER")

    st.markdown("**Enzi Jasper Enzi Mbwambo**")


# =========================================================
# HOME
# =========================================================

if st.session_state.page == "Home":

    header(
        "CIPS Dashboard",
        "Curriculum Implementation Overview"
    )


    if df.empty:

        st.error("Dataset haijapatikana.")

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric("School Records", len(df))

        c2.metric("Variables", len(df.columns))

        c3.metric("Data Type", "Synthetic")


        st.warning(
            "Current dataset contains hypothetical data, "
            "not verified field assessment results."
        )


        st.subheader("School Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )


        if "implementation_level" in df.columns:

            counts = (
                df["implementation_level"]
                .value_counts()
                .rename_axis("Implementation Level")
                .reset_index(name="Schools")
            )

            fig = px.bar(
                counts,
                x="Implementation Level",
                y="Schools",
                color="Implementation Level",
                text="Schools",
                color_discrete_sequence=[
                    TEAL,
                    BLUE,
                    GOLD
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# =========================================================
# PREDICTION STUDIO
# =========================================================

elif st.session_state.page == "Prediction Studio":

    header(
        "Prediction Studio",
        "Predict Implementation Score and Implementation Level"
    )


    if df.empty:

        st.error("Dataset haijapatikana.")

    elif model is None:

        st.error("Random Forest Classifier haijapatikana.")

    elif score_model is None:

        st.error("Implementation Score Regressor haikuweza kufundishwa.")

    else:

        st.success(
            "Classification and Regression models are ready."
        )


        st.markdown("""
        ### Five Predictive Factors

        Ingiza assessment scores kati ya 0 na 100.
        """)


        with st.form("cips_prediction_form"):

            c1, c2 = st.columns(2)

            with c1:

                teacher = st.number_input(
                    "Teacher Preparedness",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )

                materials = st.number_input(
                    "Learning Materials",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )

                infrastructure = st.number_input(
                    "School Infrastructure",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )


            with c2:

                management = st.number_input(
                    "School Management",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )

                supervision = st.number_input(
                    "Educational Supervision",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0
                )


            submitted = st.form_submit_button(
                "🚀 GENERATE PREDICTION",
                type="primary",
                use_container_width=True
            )


        if submitted:

            input_data = pd.DataFrame([{

                "teacher_preparedness": teacher,

                "learning_materials": materials,

                "school_infrastructure": infrastructure,

                "school_management": management,

                "educational_supervision": supervision

            }])


            try:

                # IMPLEMENTATION SCORE
                predicted_score = float(
                    score_model.predict(input_data)[0]
                )

                predicted_score = max(
                    0.0,
                    min(100.0, predicted_score)
                )


                # IMPLEMENTATION LEVEL
                predicted_level = model.predict(
                    input_data
                )[0]


                st.markdown("---")

                st.subheader("CIPS Prediction Results")


                c1, c2 = st.columns(2)


                with c1:

                    st.metric(
                        "Implementation Score",
                        f"{predicted_score:.2f}/100"
                    )


                with c2:

                    st.metric(
                        "Implementation Level",
                        str(predicted_level)
                    )


                st.progress(
                    int(round(predicted_score))
                )


                st.subheader("Classification Probabilities")


                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_data
                    )[0]


                    probability_df = pd.DataFrame({

                        "Implementation Level": model.classes_,

                        "Probability (%)": probabilities * 100

                    })


                    st.dataframe(
                        probability_df,
                        use_container_width=True
                    )


                st.warning(
                    "Prototype prediction based on hypothetical data. "
                    "Not yet validated using real Buchosa school data."
                )


            except Exception as error:

                st.error(
                    f"Prediction error: {error}"
                )


# =========================================================
# SCHOOL ANALYTICS
# =========================================================

elif st.session_state.page == "School Analytics":

    header(
        "School Analytics",
        "Understanding Curriculum Implementation Indicators"
    )


    if df.empty:

        st.warning("No dataset available.")

    else:

        st.warning(
            "Takwimu zilizopo ni hypothetical/synthetic."
        )


        available = [
            col for col in FEATURES
            if col in df.columns
        ]


        if "implementation_score" in df.columns:

            st.subheader("Implementation Score Distribution")

            fig = px.histogram(
                df,
                x="implementation_score",
                nbins=10,
                color_discrete_sequence=[BLUE]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        if "implementation_level" in df.columns:

            st.subheader("Implementation Levels")

            counts = (
                df["implementation_level"]
                .value_counts()
                .rename_axis("Implementation Level")
                .reset_index(name="Schools")
            )

            fig = px.bar(
                counts,
                x="Implementation Level",
                y="Schools",
                color="Implementation Level",
                text="Schools",
                color_discrete_sequence=[
                    TEAL,
                    BLUE,
                    GOLD
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        if available:

            st.subheader("Average Scores by Predictive Factor")

            averages = (
                df[available]
                .mean(numeric_only=True)
                .rename(index=FEATURE_LABELS)
                .reset_index()
            )

            averages.columns = [
                "Predictive Factor",
                "Average Score"
            ]


            fig = px.bar(
                averages,
                x="Average Score",
                y="Predictive Factor",
                orientation="h",
                text_auto=".1f",
                color_discrete_sequence=[TEAL],
                range_x=[0, 100]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        if (
            "school_name" in df.columns
            and "implementation_score" in df.columns
        ):

            st.subheader("School Implementation Performance")

            ranking = df.sort_values(
                "implementation_score",
                ascending=True
            )


            fig = px.bar(
                ranking,
                x="implementation_score",
                y="school_name",
                orientation="h",
                color="implementation_score",
                color_continuous_scale=[
                    GOLD,
                    TEAL
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# =========================================================
# DATA EXPLORER
# =========================================================

elif st.session_state.page == "Data Explorer":

    header(
        "Data Explorer",
        "Search and Explore Project Data"
    )


    if df.empty:

        st.warning("Dataset not found.")

    else:

        search = st.text_input(
            "Search School or Data",
            placeholder="Enter school name or code..."
        )


        filtered = df.copy()


        if search:

            mask = df.astype(str).apply(

                lambda col: col.str.contains(
                    search,
                    case=False,
                    na=False
                )

            ).any(axis=1)


            filtered = df.loc[mask]


        st.dataframe(
            filtered,
            use_container_width=True
        )


        st.download_button(
            "⬇️ Download Dataset",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="CIPS_BUCHOSA_Data.csv",
            mime="text/csv"
        )


# =========================================================
# GALLERY
# =========================================================

elif st.session_state.page == "Gallery":

    header(
        "CIPS Gallery",
        "Education, Teaching and Learning Environments"
    )


    gallery = [

        (
            "Classroom Learning",
            "https://images.unsplash.com/photo-1509062522246-3755977927d7?auto=format&fit=crop&w=1000&q=85"
        ),

        (
            "Students Learning",
            "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?auto=format&fit=crop&w=1000&q=85"
        ),

        (
            "School Environment",
            "https://images.unsplash.com/photo-1580582932707-520aed937b7b?auto=format&fit=crop&w=1000&q=85"
        ),

        (
            "Library and Learning Resources",
            "https://images.unsplash.com/photo-1507842217343-583bb7270b66?auto=format&fit=crop&w=1000&q=85"
        ),

        (
            "Education and Graduation",
            "https://images.unsplash.com/photo-1523050854058-8df90110c9f1?auto=format&fit=crop&w=1000&q=85"
        ),

        (
            "Teaching and Learning",
            "https://images.unsplash.com/photo-1427504494785-3a9ca7044f45?auto=format&fit=crop&w=1000&q=85"
        )

    ]


    st.info(
        "Illustrative education photographs. "
        "These are not verified photographs of Buchosa schools."
    )


    cols = st.columns(3)


    for i, (caption, url) in enumerate(gallery):

        with cols[i % 3]:

            st.image(
                url,
                caption=caption,
                use_container_width=True
            )


# =========================================================
# ABOUT
# =========================================================

elif st.session_state.page == "About":

    header(
        "About CIPS-BUCHOSA",
        "Curriculum Implementation Prediction System"
    )


    st.markdown("""
    CIPS-BUCHOSA is a data-driven project focused on assessing
    and predicting implementation of Tanzania's 2023 Ordinary
    Secondary Education Curriculum.

    ### Five Predictive Factors

    1. Teacher Preparedness
    2. Teaching and Learning Materials
    3. School Infrastructure
    4. School Management
    5. Educational Supervision

    ### Prediction Outputs

    - Implementation Score
    - Implementation Level

    ### Technologies

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Random Forest
    - Plotly

    """)


    st.markdown("---")

    st.subheader("Founder & Developer")

    st.title("Enzi Jasper Enzi Mbwambo")

    st.write(
        "Data Science | Education Analytics | Predictive Modelling"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#176B87;padding:15px;">

<b>CIPS-BUCHOSA</b>

<br>

Founder & Developer:
<b>Enzi Jasper Enzi Mbwambo</b>

<br>

Transforming Education Through Data Science.

</div>
""", unsafe_allow_html=True)
