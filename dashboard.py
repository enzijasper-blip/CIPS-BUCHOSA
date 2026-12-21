
import os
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
    initial_sidebar_state="collapsed"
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


PAGE_ICONS = {
    "Home": "🏠 Home",
    "Prediction Studio": "🤖 Prediction Studio",
    "School Analytics": "📊 School Analytics",
    "Data Explorer": "🗂️ Data Explorer",
    "Gallery": "🖼️ Gallery",
    "About": "ℹ️ About"
}


if "page" not in st.session_state:
    st.session_state.page = "Landing"


# =========================================================
# CUSTOM CSS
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
    display: none;
}

.block-container {
    padding-top: 1rem;
    max-width: 1450px;
}

.top-brand {
    background: linear-gradient(110deg,#101B36,#176B87);
    padding: 17px 24px;
    border-radius: 14px;
    color: white;
    margin-bottom: 12px;
}

.top-brand h2 {
    color: white;
    margin: 0;
}

.top-brand p {
    color: #DCEEF5;
    margin: 3px 0 0 0;
}

.page-banner {
    background: linear-gradient(110deg,#101B36,#176B87);
    padding: 25px;
    border-radius: 16px;
    color: white;
    margin: 20px 0;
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

/* Horizontal navigation */
div[role="radiogroup"] {
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background: white;
    border: 1px solid #D9E3ED;
    border-radius: 9px;
    padding: 9px 13px;
    font-weight: 600;
}

div[role="radiogroup"] label:hover {
    border-color: #18A999;
    color: #176B87;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #176B87;
    color: white;
    border-color: #176B87;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: white;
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
# TRAIN IMPLEMENTATION SCORE REGRESSOR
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

    regressor.fit(
        training_data[FEATURES],
        training_data["implementation_score"]
    )

    return regressor


score_model = train_score_model(df)


# =========================================================
# HEADER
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
        <b>Transforming Education Through Data Science.</b>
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
        <p>Explore school-level education indicators.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature">
        <h3>🤖 Predictive Modelling</h3>
        <p>Predict curriculum implementation outcomes.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature">
        <h3>🏫 Education Insights</h3>
        <p>Understand factors affecting curriculum implementation.</p>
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
# TOP NAVIGATION BAR
# =========================================================

st.markdown("""
<div class="top-brand">
    <h2>CIPS-BUCHOSA</h2>
    <p>Education Intelligence & Prediction Platform</p>
</div>
""", unsafe_allow_html=True)


def update_navigation():
    st.session_state.page = st.session_state.top_navigation


if "top_navigation" not in st.session_state:
    st.session_state.top_navigation = st.session_state.page


if st.session_state.top_navigation not in PAGES:
    st.session_state.top_navigation = "Home"


st.radio(
    "MAIN NAVIGATION",
    PAGES,
    format_func=lambda page: PAGE_ICONS[page],
    horizontal=True,
    key="top_navigation",
    on_change=update_navigation,
    label_visibility="collapsed"
)


st.markdown("---")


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
        "Select a School and Predict Curriculum Implementation"
    )

    if df.empty:

        st.error("Dataset haijapatikana.")

    elif model is None:

        st.error("Random Forest Classifier haijapatikana.")

    elif score_model is None:

        st.error("Implementation Score Regressor haijapatikana.")

    elif not all(col in df.columns for col in FEATURES):

        st.error("Dataset haina predictive factors zote.")

    else:

        st.success("Prediction models are ready.")

        st.subheader("1. Select School")

        school_options = sorted(
            df["school_name"].dropna().astype(str).unique().tolist()
        )

        selection_options = ["New / Custom School"] + school_options

        selected_school = st.selectbox(
            "Choose School Name",
            selection_options,
            index=0,
            help="Chagua shule ili kujaza assessment values zake."
        )

        selected_record = None

        if selected_school != "New / Custom School":

            selected_record = df[
                df["school_name"].astype(str) == selected_school
            ].iloc[0]

            c1, c2 = st.columns(2)

            with c1:
                st.text_input(
                    "School ID",
                    value=str(selected_record.get("school_id", "")),
                    disabled=True
                )

            with c2:
                st.text_input(
                    "NECTA Centre Code",
                    value=str(selected_record.get("necta_centre_code", "")),
                    disabled=True
                )

            st.info(
                "Assessment values zimejazwa kutoka kwenye dataset. "
                "Unaweza kuzibadilisha kabla ya kufanya prediction."
            )

        else:

            st.info(
                "Unaingiza taarifa za shule mpya au custom assessment."
            )


        st.markdown("---")

        st.subheader("2. Enter Assessment Scores")

        st.caption(
            "Alama zote ziwe kati ya 0 na 100."
        )

        with st.form("cips_prediction_form"):

            c1, c2 = st.columns(2)

            input_values = {}

            for index, feature in enumerate(FEATURES):

                default_value = 50.0

                if selected_record is not None:

                    try:
                        default_value = float(
                            selected_record[feature]
                        )
                    except (ValueError, TypeError):
                        default_value = 50.0

                column = c1 if index % 2 == 0 else c2

                with column:

                    input_values[feature] = st.number_input(
                        FEATURE_LABELS[feature],
                        min_value=0.0,
                        max_value=100.0,
                        value=default_value,
                        step=1.0,
                        key=f"input_{feature}_{selected_school}"
                    )

            submitted = st.form_submit_button(
                "🚀 GENERATE PREDICTION",
                type="primary",
                use_container_width=True
            )


        if submitted:

            input_data = pd.DataFrame(
                [input_values],
                columns=FEATURES
            )

            try:

                # Predict implementation score
                predicted_score = float(
                    score_model.predict(input_data)[0]
                )

                predicted_score = max(
                    0.0,
                    min(100.0, predicted_score)
                )

                # Predict implementation level
                predicted_level = model.predict(
                    input_data
                )[0]

                st.markdown("---")

                st.subheader("3. Prediction Results")

                if selected_school == "New / Custom School":
                    st.write("School: New / Custom School")
                else:
                    st.write(f"School: **{selected_school}**")

                result1, result2 = st.columns(2)

                with result1:
                    st.metric(
                        "Implementation Score",
                        f"{predicted_score:.2f}/100"
                    )

                with result2:
                    st.metric(
                        "Implementation Level",
                        str(predicted_level)
                    )

                st.progress(
                    int(round(predicted_score))
                )

                st.subheader("Implementation Level Probabilities")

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

                    fig = px.bar(
                        probability_df,
                        x="Implementation Level",
                        y="Probability (%)",
                        color="Implementation Level",
                        text_auto=".1f",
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

                st.warning(
                    "Prototype predictions based on hypothetical data. "
                    "These are not validated assessments of real schools."
                )

            except Exception as error:

                st.error(f"Prediction error: {error}")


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


# ===========================================
