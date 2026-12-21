
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CIPS | Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PREMIUM DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F3F6FB;
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D35 0%, #142D4E 100%);
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.7rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(115deg, #101D35, #174C72, #087E8B);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(16, 29, 53, .13);
}

.hero h1 {
    color: white;
    font-size: 31px;
    font-weight: 900;
    margin-bottom: 8px;
}

.hero p {
    color: #D9EAF5;
    font-size: 14px;
    margin-bottom: 0;
}

.eyebrow {
    color: #8DE3E0;
    font-weight: 800;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.kpi-card {
    background: white;
    border: 1px solid #E6ECF4;
    border-radius: 17px;
    padding: 21px;
    min-height: 125px;
    box-shadow: 0 5px 20px rgba(20, 45, 78, .045);
}

.kpi-label {
    color: #738198;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.kpi-value {
    color: #142D4E;
    font-size: 30px;
    font-weight: 900;
    margin-top: 12px;
}

.kpi-note {
    color: #8492A6;
    font-size: 11px;
    margin-top: 4px;
}

.panel {
    background: white;
    border: 1px solid #E6ECF4;
    border-radius: 17px;
    padding: 20px;
    margin-bottom: 15px;
}

.panel-title {
    font-size: 17px;
    font-weight: 800;
    color: #142D4E;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E6ECF4;
    padding: 15px;
    border-radius: 15px;
}

.stButton button, .stDownloadButton button {
    border-radius: 10px;
    font-weight: 800;
    min-height: 43px;
}

.footer {
    text-align: center;
    padding: 25px 10px;
    color: #8492A6;
    font-size: 11px;
    letter-spacing: .5px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. FILE PATHS AND DATA LOADING
# =====================================================

MODEL_PATH = Path("models/random_forest_model.pkl")
DATA_PATH = Path("data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv")

if not MODEL_PATH.exists():
    st.error("Prediction model was not found. Check the model file path.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Dataset was not found. Check the dataset file path.")
    st.stop()


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


try:
    model = load_model(str(MODEL_PATH))
    df = load_data(str(DATA_PATH))
except Exception as error:
    st.error(f"Could not load the model or dataset: {error}")
    st.stop()


# =====================================================
# 4. DATA CONFIGURATION
# =====================================================

factors = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

factor_labels = {
    "teacher_preparedness": "Teacher Preparedness",
    "learning_materials": "Learning Materials",
    "school_infrastructure": "School Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision"
}

required_columns = factors + [
    "implementation_score",
    "implementation_level"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Dataset is missing required columns: {missing_columns}")
    st.stop()

if df.empty:
    st.error("The dataset contains no records.")
    st.stop()


def school_label(number):
    """Generate anonymous labels: School A, B, C ... AA, AB."""
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return f"School {result}"


def safe_score(value):
    """Convert a dataset score into a valid slider value."""
    if pd.isna(value):
        return 0
    return max(0, min(100, int(round(float(value)))))


school_options = [
    school_label(i + 1) for i in range(len(df))
]

display_df = df.copy()
display_df["School"] = school_options

display_df = display_df.drop(
    columns=[
        "school_id",
        "school_name",
        "necta_centre_code"
    ],
    errors="ignore"
)

# Put anonymous School label first.
display_columns = ["School"] + [
    col for col in display_df.columns if col != "School"
]
display_df = display_df[display_columns]


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🎓 CIPS")
st.sidebar.caption("INTELLIGENCE PLATFORM")
st.sidebar.divider()

pages = [
    "Executive Overview",
    "School Analytics",
    "Prediction Studio",
    "Data Explorer",
    "About the System"
]

page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.divider()

st.sidebar.markdown("### PLATFORM STATUS")
st.sidebar.success("System Online")
st.sidebar.info("Dataset: Synthetic")
st.sidebar.caption("CIPS | Version 3.1")

st.sidebar.divider()
st.sidebar.markdown("### CORE TECHNOLOGIES")
st.sidebar.caption("Python • Streamlit • Pandas")
st.sidebar.caption("Scikit-learn • Plotly")


# =====================================================
# 6. GLOBAL HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">EDUCATION INTELLIGENCE • DATA SCIENCE</div>
    <h1>Curriculum Implementation<br>Prediction System</h1>
    <p>
        An interactive platform for education analytics,
        evidence exploration and machine learning predictions.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 7. EXECUTIVE OVERVIEW
# =====================================================

if page == "Executive Overview":

    st.markdown("## Executive Overview")
    st.caption(
        "A consolidated view of curriculum implementation indicators."
    )

    total_schools = len(df)
    average_score = df["implementation_score"].mean()
    total_levels = df["implementation_level"].nunique()

    high_count = (
        df["implementation_level"]
        .astype(str)
        .str.lower()
        .eq("high")
        .sum()
    )

    k1, k2, k3, k4 = st.columns(4)

    metrics = [
        (k1, "SCHOOL RECORDS", total_schools, "Records in dataset"),
        (k2, "AVERAGE SCORE", f"{average_score:.1f}%", "Mean implementation score"),
        (k3, "IMPLEMENTATION LEVELS", total_levels, "Distinct categories"),
        (k4, "HIGH LEVEL RECORDS", high_count, "Records classified as high")
    ]

    for col, label, value, note in metrics:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Implementation Intelligence")

    left, right = st.columns(2)

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Implementation Level Distribution**")

        level_counts = (
            df["implementation_level"]
            .value_counts()
            .rename_axis("Implementation Level")
            .reset_index(name="Number of Schools")
        )

        fig = px.bar(
            level_counts,
            x="Implementation Level",
            y="Number of Schools",
            color="Implementation Level",
            template="plotly_white"
        )

        fig.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Assessment Factor Performance**")

        averages = df[factors].mean().rename(index=factor_labels)
        factor_df = (
            averages.rename_axis("Factor")
            .reset_index(name="Average Score")
        )

        fig = px.bar(
            factor_df,
            x="Average Score",
            y="Factor",
            orientation="h",
            template="plotly_white"
        )

        fig.update_layout(
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_range=[0, 100]
        )

        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Implementation Score Profile")

    score_data = df[["implementation_score"]].reset_index(drop=True)
    score_data["School"] = school_options

    fig = px.line(
        score_data,
        x="School",
        y="implementation_score",
        markers=True,
        template="plotly_white",
        labels={
            "implementation_score": "Implementation Score",
            "School": "School"
        }
    )

    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "This prototype currently uses synthetic data. "
        "The statistics are demonstrations and should not be "
        "interpreted as verified real-world findings."
    )


# =====================================================
# 8. SCHOOL ANALYTICS
# =====================================================

elif page == "School Analytics":

    st.markdown("## School Analytics")
    st.caption("Explore and compare anonymous school records.")

    levels = sorted(
        df["implementation_level"].dropna().unique().tolist()
    )

    selected_levels = st.multiselect(
        "Filter by implementation level",
        options=levels,
        default=levels
    )

    filtered = df[
        df["implementation_level"].isin(selected_levels)
    ].copy()

    filtered["School"] = [
        school_label(i + 1) for i in filtered.index
    ]

    a, b = st.columns(2)

    with a:
        st.metric("Records after filtering", len(filtered))

    with b:
        avg = filtered["implementation_score"].mean()
        st.metric(
            "Average implementation score",
            f"{avg:.1f}%" if not pd.isna(avg) else "N/A"
        )

    if not filtered.empty:

        st.markdown("### School Score Comparison")

        comparison = filtered[
            ["School", "implementation_score"]
        ].set_index("School")

        st.bar_chart(comparison)

        st.markdown("### Compare Assessment Factors")

        chosen_factor = st.selectbox(
            "Select assessment factor",
            factors,
            format_func=lambda x: factor_labels[x]
        )

        factor_comparison = filtered[
            ["School", chosen_factor]
        ].set_index("School")

        st.bar_chart(factor_comparison)

        st.markdown("### School Records")

        safe_records = filtered.drop(
            columns=[
                "school_id",
                "school_name",
                "necta_centre_code"
            ],
            errors="ignore"
        )

        st.dataframe(
            safe_records,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No records match the selected filters.")


# =====================================================
# 9. PREDICTION STUDIO
# =====================================================

elif page == "Prediction Studio":

    st.markdown("## Prediction Studio")
    st.caption("School-level machine learning assessment.")

    st.markdown("""
    <div class="panel">
        <div class="panel-title">01 — Select a School</div>
        <p style="color:#738198;font-size:13px;">
        Select an anonymous school label. Its existing assessment
        scores will automatically load from the dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    selected_school = st.selectbox(
        "Choose school",
        school_options,
        key="prediction_school"
    )

    selected_index = school_options.index(selected_school)
    selected_row = df.iloc[selected_index]

    st.success(f"{selected_school} selected successfully.")

    st.markdown("### 02 — Assessment Indicators")

    st.caption(
        "The sliders are pre-filled using the selected school's "
        "dataset values. You may adjust the scores before prediction."
    )

    with st.form("school_prediction_form"):

        left, right = st.columns(2)

        with left:

            teacher = st.slider(
                "Teacher Preparedness",
                0, 100,
                safe_score(selected_row["teacher_preparedness"]),
                key=f"teacher_{selected_index}"
            )

            materials = st.slider(
                "Learning Materials",
                0, 100,
                safe_score(selected_row["learning_materials"]),
                key=f"materials_{selected_index}"
            )

            infrastructure = st.slider(
                "School Infrastructure",
                0, 100,
                safe_score(selected_row["school_infrastructure"]),
                key=f"infrastructure_{selected_index}"
            )

        with right:

            management = st.slider(
                "School Management",
                0, 100,
                safe_score(selected_row["school_management"]),
                key=f"management_{selected_index}"
            )

            supervision = st.slider(
                "Educational Supervision",
                0, 100,
                safe_score(selected_row["educational_supervision"]),
                key=f"supervision_{selected_index}"
            )

        submitted = st.form_submit_button(
            "GENERATE SCHOOL PREDICTION",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "teacher_preparedness": teacher,
            "learning_materials": materials,
            "school_infrastructure": infrastructure,
            "school_management": management,
            "educational_supervision": supervision
        }], columns=factors)

        try:
            prediction = model.predict(input_data)[0]

            st.divider()
            st.markdown("## 03 — Prediction Results")
            st.markdown(f"### Assessment result: {selected_school}")

            st.success(
                f"Predicted Implementation Level: {prediction}"
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                probability_df = pd.DataFrame({
                    "Implementation Level": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                st.markdown("### Prediction Confidence Profile")

                fig = px.bar(
                    probability_df,
                    x="Implementation Level",
                    y="Probability (%)",
                    color="Implementation Level",
                    template="plotly_white"
                )

                fig.update_layout(
                    showlegend=False,
                    yaxis_range=[0, 100]
                )

                st.plotly_chart(fig, use_container_width=True)

            else:
                st.info(
                    "The loaded model does not expose prediction probabilities."
                )

            st.markdown("### Assessment Profile")

            profile = pd.DataFrame({
                "Assessment Factor": [
                    factor_labels[x] for x in factors
                ],
                "Score": [
                    teacher,
                    materials,
                    infrastructure,
                    management,
                    supervision
                ]
            })

            fig = px.bar(
                profile,
                x="Score",
                y="Assessment Factor",
                orientation="h",
                template="plotly_white",
                text="Score"
            )

            fig.update_layout(xaxis_range=[0, 100])

            st.plotly_chart(fig, use_container_width=True)

            report = pd.DataFrame({
                "School": [selected_school],
                "Predicted Level": [str(prediction)],
                "Teacher Preparedness": [teacher],
                "Learning Materials": [materials],
                "Infrastructure": [infrastructure],
                "Management": [management],
                "Educational Supervision": [supervision]
            })

            st.download_button(
                "DOWNLOAD PREDICTION REPORT",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_school.replace(' ', '_')}_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.warning(
                "Important: This is a prototype prediction based on "
                "synthetic training data. It is not a validated measure "
                "of actual school performance."
            )

        except Exception as error:
            st.error(f"Prediction could not be generated: {error}")


# =====================================================
# 10. DATA EXPLORER
# =====================================================

elif page == "Data Explorer":

    st.markdown("## Data Explorer")
    st.caption("Explore anonymised records and descriptive statistics.")

    first, second = st.columns(2)

    with first:
        st.metric("Total Records", len(df))

    with second:
        st.metric(
            "Average Implementation Score",
            f"{df['implementation_score'].mean():.2f}%"
        )

    st.markdown("### Dataset Preview")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Descriptive Statistics")

    numeric_data = display_df.select_dtypes(include="number")

    st.dataframe(
        numeric_data.describe().round(2),
        use_container_width=True
    )

    csv_data = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "DOWNLOAD ANONYMISED DASHBOARD DATA",
        data=csv_data,
        file_name="CIPS_Anonymised_Dashboard_Data.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "The download contains dashboard display data, not the original "
        "identifying school fields."
    )


# =====================================================
# 11. ABOUT THE SYSTEM
# =====================================================

elif page == "About the System":

    st.markdown("## About CIPS")

    st.markdown("""
    ### Curriculum Implementation Prediction System

    CIPS is an education data science prototype designed to
    explore curriculum implementation indicators through
    interactive analytics and machine learning.

    ### Strategic Objectives

    - Analyse curriculum implementation indicators.
    - Explore factors associated with implementation.
    - Generate machine learning predictions.
    - Support evidence-informed education planning.
    - Present analytical findings through interactive dashboards.

    ### Core Assessment Indicators

    1. Teacher Preparedness
    2. Learning Materials
    3. School Infrastructure
    4. School Management
    5. Educational Supervision

    ### Technology Stack

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Plotly

    ### Data Transparency

    This version uses synthetic data for demonstration,
    development and testing purposes. Predictions and
    statistics must not be interpreted as verified
    real-world school performance.
    """)

    st.info(
        "CIPS is a prototype intended to support "
        "education analytics and evidence-informed planning."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    CIPS | CURRICULUM IMPLEMENTATION PREDICTION SYSTEM
    <br>
    EDUCATION INTELLIGENCE • DATA SCIENCE • MACHINE LEARNING
    <br>
    VERSION 3.1
</div>
""", unsafe_allow_html=True)
