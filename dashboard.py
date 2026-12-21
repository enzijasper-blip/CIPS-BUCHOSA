
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CIPS | Interactive Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10243A, #173D59);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #10243A, #176B87);
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 25px rgba(16,36,58,.12);
}

.hero h1 {
    font-size: 30px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #D9EAF2;
    margin: 0;
}

.kpi {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E5EAF0;
    box-shadow: 0 5px 18px rgba(16,36,58,.05);
    min-height: 115px;
}

.kpi-label {
    font-size: 12px;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
}

.kpi-value {
    font-size: 29px;
    font-weight: 800;
    color: #10243A;
    margin-top: 8px;
}

.section-title {
    font-size: 19px;
    font-weight: 800;
    color: #10243A;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 14px;
    border: 1px solid #E5EAF0;
}

.stButton button, .stDownloadButton button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.footer {
    text-align: center;
    color: #64748B;
    padding: 25px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL AND DATA
# ==========================================

MODEL_PATH = Path("models/random_forest_model.pkl")
DATA_PATH = Path(
    "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

if not MODEL_PATH.exists():
    st.error("Machine learning model not found.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Dataset not found.")
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

model = load_model(str(MODEL_PATH))
df = load_data(str(DATA_PATH))

# Anonymous labels for dashboard display only
def make_label(number):
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return "School " + result

display_df = df.copy()
display_df["School"] = [
    make_label(i + 1) for i in range(len(display_df))
]

# Hide identifying columns from dashboard views
display_df = display_df.drop(
    columns=["school_id", "school_name", "necta_centre_code"],
    errors="ignore"
)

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
    "school_infrastructure": "Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision"
}

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 📊 CIPS")
st.sidebar.caption("INTERACTIVE ANALYTICS PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "School Analytics",
        "Prediction Studio",
        "Data Explorer",
        "About CIPS"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("Dashboard Active")
st.sidebar.info("Data: Synthetic")
st.sidebar.caption("CIPS Prototype | Version 2.0")

# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Curriculum Implementation Prediction System</h1>
    <p>Interactive Education Analytics & Machine Learning Dashboard</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown("## 📊 Executive Overview")
    st.caption(
        "Monitor curriculum implementation indicators "
        "through interactive analytics."
    )

    total = len(df)
    classes = df["implementation_level"].nunique()
    average = df["implementation_score"].mean()

    high = (
        df["implementation_level"].astype(str).str.lower()
        == "high"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("SCHOOL RECORDS", total),
        ("IMPLEMENTATION CLASSES", classes),
        ("AVERAGE SCORE", f"{average:.1f}%"),
        ("HIGH IMPLEMENTATION", high)
    ]

    for col, item in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">{item[0]}</div>
                    <div class="kpi-value">{item[1]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown('<div class="section-title">Implementation Insights</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        st.markdown("#### Implementation Level Distribution")

        counts = df["implementation_level"].value_counts()
        st.bar_chart(counts)

    with right:
        st.markdown("#### Average Assessment Factors")

        averages = df[factors].mean()
        averages.index = [
            factor_labels[x] for x in averages.index
        ]
        st.bar_chart(averages)

    st.markdown('<div class="section-title">Score Distribution</div>',
                unsafe_allow_html=True)

    st.area_chart(
        df["implementation_score"].reset_index(drop=True)
    )

    st.info(
        "This dashboard currently uses synthetic data "
        "for prototype demonstration."
    )

# ==========================================
# SCHOOL ANALYTICS
# ==========================================

elif page == "School Analytics":

    st.markdown("## 🏫 School Analytics")
    st.caption("Explore implementation indicators using filters.")

    selected_level = st.multiselect(
        "Filter by Implementation Level",
        options=sorted(df["implementation_level"].dropna().unique()),
        default=sorted(df["implementation_level"].dropna().unique())
    )

    filtered = df[
        df["implementation_level"].isin(selected_level)
    ].copy()

    st.metric("Filtered Records", len(filtered))

    if not filtered.empty:

        left, right = st.columns(2)

        with left:
            st.markdown("#### Implementation Scores")
            st.bar_chart(
                filtered["implementation_score"].reset_index(drop=True)
            )

        with right:
            st.markdown("#### Implementation Levels")
            st.bar_chart(
                filtered["implementation_level"].value_counts()
            )

        st.markdown("#### Factor Comparison")

        factor_choice = st.selectbox(
            "Choose an assessment factor",
            factors,
            format_func=lambda x: factor_labels[x]
        )

        st.bar_chart(
            filtered[factor_choice].reset_index(drop=True)
        )

        st.markdown("#### Records")
        records = filtered.copy()
        records["School"] = [
            make_label(i + 1) for i in filtered.index
        ]

        records = records.drop(
            columns=[
                "school_id",
                "school_name",
                "necta_centre_code"
            ],
            errors="ignore"
        )

        st.dataframe(
            records,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No records match the selected filter.")

# ==========================================
# PREDICTION STUDIO
# ==========================================

elif page == "Prediction Studio":

    st.markdown("## 🎯 Prediction Studio")

    st.write(
        "Adjust the five assessment indicators "
        "to generate a model prediction."
    )

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:
            teacher = st.slider(
                "Teacher Preparedness",
                0, 100, 70
            )

            materials = st.slider(
                "Learning Materials",
                0, 100, 65
            )

            infrastructure = st.slider(
                "School Infrastructure",
                0, 100, 60
            )

        with right:
            management = st.slider(
                "School Management",
                0, 100, 75
            )

            supervision = st.slider(
                "Educational Supervision",
                0, 100, 70
            )

        submitted = st.form_submit_button(
            "🚀 GENERATE PREDICTION",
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

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        st.divider()
        st.markdown("### Prediction Results")

        st.success(
            f"Predicted Implementation Level: {prediction}"
        )

        a, b = st.columns(2)

        with a:
            st.markdown("#### Prediction Probability")

            probability_df = pd.DataFrame({
                "Probability (%)": probabilities * 100
            }, index=model.classes_)

            st.bar_chart(probability_df)

        with b:
            st.markdown("#### Assessment Profile")

            scores = pd.DataFrame({
                "Score": [
                    teacher,
                    materials,
                    infrastructure,
                    management,
                    supervision
                ]
            }, index=[
                "Teacher Preparedness",
                "Learning Materials",
                "Infrastructure",
                "Management",
                "Supervision"
            ])

            st.bar_chart(scores)

        st.warning(
            "Prototype notice: this prediction is based on "
            "synthetic training data. It is not a validated "
            "assessment of actual school performance."
        )

# ==========================================
# DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.markdown("## 📁 Data Explorer")

    st.caption(
        "Explore the dataset currently loaded in the dashboard."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric(
            "Average Implementation Score",
            f"{df['implementation_score'].mean():.2f}%"
        )

    st.markdown("#### Dataset Preview")

    explorer = display_df.copy()

    st.dataframe(
        explorer,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Descriptive Statistics")

    st.dataframe(
        explorer.select_dtypes(include="number").describe(),
        use_container_width=True
    )

    csv_data = explorer.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ DOWNLOAD DISPLAY DATA",
        data=csv_data,
        file_name="CIPS_Dashboard_Data.csv",
        mime="text/csv",
        use_container_width=True
    )

# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "About CIPS":

    st.markdown("## ℹ️ About CIPS")

    st.write("""
    **CIPS** means Curriculum Implementation Prediction System.

    This project explores the use of Data Science and
    Machine Learning to predict implementation levels
    of the 2023 Ordinary Secondary Education Curriculum.

    ### Project Objectives

    - Explore factors associated with curriculum implementation.
    - Develop machine learning prediction models.
    - Provide interactive education analytics.
    - Support evidence-informed education planning.

    ### Predictive Factors

    - Teacher Preparedness
    - Learning Materials
    - School Infrastructure
    - School Management
    - Educational Supervision

    ### Technology Stack

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Joblib

    ### Data Notice

    The current version uses synthetic data for
    demonstration purposes only.

    Predictions and statistics must not be interpreted
    as actual school performance or validated findings.

    The dataset may be replaced with properly collected,
    authorized and quality-checked real-world data in
    a future version. The model must then be retrained
    and evaluated.
    """)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
CIPS | EDUCATION DATA SCIENCE & MACHINE LEARNING<br>
INTERACTIVE DASHBOARD VERSION 2.0
</div>
""", unsafe_allow_html=True)
