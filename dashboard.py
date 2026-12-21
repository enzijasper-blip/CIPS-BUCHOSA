
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CIPS | Education Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. BRAND IDENTITY
# =========================================================

FOUNDER = "Enzi Jasper"

MOTTO = (
    "Designed and developed with a passion for "
    "Education Data Science and Artificial Intelligence."
)

# Educational photographs used for decoration only.
PHOTOS = {
    "school": (
        "https://images.unsplash.com/photo-1580582932707-520aed937b7b"
        "?auto=format&fit=crop&w=1400&q=85"
    ),
    "teacher": (
        "https://images.unsplash.com/photo-1509062522246-3755977927d7"
        "?auto=format&fit=crop&w=900&q=85"
    ),
    "books": (
        "https://images.unsplash.com/photo-1497633762265-9d179a990aa6"
        "?auto=format&fit=crop&w=900&q=85"
    ),
    "computer": (
        "https://images.unsplash.com/photo-1516321318423-f06f85e504b3"
        "?auto=format&fit=crop&w=900&q=85"
    ),
    "library": (
        "https://images.unsplash.com/photo-1507842217343-583bb7270b66"
        "?auto=format&fit=crop&w=900&q=85"
    )
}

# =========================================================
# 3. PREMIUM CSS
# =========================================================

st.markdown("""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F2F6FC;
    color: #142D4E;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #071B3A 0%, #103C70 100%
    );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    max-width: 1550px;
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        110deg,
        rgba(5, 26, 59, .97),
        rgba(10, 71, 122, .90),
        rgba(0, 128, 145, .83)
    );
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 12px 35px rgba(10, 40, 80, .15);
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 900;
    line-height: 1.2;
}

.hero p {
    color: #DCEEFF;
    font-size: 14px;
}

.eyebrow {
    color: #8DE3E0;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.section-heading {
    color: #102E55;
    font-size: 21px;
    font-weight: 850;
}

.kpi-card {
    background: white;
    border: 1px solid #E3EAF5;
    border-radius: 17px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 5px 20px rgba(20, 45, 78, .05);
}

.kpi-label {
    color: #75849A;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.kpi-value {
    color: #12345B;
    font-size: 29px;
    font-weight: 900;
    margin-top: 10px;
}

.kpi-note {
    color: #8795A8;
    font-size: 11px;
    margin-top: 4px;
}

.panel {
    background: white;
    border: 1px solid #E4EBF5;
    border-radius: 17px;
    padding: 19px;
    margin-bottom: 16px;
    box-shadow: 0 5px 20px rgba(20, 45, 78, .035);
}

.panel-title {
    font-size: 17px;
    font-weight: 850;
    color: #15365F;
}

.photo-caption {
    color: #526780;
    font-weight: 700;
    font-size: 13px;
    padding-top: 5px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EBF5;
    padding: 15px;
    border-radius: 15px;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    border-radius: 10px;
    font-weight: 800;
    min-height: 43px;
}

.footer {
    text-align: center;
    padding: 28px 10px;
    color: #7C8DA4;
    font-size: 11px;
    letter-spacing: .5px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. FILE PATHS
# =========================================================

MODEL_PATH = Path("models/random_forest_model.pkl")

DATA_PATH = Path(
    "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

if not MODEL_PATH.exists():
    st.error("Prediction model was not found.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Dataset was not found.")
    st.stop()


# =========================================================
# 5. LOAD MODEL AND DATA
# =========================================================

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
    st.error(f"System loading error: {error}")
    st.stop()


# =========================================================
# 6. DATA VALIDATION
# =========================================================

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
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()


# =========================================================
# 7. HELPER FUNCTIONS
# =========================================================

def school_label(number):
    """Create anonymous school labels."""
    result = ""

    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result

    return f"School {result}"


def safe_score(value):
    """Convert scores to valid slider values."""
    if pd.isna(value):
        return 0

    return max(
        0,
        min(100, int(round(float(value))))
    )


school_options = [
    school_label(i + 1)
    for i in range(len(df))
]

display_df = df.copy()

display_df["School"] = school_options

display_df.drop(
    columns=[
        "school_id",
        "school_name",
        "necta_centre_code"
    ],
    errors="ignore",
    inplace=True
)

display_df = display_df[
    ["School"] +
    [c for c in display_df.columns if c != "School"]
]


# =========================================================
# 8. SIDEBAR
# =========================================================

st.sidebar.markdown("# 🎓 CIPS")

st.sidebar.caption("EDUCATION INTELLIGENCE PLATFORM")

st.sidebar.divider()

pages = [
    "Executive Overview",
    "School Analytics",
    "Prediction Studio",
    "Education Gallery",
    "Data Explorer",
    "About the System"
]

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    pages
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("System Online")
st.sidebar.info("Data Type: Synthetic")
st.sidebar.caption("CIPS | Version 4.0")

st.sidebar.divider()

st.sidebar.markdown("### TECHNOLOGY")
st.sidebar.caption("Python • Streamlit")
st.sidebar.caption("Pandas • Scikit-learn")
st.sidebar.caption("Plotly • Machine Learning")

st.sidebar.divider()

st.sidebar.markdown("### FOUNDER")
st.sidebar.markdown(f"**{FOUNDER}**")
st.sidebar.caption("CIPS Founder & Developer")


# =========================================================
# 9. GLOBAL HERO HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        EDUCATION INTELLIGENCE • DATA SCIENCE • AI
    </div>

    <h1>
        Curriculum Implementation<br>
        Prediction System
    </h1>

    <p>
        Turning education data into meaningful insights
        through analytics and machine learning.
    </p>

    <p>
        <b>Founder & Developer: Enzi Jasper</b>
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    st.markdown(
        '<div class="section-heading">Executive Overview</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "A consolidated view of curriculum implementation indicators."
    )

    total_records = len(df)

    average_score = pd.to_numeric(
        df["implementation_score"],
        errors="coerce"
    ).mean()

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
        (
            k1,
            "SCHOOL RECORDS",
            total_records,
            "Dataset records"
        ),
        (
            k2,
            "AVERAGE SCORE",
            f"{average_score:.1f}%" if pd.notna(average_score) else "N/A",
            "Mean implementation score"
        ),
        (
            k3,
            "IMPLEMENTATION LEVELS",
            total_levels,
            "Distinct categories"
        ),
        (
            k4,
            "HIGH LEVEL RECORDS",
            high_count,
            "Records classified as high"
        )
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

        st.markdown(
            '<div class="panel-title">Implementation Level Distribution</div>',
            unsafe_allow_html=True
        )

        level_counts = (
            df["implementation_level"]
            .value_counts()
            .rename_axis("Implementation Level")
            .reset_index(name="Number of Records")
        )

        fig = px.bar(
            level_counts,
            x="Implementation Level",
            y="Number of Records",
            color="Implementation Level",
            template="plotly_white"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown('</div>', unsafe_allow_html=True)

    with right:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown(
            '<div class="panel-title">Assessment Factor Performance</div>',
            unsafe_allow_html=True
        )

        numeric_factors = df[factors].apply(
            pd.to_numeric,
            errors="coerce"
        )

        averages = numeric_factors.mean().rename(
            index=factor_labels
        )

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
            xaxis_range=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Implementation Score Profile")

    score_data = pd.DataFrame({
        "School": school_options,
        "Implementation Score": pd.to_numeric(
            df["implementation_score"],
            errors="coerce"
        )
    })

    fig = px.line(
        score_data,
        x="School",
        y="Implementation Score",
        markers=True,
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "This prototype uses synthetic data. "
        "These statistics are demonstrations and are not "
        "verified real-world school findings."
    )


# =========================================================
# 11. SCHOOL ANALYTICS
# =========================================================

elif page == "School Analytics":

    st.markdown("## School Analytics")

    st.caption(
        "Explore and compare anonymous school records."
    )

    levels = sorted(
        df["implementation_level"]
        .dropna()
        .unique()
        .tolist()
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
        school_label(i + 1)
        for i in filtered.index
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Records after filtering",
            len(filtered)
        )

    with col2:

        average = pd.to_numeric(
            filtered["implementation_score"],
            errors="coerce"
        ).mean()

        st.metric(
            "Average implementation score",
            f"{average:.1f}%" if pd.notna(average) else "N/A"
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

        st.markdown("### Anonymous School Records")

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

        st.warning(
            "No records match the selected filters."
        )


# =========================================================
# 12. PREDICTION STUDIO
# =========================================================

elif page == "Prediction Studio":

    st.markdown("## Prediction Studio")

    st.caption(
        "Explore school-level machine learning predictions."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">
            01 — Select a School
        </div>
        <p>
            Select an anonymous school label. Its existing
            assessment scores will automatically load from
            the dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    selected_school = st.selectbox(
        "Choose school",
        school_options,
        key="prediction_school"
    )

    selected_index = school_options.index(
        selected_school
    )

    selected_row = df.iloc[selected_index]

    st.success(
        f"{selected_school} selected successfully."
    )

    st.markdown("### 02 — Assessment Indicators")

    st.caption(
        "The values below are pre-filled from the selected "
        "dataset record. You may adjust them before prediction."
    )

    with st.form("school_prediction_form"):

        left, right = st.columns(2)

        with left:

            teacher = st.slider(
                "Teacher Preparedness",
                0,
                100,
                safe_score(
                    selected_row["teacher_preparedness"]
                ),
                key=f"teacher_{selected_index}"
            )

            materials = st.slider(
                "Learning Materials",
                0,
                100,
                safe_score(
                    selected_row["learning_materials"]
                ),
                key=f"materials_{selected_index}"
            )

            infrastructure = st.slider(
                "School Infrastructure",
                0,
                100,
                safe_score(
                    selected_row["school_infrastructure"]
                ),
                key=f"infrastructure_{selected_index}"
            )

        with right:

            management = st.slider(
                "School Management",
                0,
                100,
                safe_score(
                    selected_row["school_management"]
                ),
                key=f"management_{selected_index}"
            )

            supervision = st.slider(
                "Educational Supervision",
                0,
                100,
                safe_score(
                    selected_row["educational_supervision"]
                ),
                key=f"supervision_{selected_index}"
            )

        submitted = st.form_submit_button(
            "🚀 GENERATE SCHOOL PREDICTION",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [{
                "teacher_preparedness": teacher,
                "learning_materials": materials,
                "school_infrastructure": infrastructure,
                "school_management": management,
                "educational_supervision": supervision
            }],
            columns=factors
        )

        try:

            prediction = model.predict(input_data)[0]

            st.divider()

            st.markdown("## 03 — Prediction Results")

            st.markdown(
                f"### Assessment result: {selected_school}"
            )

            st.success(
                f"Predicted Implementation Level: {prediction}"
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                probability_df = pd.DataFrame({
                    "Implementation Level": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                st.markdown(
                    "### Prediction Probability Profile"
                )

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

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "The loaded model does not expose "
                    "prediction probabilities."
                )

            st.markdown("### Assessment Profile")

            profile = pd.DataFrame({
                "Assessment Factor": [
                    factor_labels[x]
                    for x in factors
                ],
                "Score": [
                    teacher,
                    materials,
                    infrastructure,
                    management,
                    supervision
     
