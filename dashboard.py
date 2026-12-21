
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CIPS | Curriculum Implementation Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. CONSTANTS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "random_forest_model.pkl"
)

FEATURES = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision"
]

TARGET = "implementation_level"

FACTOR_LABELS = {
    "teacher_preparedness": "Teacher Preparedness",
    "learning_materials": "Learning Materials",
    "school_infrastructure": "School Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision"
}

COLORS = {
    "navy": "#102B46",
    "blue": "#20547A",
    "cyan": "#60C5FF",
    "background": "#F4F7FB"
}

# =====================================================
# 3. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "menu_open" not in st.session_state:
    st.session_state.menu_open = False

# =====================================================
# 4. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: #F4F7FB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Main header */

.cips-header {
    background: linear-gradient(120deg, #102B46, #20547A);
    padding: 24px;
    border-radius: 15px;
    color: white;
    margin-bottom: 20px;
}

.cips-header h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 5px;
}

.cips-header p {
    color: #C8E5F8;
    margin: 0;
}

/* Landing hero */

.hero {
    background: linear-gradient(120deg, #102B46, #20547A);
    padding: 45px 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    line-height: 1.2;
}

.hero p {
    color: #D5E8F5;
    font-size: 17px;
}

/* Cards */

.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E1E8F0;
    min-height: 135px;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #102B46;
    margin-bottom: 8px;
}

.info-card p {
    color: #64748B;
    font-size: 14px;
}

/* Navigation panel */

.nav-panel {
    background: #102B46;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 20px;
}

.nav-title {
    color: #60C5FF;
    font-size: 20px;
    font-weight: bold;
    margin-bottom: 12px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    transition: 0.2s;
}

/* Metrics */

[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
}

/* Footer */

.cips-footer {
    text-align: center;
    color: #64748B;
    padding: 25px;
    border-top: 1px solid #E1E8F0;
    margin-top: 40px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 5. LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    if not os.path.exists(DATA_PATH):
        return None

    data = pd.read_csv(DATA_PATH)

    required = FEATURES + [
        "school_id",
        "school_name",
        TARGET
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    for col in FEATURES:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=FEATURES + [TARGET]
    )

    return data


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset error: {error}")
    st.stop()

if df is None:
    st.error(
        "Dataset not found. Check the data/processed folder."
    )
    st.stop()

# =====================================================
# 6. MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model(data):

    # First try the existing saved model.
    if os.path.exists(MODEL_PATH):

        try:
            saved_model = joblib.load(MODEL_PATH)

            saved_model.predict(
                data[FEATURES].iloc[:1]
            )

            return saved_model, "Saved Random Forest Model"

        except Exception:
            pass

    # Fallback: train a demonstration model.
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(
        data[FEATURES],
        data[TARGET]
    )

    return model, "Demonstration Random Forest Model"


model, model_name = load_model(df)

# =====================================================
# 7. HAMBURGER NAVIGATION
# =====================================================

menu_items = [
    ("Home", "Home", "🏠"),
    ("Executive Overview", "Executive Overview", "📊"),
    ("School Analytics", "School Analytics", "🏫"),
    ("Prediction Studio", "Prediction Studio", "🧠"),
    ("Data Explorer", "Data Explorer", "📁"),
    ("Education Gallery", "Education Gallery", "🖼️"),
    ("About CIPS", "About CIPS", "ℹ️")
]

header_left, header_middle, header_right = st.columns(
    [1, 7, 1]
)

with header_left:

    if st.button(
        "☰",
        key="hamburger",
        help="Open navigation menu",
        use_container_width=True
    ):
        st.session_state.menu_open = (
            not st.session_state.menu_open
        )
        st.rerun()

with header_middle:

    st.markdown("""
    <div class="cips-header">
        <h1>🎓 CIPS</h1>
        <p>Curriculum Implementation Prediction System</p>
    </div>
    """, unsafe_allow_html=True)

with header_right:

    st.markdown("""
    <div style="text-align:right;padding-top:12px;">
        <span style="font-size:25px;color:#102B46;">
        CIPS
        </span>
    </div>
    """, unsafe_allow_html=True)

if st.session_state.menu_open:

    st.markdown(
        '<div class="nav-panel">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nav-title">MAIN NAVIGATION</div>',
        unsafe_allow_html=True
    )

    nav_columns = st.columns(2)

    for index, (label, page, icon) in enumerate(menu_items):

        with nav_columns[index % 2]:

            active = st.session_state.page == page

            button_label = (
                f"✓ {icon} {label}"
                if active
                else f"{icon} {label}"
            )

            if st.button(
                button_label,
                key=f"nav_{page}",
                use_container_width=True
            ):

                st.session_state.page = page
                st.session_state.menu_open = False
                st.rerun()

    st.markdown(
        '<p style="color:#C8E5F8;text-align:center;">'
        'BUCHOSA DISTRICT | CIPS'
        '</p></div>',
        unsafe_allow_html=True
    )

# =====================================================
# 8. HELPER FUNCTIONS
# =====================================================

def show_factor_chart(data):

    averages = data[FEATURES].mean().reset_index()

    averages.columns = ["Factor", "Score"]

    averages["Factor"] = averages["Factor"].map(
        FACTOR_LABELS
    )

    fig = px.bar(
        averages,
        x="Score",
        y="Factor",
        orientation="h",
        title="Average Predictive Factor Scores",
        text_auto=".1f"
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Average Score",
        yaxis_title="",
        xaxis_range=[0, 100]
    )

    return fig


def show_radar(row):

    labels = [
        FACTOR_LABELS[f] for f in FEATURES
    ]

    values = [
        float(row[f]) for f in FEATURES
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name="School Profile"
    ))

    fig.update_layout(
        title="School Predictive Factor Profile",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        template="plotly_white"
    )

    return fig


# =====================================================
# 9. HOME / LANDING PAGE
# =====================================================

page = st.session_state.page

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Curriculum Implementation<br>
        Prediction System</h1>

        <p>
        Transforming Education Through Data Science.
        </p>

        <p>
        A data-driven platform for assessing and predicting
        the implementation of Tanzania's 2023 Ordinary
        Secondary Education Curriculum.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Explore CIPS")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Analytics</h3>
            <p>Explore school performance and predictive
            factor indicators.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Analytics", key="home_analytics",
                     use_container_width=True):
            st.session_state.page = "School Analytics"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 Prediction Studio</h3>
            <p>Estimate curriculum implementation levels
            using machine learning.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Prediction Studio",
                     key="home_prediction",
                     use_container_width=True):
            st.session_state.page = "Prediction Studio"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>📁 Data Explorer</h3>
            <p>Inspect and download the available
            school dataset.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Data", key="home_data",
                     use_container_width=True):
            st.session_state.page = "Data Explorer"
            st.rerun()

    st.markdown("---")

    st.subheader("About the Project")

    st.write("""
    CIPS is an experimental educational Data Science
    project focusing on the prediction and assessment of
    curriculum implementation in Ordinary Secondary Schools
    in Buchosa District, Mwanza Region.
    """)

    st.info(
        "Current demonstration dataset: 24 schools. "
        "The available records are synthetic/hypothetical, "
        "not verified school assessment results."
    )

# =====================================================
# 10. EXECUTIVE OVERVIEW
# =====================================================

elif page == "Executive Overview":

    st.title("Executive Overview")

    st.caption(
        "Curriculum Implementation Performance Dashboard"
    )

    total_schools = df["school_id"].nunique()

    average_score = (
        df["implementation_score"].mean()
        if "implementation_score" in df.columns
        else np.nan
    )

    levels = df[TARGET].value_counts()

    a, b, c, d = st.columns(4)

    a.metric("Schools", total_schools)

    b.metric(
        "Average Implementation Score",
        f"{average_score:.1f}" if pd.notna(average_score) else "N/A"
    )

    c.metric("High Implementation", int(levels.get("High", 0)))

    d.metric("Low Implementation", int(levels.get("Low", 0)))

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            df,
            names=TARGET,
            title="Implementation Level Distribution",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.plotly_chart(
            show_factor_chart(df),
            use_container_width=True
        )

    st.warning(
        "All statistics on this page describe the "
        "synthetic demonstration dataset."
    )

# =====================================================
# 11. SCHOOL ANALYTICS
# =====================================================

elif page == "School Analytics":

    st.title("🏫 School Analytics")

    st.write(
        "Explore school-level curriculum implementation "
        "and the five predictive factors."
    )

    selected_school = st.selectbox(
        "Select School",
        sorted(df["school_name"].unique())
    )

    school = df[
        df["school_name"] == selected_school
    ].iloc[0]

    st.markdown("---")

    a, b, c = st.columns(3)

    a.metric("School", school["school_name"])
    b.metric("Implementation Level", school[TARGET])

    if "implementation_score" in df.columns:
        c.metric(
            "Implementation Score",
            f"{school['implementation_score']:.2f}"
        )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            show_radar(school),
            use_container_width=True
        )

    with right:

        values = pd.DataFrame({
            "Factor": [
                FACTOR_LABELS[f] for f in FEATURES
            ],
            "Score": [
                school[f] for f in FEATURES
            ]
        })

        fig = px.bar(
            values,
            x="Factor",
            y="Score",
            title="School Factor Assessment",
            text_auto=".1f"
        )

        fig.update_layout(
            template="plotly_white",
            yaxis_range=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("All School Comparison")

    comparison = df[
        ["school_name", "implementation_level"]
        + FEATURES
    ]

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "These school profiles are hypothetical demonstration "
        "records, not verified assessments."
    )

# =====================================================
# 12. PREDICTION STUDIO
# =====================================================

elif page == "Prediction Studio":

    st.title("🧠 Prediction Studio")

    st.write(
        "Estimate curriculum implementation level "
        "using five predictive factors."
    )

    st.caption(f"Model: {model_name}")

    st.info(
        "Enter assessment scores from 0 to 100. "
        "The current model is for demonstration using "
        "hypothetical records."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            teacher = st.slider(
                "Teacher Preparedness",
                0, 100, 60
            )

            materials = st.slider(
                "Teaching and Learning Materials",
                0, 100, 60
            )

            infrastructure = st.slider(
                "School Infrastructure",
                0, 100, 60
            )

        with col2:

            management = st.slider(
                "School Management",
                0, 100, 60
            )

            supervision = st.slider(
                "Educational Supervision",
                0, 100, 60
            )

        submitted = st.form_submit_button(
            "🔍 Predict Implementation Level",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [[
                teacher,
                materials,
                infrastructure,
                management,
                supervision
            ]],
            columns=FEATURES
        )

        try:

            prediction = model.predict(input_data)[0]

            st.markdown("---")

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Implementation Level: {prediction}"
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                probability_df = pd.DataFrame({
                    "Level": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                probability_df["Probability (%)"] = (
                    probability_df["Probability (%)"].round(2)
                )

                st.subheader("Model Class Probabilities")

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.bar(
                    probability_df,
                    x="Level",
                    y="Probability (%)",
                    text_auto=".1f",
                    title="Prediction Probability Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.warning(
                "This is an experimental prediction based on "
                "synthetic training data. It is not a validated "
                "assessment of an actual school."
            )

        except Exception as error:

            st.error(f"Prediction error: {error}")

# =====================================================
# 13. DATA EXPLORER
# =====================================================

elif page == "Data Explorer":

    st.title("📁 Data Explorer")

    st.write(
        "Explore the available curriculum implementation dataset."
    )

    search = st.text_input(
        "Search by school name or school ID"
    )

    filtered = df.copy()

    if search:

        filtered = filtered[
            filtered["school_name"].str.contains(
                search,
                case=False,
                na=False
            )
            |
            filtered["school_id"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    level_filter = st.multiselect(
        "Filter by Implementation Level",
        options=sorted(df[TARGET].unique()),
        default=sorted(df[TARGET].unique())
    )

    filtered = filtered[
        filtered[TARGET].isin(level_filter)
    ]

    st.metric("Records Displayed", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset CSV",
        data=csv_data,
        file_name="CIPS_Buchosa_Data.csv",
        mime="text/csv"
    )

# =====================================================
# 14. EDUCATION GALLERY
# =====================================================

elif page == "Education Gallery":

    st.title("🖼️ Education Gallery")

    st.write(
        "Educational activities and curriculum "
        "implementation documentation."
    )

    st.info(
        "The gallery is ready for verified school photographs, "
        "classroom activities and teaching demonstrations. "
        "No illustrative photographs are presented as real "
        "Buchosa school evidence."
    )

# =====================================================
# 15. ABOUT CIPS
# =====================================================

elif page == "About CIPS":

    st.title("About CIPS")

    st.subheader(
        "Curriculum Implementation Prediction System"
    )

    st.write("""
    CIPS is an experimental Data Science and Machine Learning
    platform designed to assess and predict the implementation
    of the 2023 Ordinary Secondary Education Curriculum
    in Tanzania.
    """)

    st.markdown("### Five Predictive Factors")

    for factor in FEATURES:

        st.write(
            f"• {FACTOR_LABELS[factor]}"
        )

    st.markdown("### Research Location")

    st.write(
        "Buchosa District, Mwanza Region, Tanzania."
    )

    st.markdown("### Technology Stack")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Plotly
    - Scikit-learn
    - Random Forest Classification
    """)

    st.markdown("### Founder & Developer")

    st.write("Enzi Jasper")

    st.caption(
        "CIPS | Transforming Education Through Data Science."
    )

# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("""
<div class="cips-footer">
    <strong>CIPS</strong><br>
    Curriculum Implementation Prediction System<br>
    Transforming Education Through Data Science.<br>
    Founder & Developer: Enzi Jasper<br>
    © 2026
</div>
""", unsafe_allow_html=True)
