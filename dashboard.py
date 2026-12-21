
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Curriculum Implementation Prediction Model | CIPS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FA;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10243A, #183B56);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #10243A;
    letter-spacing: -1px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
}

.kpi-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #0D9488;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
}

.kpi-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #10243A;
    font-size: 27px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #64748B;
    padding: 20px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL AND DATA
# ==========================================

model_path = Path("models/random_forest_model.pkl")
data_path = Path(
    "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
)

if not model_path.exists():
    st.error("Random Forest model not found.")
    st.stop()

model = joblib.load(model_path)

if not data_path.exists():
    st.error("Dataset not found. Check data/processed folder.")
    st.stop()

df = pd.read_csv(data_path)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# 📊 CIPS")

st.sidebar.caption(
    "CURRICULUM IMPLEMENTATION PREDICTION SYSTEM"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "School Prediction",
        "Dataset Explorer",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption("EDUCATION DATA SCIENCE PROJECT")
st.sidebar.caption("Prototype Version 1.0")

# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'CURRICULUM IMPLEMENTATION PREDICTION MODEL'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'A Data-Driven Machine Learning Approach to Predicting '
    "Implementation of Tanzania's 2023 Ordinary Secondary "
    'Education Curriculum'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("### 📊 PROJECT OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">SCHOOL RECORDS</div>
            <div class="kpi-value">{len(df)}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">ML ALGORITHMS</div>
            <div class="kpi-value">02</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">PREDICTION CLASSES</div>
            <div class="kpi-value">
                {df['implementation_level'].nunique()}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">DATA TYPE</div>
            <div class="kpi-value">SYNTHETIC</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Implementation Level Distribution")

        counts = df["implementation_level"].value_counts()

        st.bar_chart(counts)

    with right:
        st.markdown("#### Average Assessment Scores")

        factors = [
            "teacher_preparedness",
            "learning_materials",
            "school_infrastructure",
            "school_management",
            "educational_supervision"
        ]

        averages = df[factors].mean()

        averages.index = [
            "Teacher Preparedness",
            "Learning Materials",
            "Infrastructure",
            "School Management",
            "Educational Supervision"
        ]

        st.bar_chart(averages)

    st.markdown("#### School Records")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "All records currently displayed are synthetic "
        "data created for prototype development."
    )

# ==========================================
# SCHOOL PREDICTION PAGE
# ==========================================

elif page == "School Prediction":

    st.markdown("### 🎯 SCHOOL IMPLEMENTATION PREDICTION")

    st.write("Enter assessment scores from 0 to 100.")

    school = st.text_input("School Name", "")

    col1, col2 = st.columns(2)

    with col1:
        teacher = st.slider(
            "Teacher Preparedness", 0, 100, 70
        )

        materials = st.slider(
            "Learning Materials", 0, 100, 65
        )

        infrastructure = st.slider(
            "School Infrastructure", 0, 100, 60
        )

    with col2:
        management = st.slider(
            "School Management", 0, 100, 75
        )

        supervision = st.slider(
            "Educational Supervision", 0, 100, 70
        )

    if st.button(
        "🚀 GENERATE PREDICTION",
        use_container_width=True
    ):

        if not school.strip():
            st.error("Please enter a school name.")
            st.stop()

        new_data = pd.DataFrame([{
            "teacher_preparedness": teacher,
            "learning_materials": materials,
            "school_infrastructure": infrastructure,
            "school_management": management,
            "educational_supervision": supervision
        }])

        prediction = model.predict(new_data)[0]

        probabilities = model.predict_proba(new_data)[0]

        st.divider()

        st.markdown("### PREDICTION RESULTS")

        st.success(
            f"Assessment processed for {school}"
        )

        st.metric(
            "Predicted Implementation Level",
            prediction
        )

        probability_data = pd.DataFrame({
            "Implementation Level": model.classes_,
            "Probability (%)": probabilities * 100
        })

        a, b = st.columns(2)

        with a:
            st.markdown("#### Prediction Probability")

            st.bar_chart(
                probability_data.set_index(
                    "Implementation Level"
                )
            )

        with b:
            st.markdown("#### School Assessment Profile")

            score_data = pd.DataFrame({
                "Factor": [
                    "Teacher Preparedness",
                    "Learning Materials",
                    "Infrastructure",
                    "Management",
                    "Supervision"
                ],
                "Score": [
                    teacher,
                    materials,
                    infrastructure,
                    management,
                    supervision
                ]
            })

            st.bar_chart(
                score_data.set_index("Factor")
            )

        st.warning(
            "This prototype prediction is based on synthetic "
            "training data. It is not a validated assessment "
            "of actual school performance."
        )

# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.markdown("### 📁 DATASET EXPLORER")

    st.metric(
        "Total School Records",
        len(df)
    )

    st.markdown("#### Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Descriptive Statistics")

    st.dataframe(
        df.select_dtypes(
            include="number"
        ).describe(),
        use_container_width=True
    )

    csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ DOWNLOAD DATASET",
        data=csv,
        file_name="CIPS_EDUCATION_DATA.csv",
        mime="text/csv"
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown("### ABOUT CIPS")

    st.write("""
    **CIPS** stands for Curriculum Implementation
    Prediction System.

    This project explores the application of Data Science
    and Machine Learning in predicting implementation
    levels of Tanzania's 2023 Ordinary Secondary Education
    Curriculum.

    **Project Objectives**

    - Explore factors associated with curriculum implementation.
    - Develop a machine learning prediction model.
    - Present predictions through an interactive dashboard.
    - Demonstrate the application of Data Science in
      educational planning and decision-making.

    **Predictive Factors**

    - Teacher Preparedness
    - Learning and Teaching Materials
    - School Infrastructure
    - School Management
    - Educational Supervision

    **Machine Learning Algorithms**

    - Decision Tree Classifier
    - Random Forest Classifier

    **Technology Stack**

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Joblib
    - Matplotlib
    - Seaborn
    """)

    st.warning("""
    IMPORTANT DATA NOTICE:

    This is an experimental prototype using synthetic
    (hypothetical) data.

    The displayed statistics and predictions are
    demonstrations and must not be interpreted as actual
    school performance or validated research findings.

    The synthetic dataset can be replaced with properly
    collected, authorized and quality-checked real-world
    data in a future version.

    The machine learning model must then be retrained
    and independently evaluated before practical use.
    """)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'CIPS | EDUCATION DATA SCIENCE & MACHINE LEARNING '
    '| VERSION 1.0'
    '</div>',
    unsafe_allow_html=True
)
