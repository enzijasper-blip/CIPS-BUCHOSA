
import os
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# =====================================================
# CIPS-BUCHOSA
# Curriculum Implementation Prediction System
# Founder & Developer: Enzi Jasper Enzi Mbwambo
# =====================================================

st.set_page_config(
    page_title="CIPS-BUCHOSA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- BRAND COLORS ----------------
NAVY = "#101B36"
BLUE = "#176B87"
TEAL = "#18A999"
GOLD = "#F4B942"

DATA_PATH = "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
MODEL_PATH = "models/random_forest_model.pkl"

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

# ---------------- CSS ----------------
landing_css = """
<style>
.stApp {background:#F4F7FB;color:#101B36;}
[data-testid="stSidebar"] {display:none;}
#MainMenu,footer {visibility:hidden;}
.hero {
    background:linear-gradient(125deg,#101B36,#176B87,#18A999);
    padding:65px 40px;
    border-radius:22px;
    color:white;
    margin:15px 0 25px;
}
.hero h1 {color:white;font-size:48px;font-weight:850;}
.hero h2 {color:#F4B942;}
.hero p {color:#F0F7FC;font-size:17px;line-height:1.7;}
.feature {
    background:white;padding:22px;border-radius:15px;
    border-top:4px solid #18A999;
    box-shadow:0 4px 15px rgba(0,0,0,.07);
    min-height:145px;
}
</style>
"""

dashboard_css = """
<style>
.stApp {background:#F4F7FB;color:#101B36;}
#MainMenu,footer {visibility:hidden;}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#101B36,#172B4D);
}
[data-testid="stSidebar"] * {color:#F4F7FB;}
.block-container {padding-top:1.5rem;}
.page-banner {
    background:linear-gradient(110deg,#101B36,#176B87);
    padding:25px;border-radius:16px;
    color:white;margin-bottom:22px;
}
.page-banner h1 {color:white;}
.page-banner p {color:#E5F2F9;}
div[data-testid="stMetric"] {
    background:white;padding:15px;border-radius:12px;
    border-left:4px solid #18A999;
    box-shadow:0 3px 12px rgba(0,0,0,.06);
}
</style>
"""

is_landing = st.session_state.page == "Landing"
st.markdown(
    landing_css if is_landing else dashboard_css,
    unsafe_allow_html=True
)

# ---------------- DATA ----------------
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None

df = load_data()
model = load_model()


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


# =====================================================
# LANDING PAGE
# =====================================================
if st.session_state.page == "Landing":

    st.markdown("""
    <div class="hero">
        <h1>CIPS-BUCHOSA</h1>

        <h2>Curriculum Implementation Prediction System</h2>

        <p><b>Transforming Education Through Data Science.</b></p>

        <p>
        A data-driven platform for assessing and predicting
        the implementation of Tanzania's 2023 Ordinary
        Secondary Education Curriculum.
        </p>

        <p>DATA • ANALYTICS • PREDICTION • EDUCATION</p>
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
        <p>Explore curriculum implementation prediction.</p>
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


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================
with st.sidebar:

    st.markdown("""
    <div style="padding:12px;">
    <h2 style="color:white;">CIPS-BUCHOSA</h2>
    <p style="color:#18A999;">Education Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### NAVIGATION")

    current_index = (
        PAGES.index(st.session_state.page)
        if st.session_state.page in PAGES else 0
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

    if st.button("← Back to Landing Page", use_container_width=True):
        st.session_state.page = "Landing"
        st.rerun()

    st.markdown("---")
    st.caption("FOUNDER & DEVELOPER")
    st.markdown("**Enzi Jasper Enzi Mbwambo**")


# =====================================================
# HOME
# =====================================================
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
        st.dataframe(df.head(10), use_container_width=True)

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
                color_discrete_sequence=[TEAL, BLUE, GOLD]
            )

            st.plotly_chart(fig, use_container_width=True)


# =====================================================
# PREDICTION STUDIO
# =====================================================
elif st.session_state.page == "Prediction Studio":

    header(
        "Prediction Studio",
        "Curriculum Implementation Predictive Modelling"
    )

    if model is None:
        st.error("Random Forest model haijapatikana.")
    else:
        st.success("Random Forest model loaded successfully.")

        st.write("Model:", type(model).__name__)

        if hasattr(model, "feature_names_in_"):
            st.write(
                "Model Features:",
                ", ".join(map(str, model.feature_names_in_))
            )

        if hasattr(model, "n_features_in_"):
            st.write(
                "Expected Features:",
                model.n_features_in_
            )

        st.info(
            "Prediction input form itahitaji kutumia feature names "
            "na order halisi za model kabla ya kufanya prediction."
        )


# =====================================================
# SCHOOL ANALYTICS
# NO CORRELATION MATRIX
# =====================================================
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

        factors = {
            "teacher_preparedness": "Teacher Preparedness",
            "learning_materials": "Teaching & Learning Materials",
            "school_infrastructure": "School Infrastructure",
            "school_management": "School Management",
            "educational_supervision": "Supervision & Monitoring"
        }

        available = [
            col for col in factors
            if col in df.columns
        ]

        # Implementation score
        if "implementation_score" in df.columns:

            st.subheader("Implementation Score Distribution")

            fig = px.histogram(
                df,
                x="implementation_score",
                nbins=10,
                color_discrete_sequence=[BLUE]
            )

            st.plotly_chart(fig, use_container_width=True)

        # Implementation level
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
                color_discrete_sequence=[TEAL, BLUE, GOLD]
            )

            st.plotly_chart(fig, use_container_width=True)

        # Average factor scores
        if available:

            st.subheader("Average Scores by Predictive Factor")

            averages = (
                df[available]
                .mean()
                .rename(index=factors)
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

            st.plotly_chart(fig, use_container_width=True)

        # School ranking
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
                color_continuous_scale=["#F4B942", "#18A999"]
            )

            st.plotly_chart(fig, use_container_width=True)


# =====================================================
# DATA EXPLORER
# =====================================================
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

        filtered = df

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


# =====================================================
# GALLERY
# =====================================================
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


# =====================================================
# ABOUT
# =====================================================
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
    5. Supervision and Monitoring
    """)

    st.markdown("---")

    st.subheader("Founder & Developer")
    st.title("Enzi Jasper Enzi Mbwambo")

    st.write(
        "Data Science | Education Analytics | Predictive Modelling"
    )


# =====================================================
# FOOTER
# =====================================================
st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#176B87;padding:15px;">
<b>CIPS-BUCHOSA</b><br>
Founder & Developer: <b>Enzi Jasper Enzi Mbwambo</b><br>
Transforming Education Through Data Science.
</div>
""", unsafe_allow_html=True)
