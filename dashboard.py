
import streamlit as st
import pandas as pd
import os
import joblib
import plotly.express as px
from PIL import Image

# =====================================================
# CIPS-BUCHOSA | CURRICULUM IMPLEMENTATION PREDICTION
# Founder & Developer: Enzi Jasper Enzi Mbwambo
# =====================================================

st.set_page_config(
    page_title="CIPS-BUCHOSA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------- BRAND COLORS --------------------
NAVY = "#101B36"
BLUE = "#176B87"
TEAL = "#18A999"
GOLD = "#F4B942"
LIGHT = "#F4F7FB"

# -------------------- CSS --------------------
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
    color: #101B36;
}
header[data-testid="stHeader"] {
    background: transparent;
}
#MainMenu, footer {
    visibility: hidden;
}
.hero {
    background: linear-gradient(125deg, #101B36, #176B87, #18A999);
    padding: 65px 45px;
    border-radius: 22px;
    color: white;
    margin-top: 15px;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 48px;
    font-weight: 850;
    color: white;
}
.hero h2 {
    color: #F4B942;
    font-size: 26px;
}
.hero p {
    color: #E7F2FA;
    font-size: 17px;
}
.section-title {
    color: #101B36;
    font-weight: 800;
}
.metric-card {
    background: white;
    border-left: 5px solid #18A999;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(0,0,0,.06);
}
.gallery-card {
    background: white;
    border-radius: 15px;
    padding: 12px;
    box-shadow: 0 3px 12px rgba(0,0,0,.07);
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# -------------------- FILE PATHS --------------------
DATA_PATH = "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv"
MODEL_PATH = "models/random_forest_model.pkl"

# -------------------- DATA LOADING --------------------
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

df = load_data()
model = load_model()

# -------------------- SESSION STATE --------------------
if "page" not in st.session_state:
    st.session_state.page = "Landing"

def go_to_dashboard():
    st.session_state.page = "Home"

def set_page(page):
    st.session_state.page = page

# =====================================================
# LANDING PAGE — NO NAVIGATION HERE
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
        <p>Data • Analytics • Prediction • Education</p>
    </div>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.button(
            "🚀 EXPLORE DASHBOARD",
            use_container_width=True,
            type="primary",
            on_click=go_to_dashboard
        )

    st.markdown("---")
    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="metric-card">
        <h3>📊 Data Analytics</h3>
        <p>Explore education implementation data.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="metric-card">
        <h3>🤖 Predictive Modelling</h3>
        <p>Explore model-based implementation predictions.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="metric-card">
        <h3>🏫 Education Insights</h3>
        <p>Understand factors affecting curriculum implementation.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<center><b>Founder & Developer: Enzi Jasper Enzi Mbwambo</b></center>",
        unsafe_allow_html=True
    )
    st.stop()

# =====================================================
# DASHBOARD SIDEBAR NAVIGATION
# =====================================================
with st.sidebar:
    st.markdown(f"""
    <div style="background:{NAVY};padding:20px;border-radius:12px;">
        <h2 style="color:white;">CIPS-BUCHOSA</h2>
        <p style="color:#18A999;">Education Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### NAVIGATION")

    pages = [
        "Home",
        "Prediction Studio",
        "School Analytics",
        "Data Explorer",
        "Gallery",
        "About"
    ]

    for page in pages:
        if st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if st.session_state.page == page else "secondary"
        ):
            set_page(page)

    st.markdown("---")
    if st.button("← Back to Landing Page", use_container_width=True):
        set_page("Landing")
        st.rerun()

    st.markdown("---")
    st.caption("Founder & Developer")
    st.markdown("**Enzi Jasper Enzi Mbwambo**")

# =====================================================
# HOME
# =====================================================
if st.session_state.page == "Home":
    st.title("📊 CIPS Dashboard")
    st.write("Curriculum Implementation Intelligence Dashboard")

    if not df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Available Records", len(df))
        c2.metric("Variables", len(df.columns))
        c3.metric("Data Source", "Project Dataset")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.warning("Dataset haijapatikana kwenye path iliyowekwa.")

# =====================================================
# PREDICTION STUDIO
# =====================================================
elif st.session_state.page == "Prediction Studio":
    st.title("🤖 Prediction Studio")
    st.write("Explore curriculum implementation predictions.")

    if model is None:
        st.warning(
            "Model file haijapatikana. Hakuna prediction inayofanyika "
            "mpaka model sahihi ipatikane."
        )
    else:
        st.info(
            "Model imepatikana. Ingiza taarifa kulingana na "
            "features halisi zilizotumika wakati wa training."
        )

        st.write("Model type:", type(model).__name__)
        st.write("Expected input features:", getattr(model, "n_features_in_", "Not available"))

        st.warning(
            "Prediction form inahitaji kuthibitisha majina na mpangilio "
            "wa model features kabla ya kutabiri."
        )

# =====================================================
# SCHOOL ANALYTICS
# =====================================================
elif st.session_state.page == "School Analytics":
    st.title("🏫 School Analytics")

    if df.empty:
        st.warning("Hakuna dataset iliyopatikana.")
    else:
        st.subheader("Data Overview")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        numeric = df.select_dtypes(include="number")
        if not numeric.empty:
            st.subheader("Variable Distribution")
            selected = st.selectbox(
                "Select variable",
                numeric.columns.tolist()
            )
            fig = px.histogram(
                df,
                x=selected,
                title=f"Distribution of {selected}",
                color_discrete_sequence=[TEAL]
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Correlation Analysis")
            if len(numeric.columns) > 1:
                corr = numeric.corr()
                fig = px.imshow(
                    corr,
                    text_auto=True,
                    color_continuous_scale="Tealgrn",
                    title="Correlation Matrix"
                )
                st.plotly_chart(fig, use_container_width=True)

# =====================================================
# DATA EXPLORER
# =====================================================
elif st.session_state.page == "Data Explorer":
    st.title("🗂️ Data Explorer")

    if df.empty:
        st.warning("Dataset haijapatikana.")
    else:
        st.write("Dataset Records:", len(df))
        search = st.text_input("Search records")

        if search:
            mask = df.astype(str).apply(
                lambda col: col.str.contains(search, case=False, na=False)
            ).any(axis=1)
            filtered = df[mask]
        else:
            filtered = df

        st.dataframe(filtered, use_container_width=True)

        st.download_button(
            "⬇️ Download CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="CIPS_BUCHOSA_Data.csv",
            mime="text/csv"
        )

# =====================================================
# GALLERY
# =====================================================
elif st.session_state.page == "Gallery":
    st.title("🖼️ CIPS Gallery")
    st.write("Education, schools and curriculum implementation.")

    gallery_dir = "assets/gallery"

    if os.path.isdir(gallery_dir):
        image_files = [
            f for f in os.listdir(gallery_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]

        if image_files:
            cols = st.columns(3)
            for i, filename in enumerate(image_files):
                with cols[i % 3]:
                    image_path = os.path.join(gallery_dir, filename)
                    st.image(
                        Image.open(image_path),
                        caption=os.path.splitext(filename)[0],
                        use_container_width=True
                    )
        else:
            st.info("Weka picha zako ndani ya assets/gallery/.")
    else:
        st.info(
            "Tengeneza folder assets/gallery/ kisha weka picha za shule, "
            "madarasa, maabara na mazingira ya kujifunzia."
        )

# =====================================================
# ABOUT
# =====================================================
elif st.session_state.page == "About":
    st.title("ℹ️ About CIPS-BUCHOSA")

    st.markdown("""
    ### Curriculum Implementation Prediction System

    CIPS-BUCHOSA is a data-driven project focused on assessing
    and predicting implementation of Tanzania's 2023 Ordinary
    Secondary Education Curriculum.

    **Five predictive factors:**
    1. Teacher Preparedness
    2. Teaching and Learning Materials
    3. School Infrastructure
    4. School Management
    5. Supervision and Monitoring
    """)

    st.markdown("---")
    st.subheader("Founder & Developer")
    st.title("Enzi Jasper Enzi Mbwambo")
    st.write("Data Science | Education Analytics | Predictive Modelling")

# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.markdown(
    f"""
    <div style="text-align:center;color:#176B87;padding:15px;">
        <b>CIPS-BUCHOSA</b><br>
        Curriculum Implementation Prediction System<br>
        Founder & Developer: <b>Enzi Jasper Enzi Mbwambo</b><br>
        <small>Transforming Education Through Data Science.</small>
    </div>
    """,
    unsafe_allow_html=True
)
