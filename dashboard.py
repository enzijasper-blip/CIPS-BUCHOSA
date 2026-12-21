
import streamlit as st

# ==========================================
# CIPS DASHBOARD
# ==========================================

st.set_page_config(
    page_title="CIPS | Curriculum Implementation Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# SESSION STATE
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "menu_open" not in st.session_state:
    st.session_state.menu_open = False

# ==========================================
# TANZANIA FLAG SVG
# ==========================================

flag_svg = """
<svg width="48" height="32" viewBox="0 0 900 600"
xmlns="http://www.w3.org/2000/svg">
<defs>
<clipPath id="flagclip">
<rect width="900" height="600"/>
</clipPath>
</defs>
<g clip-path="url(#flagclip)">
<rect width="900" height="600" fill="#00A3DD"/>
<path d="M0 0H900V600H0Z" fill="#1EB53A"/>
<path d="M0 600L900 0H900L0 600Z" fill="#FCD116"/>
<path d="M0 600L900 0H710L0 473Z" fill="#000000"/>
<path d="M0 600L900 0" stroke="#FCD116" stroke-width="100"/>
<path d="M0 600L900 0" stroke="#000000" stroke-width="62"/>
</g>
</svg>
"""

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #F4F7FB;
}

/* Hide default sidebar */
[data-testid="stSidebar"] {
    display: none;
}

/* Main content */
.block-container {
    padding-top: 1.5rem;
}

/* Header */
.cips-header {
    background: linear-gradient(120deg,#102B46,#20547A);
    padding: 20px;
    border-radius: 14px;
    color: white;
    margin-bottom: 20px;
}

.cips-header h2 {
    color: white;
    margin: 0;
}

.cips-header p {
    color: #C8E5F8;
    margin: 5px 0 0 0;
}

/* Hamburger */
div.stButton > button {
    border-radius: 9px;
    border: 1px solid #D5DEE8;
    background: white;
    color: #102B46;
    font-weight: bold;
    transition: 0.3s;
}

div.stButton > button:hover {
    background: #20547A;
    color: white;
    border-color: #20547A;
}

/* Navigation panel */
.nav-panel {
    background: linear-gradient(180deg,#102B46,#163D5C);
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

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
}

/* Footer */
.cips-footer {
    text-align: center;
    color: #64748B;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# NAVIGATION ITEMS
# ==========================================

menu_items = [
    ("🏠 Home", "Home"),
    ("📊 Executive Overview", "Executive Overview"),
    ("🏫 School Analytics", "School Analytics"),
    ("🧠 Prediction Studio", "Prediction Studio"),
    ("📁 Data Explorer", "Data Explorer"),
    ("🖼️ Education Gallery", "Education Gallery"),
    ("ℹ️ About CIPS", "About CIPS")
]

# ==========================================
# HEADER
# ==========================================

col1, col2, col3 = st.columns([1, 6, 1])

with col1:
    if st.button(
        "☰",
        key="hamburger",
        help="Open navigation menu"
    ):
        st.session_state.menu_open = (
            not st.session_state.menu_open
        )
        st.rerun()

with col2:
    st.markdown("""
    <div class="cips-header">
        <h2>🎓 CIPS</h2>
        <p>Curriculum Implementation Prediction System</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(
        f"""<div style="text-align:right;padding-top:8px;">
        {flag_svg}
        </div>""",
        unsafe_allow_html=True
    )

# ==========================================
# HAMBURGER NAVIGATION PANEL
# ==========================================

if st.session_state.menu_open:

    st.markdown(
        '<div class="nav-panel">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="nav-title">MAIN NAVIGATION</div>',
        unsafe_allow_html=True
    )

    for label, page in menu_items:

        if st.button(
            label,
            key=f"navigation_{page}",
            use_container_width=True
        ):
            st.session_state.page = page
            st.session_state.menu_open = False
            st.rerun()

    st.markdown(
        """
        <p style="color:#C8E5F8;text-align:center;
        margin-top:15px;">
        🇹🇿 BUCHOSA DISTRICT | TANZANIA
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# PAGE ROUTING
# ==========================================

page = st.session_state.page

# HOME
if page == "Home":

    st.title("Welcome to CIPS")

    st.subheader(
        "Transforming Education Through Data Science."
    )

    st.info("""
    CIPS is a data-driven platform designed to
    predict and assess curriculum implementation
    in Ordinary Secondary Schools in Tanzania.
    """)

    st.markdown("### Our Mission")

    st.write("""
    To support evidence-based educational planning,
    monitoring and decision-making through
    Data Science and Machine Learning.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Study Area", "Buchosa")
    c2.metric("Curriculum", "2023")
    c3.metric("System", "CIPS")

# EXECUTIVE OVERVIEW
elif page == "Executive Overview":

    st.title("📊 Executive Overview")

    st.write(
        "Curriculum Implementation Performance Overview"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Schools", "24")
    c2.metric("Data Collection", "Pending")
    c3.metric("Predictions", "Pending")

    st.warning(
        "Illustrative placeholders only. "
        "Replace with verified school data."
    )

# SCHOOL ANALYTICS
elif page == "School Analytics":

    st.title("🏫 School Analytics")

    st.write("""
    Analyze curriculum implementation at school level.

    Key analytical areas:
    - Teacher Preparedness
    - Teaching and Learning Materials
    - School Infrastructure
    - School Management
    - Supervision and Monitoring
    """)

# PREDICTION STUDIO
elif page == "Prediction Studio":

    st.title("🧠 Prediction Studio")

    st.subheader("Machine Learning Centre")

    st.write("""
    Predicting the level of implementation of the
    2023 Ordinary Secondary Education Curriculum.
    """)

    st.info(
        "Machine Learning models will be connected "
        "after real data collection and model validation."
    )

# DATA EXPLORER
elif page == "Data Explorer":

    st.title("📁 Data Explorer")

    st.write("""
    Explore and manage curriculum implementation datasets.
    """)

# EDUCATION GALLERY
elif page == "Education Gallery":

    st.title("🖼️ Education Gallery")

    st.write("""
    Explore educational activities and school environments.
    """)

# ABOUT CIPS
elif page == "About CIPS":

    st.title("ℹ️ About CIPS")

    st.subheader(
        "Curriculum Implementation Prediction System"
    )

    st.write("""
    CIPS is a Data Science-based educational platform
    developed to assess and predict the implementation
    of the 2023 Ordinary Secondary Education Curriculum.

    Five Predictive Factors:

    1. Teacher Preparedness
    2. Teaching and Learning Materials
    3. School Infrastructure
    4. School Management
    5. Supervision and Monitoring

    Study Area: Buchosa District, Mwanza Region, Tanzania.
    """)

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="cips-footer">
    <hr>
    <b>CIPS</b><br>
    Curriculum Implementation Prediction System<br>
    Transforming Education Through Data Science.<br>
    🇹🇿 Tanzania | © 2026
</div>
""", unsafe_allow_html=True)
