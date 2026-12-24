import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# =========================================================
# CIPS-BUCHOSA | Curriculum Implementation Prediction System
# Founder & Developer: Enzi Jasper Enzi Mbwambo
# =========================================================

st.set_page_config(
    page_title="CIPS-BUCHOSA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------- BRAND -------------------------
NAVY = "#101B36"
BLUE = "#176B87"
TEAL = "#18A999"
GOLD = "#F4B942"
LIGHT = "#F4F7FB"

DATA_PATH = Path("data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv")
MODEL_PATH = Path("models/random_forest_model.pkl")

FEATURES = [
    "teacher_preparedness",
    "learning_materials",
    "school_infrastructure",
    "school_management",
    "educational_supervision",
]

FEATURE_LABELS = {
    "teacher_preparedness": "Teacher Preparedness",
    "learning_materials": "Teaching & Learning Materials",
    "school_infrastructure": "School Infrastructure",
    "school_management": "School Management",
    "educational_supervision": "Educational Supervision",
}

PAGES = [
    "Home",
    "Prediction Studio",
    "School Analytics",
    "Data Explorer",
    "Gallery",
    "About",
]

PAGE_ICONS = {
    "Home": "🏠 Home",
    "Prediction Studio": "🤖 Prediction Studio",
    "School Analytics": "📊 School Analytics",
    "Data Explorer": "🗂️ Data Explorer",
    "Gallery": "🖼️ Gallery",
    "About": "ℹ️ About",
}

if "page" not in st.session_state:
    st.session_state.page = "Landing"


# ------------------------- CSS ---------------------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background: {LIGHT};
        color: {NAVY};
    }}
    [data-testid="stSidebar"] {{display:none;}}
    #MainMenu, footer {{visibility:hidden;}}
    .block-container {{
        max-width: 1450px;
        padding-top: 1rem;
        padding-bottom: 3rem;
    }}
    .hero {{
        background: linear-gradient(125deg,{NAVY},{BLUE},{TEAL});
        padding: 58px 38px;
        border-radius: 22px;
        color: white;
        margin: 18px 0 25px;
    }}
    .hero h1 {{
        color:white;
        font-size: clamp(2.2rem,5vw,3.5rem);
        font-weight:850;
    }}
    .hero h2 {{color:{GOLD};}}
    .hero p {{
        color:#F0F7FC;
        font-size:17px;
        line-height:1.7;
    }}
    .feature-card {{
        background:white;
        padding:22px;
        border-radius:15px;
        border-top:4px solid {TEAL};
        box-shadow:0 4px 15px rgba(0,0,0,.07);
        min-height:145px;
    }}
    .top-brand {{
        background:linear-gradient(110deg,{NAVY},{BLUE});
        padding:17px 24px;
        border-radius:14px;
        color:white;
        margin-bottom:12px;
    }}
    .top-brand h2 {{color:white;margin:0;}}
    .top-brand p {{color:#DCEEF5;margin:3px 0 0;}}
    .page-banner {{
        background:linear-gradient(110deg,{NAVY},{BLUE});
        padding:24px;
        border-radius:16px;
        color:white;
        margin:18px 0 22px;
    }}
    .page-banner h1 {{color:white;margin:0 0 6px;}}
    .page-banner p {{color:#E5F2F9;margin:0;}}
    div[data-testid="stMetric"] {{
        background:white;
        padding:15px;
        border-radius:12px;
        border-left:4px solid {TEAL};
        box-shadow:0 3px 12px rgba(0,0,0,.06);
    }}
    div[role="radiogroup"] {{
        gap:8px;
        flex-wrap:wrap;
    }}
    div[role="radiogroup"] label {{
        background:white;
        border:1px solid #D9E3ED;
        border-radius:9px;
        padding:8px 12px;
        font-weight:600;
    }}
    div[role="radiogroup"] label:has(input:checked) {{
        background:{BLUE};
        color:white;
        border-color:{BLUE};
    }}
    div[role="radiogroup"] label:has(input:checked) p {{color:white;}}
    .info-card {{
        background:white;
        border:1px solid #E1E8F0;
        border-radius:13px;
        padding:18px;
        min-height:120px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- DATA & MODELS -----------------
@st.cache_data
def load_data():
    if DATA_PATH.exists():
        try:
            return pd.read_csv(DATA_PATH)
        except Exception as exc:
            st.error(f"Dataset could not be read: {exc}")
    return pd.DataFrame()


@st.cache_resource
def load_classifier():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            st.error(f"Classifier could not be loaded: {exc}")
    return None


@st.cache_resource
def train_score_model(data):
    required = FEATURES + ["implementation_score"]
    if data.empty or not all(c in data.columns for c in required):
        return None

    training = data[required].copy()
    for col in required:
        training[col] = pd.to_numeric(training[col], errors="coerce")
    training = training.dropna()

    if len(training) < 2:
        return None

    regressor = RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42,
    )
    regressor.fit(training[FEATURES], training["implementation_score"])
    return regressor


df = load_data()
classifier = load_classifier()
score_model = train_score_model(df)


def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="page-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_pdf(title, sections):
    """sections: list of (heading, rows); the first row of each table is its header."""
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    story = [
        Paragraph("CIPS-BUCHOSA", styles["Title"]),
        Paragraph(escape(title), styles["Heading2"]),
        Paragraph(f"Generated: {datetime.now():%d %B %Y}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph(
            "<b>Notice:</b> This report uses synthetic (hypothetical) data. "
            "It is not a validated assessment of any real school.",
            styles["Normal"],
        ),
    ]
    for heading, rows in sections:
        table = Table(rows, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story += [Paragraph(heading, styles["Heading3"]), table]
    story += [Spacer(1, 20), Paragraph("Developer: Enzi Jasper Enzi Mbwambo", styles["Normal"])]
    SimpleDocTemplate(buffer, pagesize=A4, title=title).build(story)
    return buffer.getvalue()


def show_synthetic_notice():
    st.warning(
        "Research prototype notice: the repository dataset is synthetic/"
        "hypothetical. It is not verified field data from Buchosa schools. "
        "Predictions and summaries must not be treated as validated findings."
    )


def update_navigation():
    st.session_state.page = st.session_state.top_navigation


# ------------------------- LANDING PAGE ------------------
if st.session_state.page == "Landing":
    st.markdown(
        """
        <div class="hero">
            <h1>CIPS-BUCHOSA</h1>
            <h2>Curriculum Implementation<br>Prediction System</h2>
            <p><b>Transforming Education Through Data Science.</b></p>
            <p>
                A data-driven platform for assessing and predicting
                the implementation of Tanzania's 2023 Ordinary
                Secondary Education Curriculum.
            </p>
            <p>DATA • ANALYTICS • PREDICTION • EDUCATION</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 2, 1])
    with center:
        if st.button(
            "🚀 EXPLORE DASHBOARD",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.page = "Home"
            st.rerun()

    a, b, c = st.columns(3)
    with a:
        st.markdown(
            '<div class="feature-card"><h3>📊 Data Analytics</h3>'
            '<p>Explore education indicators and school-level records.</p></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="feature-card"><h3>🤖 Predictive Modelling</h3>'
            '<p>Explore prototype curriculum implementation predictions.</p></div>',
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            '<div class="feature-card"><h3>🏫 Education Insights</h3>'
            '<p>Understand factors associated with curriculum implementation.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        "<center><b>Founder & Developer: Enzi Jasper Enzi Mbwambo</b>"
        "<br>Transforming Education Through Data Science.</center>",
        unsafe_allow_html=True,
    )
    st.stop()


# ------------------------- TOP NAVIGATION ----------------
st.markdown(
    """
    <div class="top-brand">
        <h2>CIPS-BUCHOSA</h2>
        <p>Education Intelligence & Prediction Platform</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "top_navigation" not in st.session_state:
    st.session_state.top_navigation = (
        st.session_state.page if st.session_state.page in PAGES else "Home"
    )
if st.session_state.top_navigation not in PAGES:
    st.session_state.top_navigation = "Home"

st.radio(
    "MAIN NAVIGATION",
    PAGES,
    format_func=lambda page: PAGE_ICONS[page],
    horizontal=True,
    key="top_navigation",
    on_change=update_navigation,
    label_visibility="collapsed",
)
st.markdown("---")


# ------------------------- HOME ---------------------------
if st.session_state.page == "Home":
    page_header(
        "CIPS Dashboard",
        "Curriculum Implementation Overview",
    )

    if df.empty:
        st.error(
            "Dataset haijapatikana. Hakikisha CSV ipo kwenye "
            "data/processed/CIPS_BUCHOSA_HYPOTHETICAL_DATA.csv."
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset Records", len(df))
        c2.metric("Variables", len(df.columns))
        c3.metric("Dataset Status", "Synthetic")

        show_synthetic_notice()

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        if "implementation_level" in df.columns:
            counts = (
                df["implementation_level"]
                .fillna("Not specified")
                .value_counts()
                .rename_axis("Implementation Level")
                .reset_index(name="Records")
            )
            fig = px.bar(
                counts,
                x="Implementation Level",
                y="Records",
                color="Implementation Level",
                text="Records",
                color_discrete_sequence=[TEAL, BLUE, GOLD],
            )
            st.plotly_chart(fig, use_container_width=True)


# ------------------------- PREDICTION STUDIO -------------
elif st.session_state.page == "Prediction Studio":
    page_header(
        "Prediction Studio",
        "Select a school, review assessment scores and generate a prototype prediction.",
    )

    required_cols = FEATURES + ["school_name"]
    if df.empty:
        st.error("Dataset haijapatikana.")
    elif classifier is None:
        st.error("Random Forest Classifier haijapatikana.")
    elif score_model is None:
        st.error("Score regression model haikuweza kutengenezwa.")
    elif not all(col in df.columns for col in required_cols):
        st.error("Dataset haina school_name au predictive factors zote.")
    else:
        show_synthetic_notice()
        school_options = sorted(
            df["school_name"].dropna().astype(str).unique().tolist()
        )
        choices = ["New / Custom School"] + school_options

        selected_school = st.selectbox(
            "Choose School",
            choices,
            help="Chagua rekodi iliyopo au New / Custom School.",
        )

        selected_record = None
        if selected_school != "New / Custom School":
            matches = df[df["school_name"].astype(str) == selected_school]
            if not matches.empty:
                selected_record = matches.iloc[0]
                x1, x2 = st.columns(2)
                with x1:
                    st.text_input(
                        "School ID",
                        value=str(selected_record.get("school_id", "")),
                        disabled=True,
                    )
                with x2:
                    st.text_input(
                        "NECTA Centre Code",
                        value=str(selected_record.get("necta_centre_code", "")),
                        disabled=True,
                    )
                st.info(
                    "Values zimejazwa kutoka kwenye synthetic dataset. "
                    "Unaweza kuzibadilisha kabla ya prediction."
                )
        else:
            st.info("Ingiza alama za assessment kwa shule/custom case mpya.")

        st.subheader("Assessment Scores")
        st.caption("Alama za kila factor ziwe kati ya 0 na 100.")

        with st.form("cips_prediction_form"):
            col1, col2 = st.columns(2)
            input_values = {}

            for i, feature in enumerate(FEATURES):
                default_value = 50.0
                if selected_record is not None:
                    try:
                        default_value = float(selected_record[feature])
                    except (TypeError, ValueError):
                        default_value = 50.0
                default_value = max(0.0, min(100.0, default_value))

                target_col = col1 if i % 2 == 0 else col2
                with target_col:
                    input_values[feature] = st.number_input(
                        FEATURE_LABELS[feature],
                        min_value=0.0,
                        max_value=100.0,
                        value=default_value,
                        step=1.0,
                        key=f"prediction_{selected_school}_{feature}",
                    )

            submitted = st.form_submit_button(
                "🚀 GENERATE PREDICTION",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            input_data = pd.DataFrame([input_values], columns=FEATURES)
            try:
                predicted_score = float(score_model.predict(input_data)[0])
                predicted_score = max(0.0, min(100.0, predicted_score))
                predicted_level = classifier.predict(input_data)[0]

                st.markdown("---")
                st.subheader("Prediction Results")
                st.write(f"**School:** {selected_school}")

                r1, r2 = st.columns(2)
                r1.metric("Implementation Score", f"{predicted_score:.2f}/100")
                r2.metric("Implementation Level", str(predicted_level))
                st.progress(int(round(predicted_score)))

                if hasattr(classifier, "predict_proba"):
                    probabilities = classifier.predict_proba(input_data)[0]
                    probability_df = pd.DataFrame(
                        {
                            "Implementation Level": classifier.classes_,
                            "Probability (%)": probabilities * 100,
                        }
                    )
                    st.subheader("Implementation Level Probabilities")
                    st.dataframe(probability_df, use_container_width=True)
                    fig = px.bar(
                        probability_df,
                        x="Implementation Level",
                        y="Probability (%)",
                        color="Implementation Level",
                        text_auto=".1f",
                        color_discrete_sequence=[TEAL, BLUE, GOLD],
                    )
                    st.plotly_chart(fig, use_container_width=True)

                sections = [
                    ("Result", [
                        ["Item", "Value"],
                        ["School", selected_school],
                        ["Predicted score", f"{predicted_score:.2f} / 100"],
                        ["Predicted level", str(predicted_level)],
                    ]),
                    ("Assessment scores", [["Factor", "Score"]] + [
                        [FEATURE_LABELS[f], f"{input_values[f]:.0f}"] for f in FEATURES
                    ]),
                ]
                if hasattr(classifier, "predict_proba"):
                    sections.append(("Level probabilities", [["Level", "Probability"]] + [
                        [str(c), f"{p * 100:.1f}%"]
                        for c, p in zip(classifier.classes_, probabilities)
                    ]))
                st.download_button(
                    "📄 Download School PDF Report",
                    data=build_pdf("School Prediction Report", sections),
                    file_name="CIPS_school_report.pdf",
                    mime="application/pdf",
                )

                st.warning(
                    "This is a prototype prediction trained/derived from "
                    "hypothetical data. It is not a validated assessment "
                    "of an actual school."
                )
            except Exception as exc:
                st.error(f"Prediction error: {exc}")


# ------------------------- SCHOOL ANALYTICS --------------
elif st.session_state.page == "School Analytics":
    page_header(
        "School Analytics",
        "Explore patterns across curriculum implementation indicators.",
    )

    if df.empty:
        st.warning("No dataset available.")
    else:
        show_synthetic_notice()

        available = [c for c in FEATURES if c in df.columns]

        summary = [
            ("Schools by implementation level", [["Level", "Schools"]] + [
                [str(k), str(v)] for k, v in df["implementation_level"].value_counts().items()
            ]),
            ("Average factor scores", [["Factor", "Average"]] + [
                [FEATURE_LABELS[f], f"{df[f].mean():.1f}"] for f in available
            ]),
            ("School results", [["School", "Score", "Level"]] + [
                [str(r.school_name), f"{r.implementation_score:.2f}", str(r.implementation_level)]
                for r in df.sort_values("implementation_score", ascending=False).itertuples()
            ]),
        ]
        st.download_button(
            "📄 Download District PDF Report",
            data=build_pdf("District Summary Report", summary),
            file_name="CIPS_district_report.pdf",
            mime="application/pdf",
        )

        if "implementation_score" in df.columns:
            scores = df.copy()
            scores["implementation_score"] = pd.to_numeric(
                scores["implementation_score"], errors="coerce"
            )
            scores = scores.dropna(subset=["implementation_score"])
            if not scores.empty:
                st.subheader("Implementation Score Distribution")
                fig = px.histogram(
                    scores,
                    x="implementation_score",
                    nbins=10,
                    color_discrete_sequence=[BLUE],
                )
                st.plotly_chart(fig, use_container_width=True)

        if "implementation_level" in df.columns:
            st.subheader("Implementation Levels")
            counts = (
                df["implementation_level"]
                .fillna("Not specified")
                .value_counts()
                .rename_axis("Implementation Level")
                .reset_index(name="Records")
            )
            fig = px.bar(
                counts,
                x="Implementation Level",
                y="Records",
                color="Implementation Level",
                text="Records",
                color_discrete_sequence=[TEAL, BLUE, GOLD],
            )
            st.plotly_chart(fig, use_container_width=True)

        if available:
            st.subheader("Average Scores by Predictive Factor")
            factor_data = df[available].apply(pd.to_numeric, errors="coerce")
            averages = factor_data.mean().rename(
                index=FEATURE_LABELS
            ).rename("Average Score").reset_index()
            averages.columns = ["Predictive Factor", "Average Score"]
            fig = px.bar(
                averages,
                x="Average Score",
                y="Predictive Factor",
                orientation="h",
                text_auto=".1f",
                range_x=[0, 100],
                color_discrete_sequence=[TEAL],
            )
            st.plotly_chart(fig, use_container_width=True)

        if {"school_name", "implementation_score"}.issubset(df.columns):
            st.subheader("School Implementation Performance")
            ranking = df[["school_name", "implementation_score"]].copy()
            ranking["implementation_score"] = pd.to_numeric(
                ranking["implementation_score"], errors="coerce"
            )
            ranking = ranking.dropna().sort_values("implementation_score")
            fig = px.bar(
                ranking,
                x="implementation_score",
                y="school_name",
                orientation="h",
                color="implementation_score",
                color_continuous_scale=[GOLD, TEAL],
                labels={
                    "implementation_score": "Implementation Score",
                    "school_name": "School",
                },
            )
            st.plotly_chart(fig, use_container_width=True)


# ------------------------- DATA EXPLORER ------------------
elif st.session_state.page == "Data Explorer":
    page_header(
        "Data Explorer",
        "Search, filter, inspect and export the CIPS dataset.",
    )

    if df.empty:
        st.error("Dataset haijapatikana. Hakuna data ya ku-explore.")
    else:
        show_synthetic_notice()
        working = df.copy()

        # Search school name / ID / centre code
        search_term = st.text_input(
            "🔎 Search school, School ID or NECTA Centre Code",
            placeholder="Type a name or code...",
        )
        if search_term.strip():
            searchable_cols = [
                c for c in ["school_name", "school_id", "necta_centre_code"]
                if c in working.columns
            ]
            if searchable_cols:
                mask = pd.Series(False, index=working.index)
                for col in searchable_cols:
                    mask = mask | working[col].astype(str).str.contains(
                        search_term.strip(), case=False, na=False
                    )
                working = working[mask]

        filter1, filter2 = st.columns(2)
        with filter1:
            if "implementation_level" in working.columns:
                levels = sorted(
                    working["implementation_level"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                selected_levels = st.multiselect(
                    "Filter by Implementation Level",
                    levels,
                    default=levels,
                )
                working = working[
                    working["implementation_level"].astype(str).isin(
                        selected_levels
                    )
                ]

        with filter2:
            if "implementation_score" in working.columns:
                numeric_scores = pd.to_numeric(
                    working["implementation_score"], errors="coerce"
                ).dropna()
                if not numeric_scores.empty:
                    low = float(numeric_scores.min())
                    high = float(numeric_scores.max())
                    if low < high:
                        score_range = st.slider(
                            "Implementation Score Range",
                            min_value=low,
                            max_value=high,
                            value=(low, high),
                        )
                        score_values = pd.to_numeric(
                            working["implementation_score"], errors="coerce"
                        )
                        working = working[
                            score_values.between(score_range[0], score_range[1])
                        ]

        m1, m2, m3 = st.columns(3)
        m1.metric("Filtered Records", len(working))
        m2.metric("Columns", len(working.columns))
        m3.metric("Missing Cells", int(working.isna().sum().sum()))

        st.subheader("Dataset Records")
        st.dataframe(
            working,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = working.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Data (CSV)",
            data=csv_data,
            file_name="CIPS_BUCHOSA_filtered_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("Dataset Structure / Variable Information"):
            variable_info = pd.DataFrame(
                {
                    "Variable": working.columns,
                    "Data Type": [str(working[c].dtype) for c in working.columns],
                    "Non-missing Values": [
                        int(working[c].notna().sum()) for c in working.columns
                    ],
                    "Missing Values": [
                        int(working[c].isna().sum()) for c in working.columns
                    ],
                }
            )
            st.dataframe(variable_info, use_container_width=True, hide_index=True)


# ------------------------- GALLERY -----------------------
elif st.session_state.page == "Gallery":
    page_header(
        "CIPS Gallery",
        "Education, teaching, learning and data-driven decision-making.",
    )

    st.info(
        "Gallery images are illustrative online photographs, not verified "
        "photographs of schools in Buchosa District."
    )

    # Stable Unsplash image URLs. Internet access is required to display them.
    gallery_items = [
        (
            "Teaching & Learning",
            "A classroom environment that supports effective teaching.",
            "https://images.unsplash.com/photo-1509062522246-3755977927d7?w=1200",
        ),
        (
            "Students in Education",
            "Learners engaging in classroom activities.",
            "https://images.unsplash.com/photo-1427504494785-3a9ca7044f45?w=1200",
        ),
        (
            "Teacher Support",
            "Teacher development and classroom preparation.",
            "https://images.unsplash.com/photo-1588072432836-e10032774350?w=1200",
        ),
        (
            "Learning Resources",
            "Books and resources that support curriculum delivery.",
            "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=1200",
        ),
        (
            "Digital Learning",
            "Technology as a support for modern education.",
            "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=1200",
        ),
        (
            "Education Planning",
            "Planning and collaboration in education.",
            "https://images.unsplash.com/photo-1524178232363-1fb2b075b655?w=1200",
        ),
    ]

    for start in range(0, len(gallery_items), 3):
        cols = st.columns(3)
        for col, item in zip(cols, gallery_items[start:start + 3]):
            title, caption, image_url = item
            with col:
                st.image(image_url, use_container_width=True)
                st.markdown(f"**{title}**")
                st.caption(caption)

    st.caption(
        "Note: Images are loaded from Unsplash over the internet. "
        "If your deployment blocks external images, add licensed image "
        "files to the repository and load them locally."
    )


# ------------------------- ABOUT -------------------------
elif st.session_state.page == "About":
    page_header(
        "About CIPS-BUCHOSA",
        "Curriculum Implementation Prediction System",
    )

    st.markdown(
        """
        ### Project Overview

        CIPS-BUCHOSA is a data-driven research prototype designed to support
        the assessment and prediction of the implementation of Tanzania's
        2023 Ordinary Secondary Education Curriculum, with a case-study
        focus on Buchosa District, Mwanza Region.

        The platform brings together school assessment indicators, data
        exploration, descriptive analytics and prototype predictive models.

        ### Project Objectives

        - Organise school-level curriculum implementation assessment data.
        - Explore factors that may influence curriculum implementation.
        - Summarise implementation indicators through visual analytics.
        - Demonstrate how predictive modelling can support evidence-informed
          education planning and decision-making.

        ### Five Predictive Factors

        1. **Teacher Preparedness** — teacher readiness and capacity to deliver
           the curriculum.
        2. **Teaching & Learning Materials** — availability and adequacy of
           teaching and learning resources.
        3. **School Infrastructure** — learning spaces and supporting
           infrastructure.
        4. **School Management** — institutional leadership and management
           support.
        5. **Educational Supervision** — monitoring, guidance and professional
           support for curriculum delivery.

        ### Technology Stack

        - Python
        - Streamlit
        - Pandas and NumPy
        - Scikit-learn / Random Forest
        - Plotly

        ### Important Research Limitation

        The current repository dataset is synthetic/hypothetical and is used
        for prototype development only. It does not represent verified
        field observations from actual schools. Model outputs are not
        validated research findings. Real data collection, data-quality
        checks, ethical procedures, model evaluation and external validation
        are required before operational use.

        ### Project Developer

        **Enzi Jasper Enzi Mbwambo**  
        Founder & Developer

        *Transforming Education Through Data Science.*
        """
    )

    st.markdown("---")
    st.markdown(
        f"<div style='text-align:center;color:{BLUE};'>"
        "<b>CIPS-BUCHOSA</b><br>"
        "Transforming Education Through Data Science."
        "</div>",
        unsafe_allow_html=True,
    )


# ------------------------- FOOTER ------------------------
st.markdown("---")
st.markdown(
    f"""
    <div style="text-align:center;color:{BLUE};padding:8px;">
        <b>CIPS-BUCHOSA</b><br>
        Founder & Developer: Enzi Jasper Enzi Mbwambo<br>
        <span style="font-size:0.85rem;">
            Transforming Education Through Data Science.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
