import streamlit as st
import pandas as pd
import numpy as np
import onnxruntime as ort
import json
from datetime import datetime

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Return Before It Ships | ML Project",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# ---------------------------------------------------------
# ROYAL BLUE, NAVY, TURQUOISE & ORANGE THEME
# ---------------------------------------------------------
st.markdown("""
<style>
:root {
    --navy: #14213D;
    --navy-deep: #0B1730;
    --blue: #315CFF;
    --teal: #00AFA3;
    --teal-light: #DDF8F5;
    --orange: #FF9F43;
    --ink: #17243B;
    --muted: #52627A;
    --line: #DCE4F0;
    --surface: #FFFFFF;
    --canvas: #F5F7FC;
}
html, body, [class*="css"] {
    font-family: "Segoe UI", Arial, sans-serif;
}
.stApp {
    background: var(--canvas);
    color: var(--ink);
}
[data-testid="stHeader"] {
    background: rgba(243,247,249,0.92);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14213D 0%, #0B1730 100%) !important;
    border-right: 2px solid #315CFF;
}
/* High-contrast sidebar: Streamlit captions and radio labels need explicit overrides. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #F4F7FF !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #C4D1E8 !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label span {
    color: #F4F7FF !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    color: #63E6D8 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div {
    background-color: #315CFF !important;
}
[data-testid="stSidebar"] hr {
    border-color: #52658B !important;
}
.hero {
    padding: 30px 32px;
    border: 1px solid #C9E3E4;
    border-radius: 18px;
    background: linear-gradient(115deg, #FFFFFF 0%, #EAF0FF 58%, #DDF8F5 100%);
    margin-bottom: 24px;
    box-shadow: 0 5px 18px rgba(18,48,74,0.06);
}
.hero h1 {
    color: #12304A;
    font-size: 2.25rem;
    margin: 5px 0 0 0;
    font-weight: 800;
}
.hero p {
    color: #526B7B;
    margin: 9px 0 0 0;
    font-size: 1.02rem;
}
.kicker {
    color: #315CFF;
    font-weight: 800;
    letter-spacing: 1.5px;
    font-size: 11px;
}
.section-card {
    background: #FFFFFF;
    border: 1px solid #DCE6EC;
    border-radius: 15px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 3px 12px rgba(18,48,74,0.045);
}
.section-card h3 { color: #12304A; margin-top: 0; }
.small-muted { color: #647887; font-size: .9rem; }
.kpi {
    background: #FFFFFF;
    border: 1px solid #DCE6EC;
    border-top: 4px solid #00AFA3;
    border-radius: 14px;
    padding: 18px;
    min-height: 112px;
    box-shadow: 0 3px 12px rgba(18,48,74,0.045);
}
.kpi-label { color: #647887; font-size: .86rem; }
.kpi-value { color: #12304A; font-size: 1.8rem; font-weight: 800; margin-top: 7px; }
.kpi-note { color: #718594; font-size: .75rem; margin-top: 3px; }
div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #DCE6EC;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(18,48,74,0.045);
}
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: #315CFF;
    color: #FFFFFF;
    border: 1px solid #315CFF;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: #2448D8;
    border-color: #2448D8;
    color: #FFFFFF;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE6EC;
    padding: 15px;
    border-radius: 13px;
}
div[data-testid="stMetricLabel"] { color: #647887; }
div[data-testid="stMetricValue"] { color: #12304A; }
.stProgress > div > div > div > div { background: #00AFA3; }
hr { border-color: #DCE6EC; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #12304A; }
.stApp p, .stApp label, .stApp .stMarkdown { color: #344F61; }
[data-testid="stDataFrame"] { border: 1px solid #DCE6EC; border-radius: 12px; }
div[data-testid="stAlert"] { border-radius: 12px; }
.student-card {
    padding: 13px;
    border: 1px solid rgba(99,230,216,0.48);
    border-radius: 12px;
    background: rgba(255,255,255,0.10);
    color: #F4F7FF !important;
    font-size: 12px;
    line-height: 1.7;
}
.student-card strong { color: #63E6D8 !important; }
.student-card { line-height: 1.85; }
.kicker { color: #315CFF; }
.stButton > button:focus { outline: 3px solid #FF9F43; outline-offset: 2px; }

.student-info-panel {
    margin: -7px 0 27px 0;
    padding: 19px 22px 20px;
    border: 1px solid #C9D8F2;
    border-left: 5px solid #315CFF;
    border-radius: 16px;
    background: linear-gradient(110deg, #FFFFFF 0%, #EEF3FF 55%, #E5FAF7 100%);
    box-shadow: 0 7px 22px rgba(20, 33, 61, 0.07);
}
.student-info-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 15px;
    flex-wrap: wrap;
}
.student-info-kicker {
    color: #315CFF;
    font-size: 10px;
    font-weight: 900;
    letter-spacing: 1.7px;
}
.student-info-course {
    color: #FFFFFF;
    background: #14213D;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .8px;
}
.student-info-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}
.student-info-item {
    background: rgba(255,255,255,.82);
    border: 1px solid #DCE6F4;
    border-radius: 10px;
    padding: 10px 12px;
    min-height: 58px;
}
.student-info-item span {
    display: block;
    color: #61728D;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 5px;
}
.student-info-item strong {
    display: block;
    color: #14213D;
    font-size: 13px;
    line-height: 1.35;
    font-weight: 750;
}
@media (max-width: 800px) {
    .student-info-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 520px) {
    .student-info-grid { grid-template-columns: 1fr; }
}


/* ---------------------------------------------------------
   REFINED ORIGINAL DESIGN — preserve layout, improve finish
--------------------------------------------------------- */
:root {
    --navy: #14213D;
    --blue: #315CFF;
    --teal: #00AFA3;
    --orange: #FF9F43;
}
.stApp {
    background:
      radial-gradient(circle at 88% 2%, rgba(49,92,255,.055), transparent 24rem),
      #F5F7FC !important;
}
.block-container {
    max-width: 1380px;
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
}
[data-testid="stHeader"] {
    background: rgba(245,247,252,.92) !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(165deg,#14213D 0%,#101D38 58%,#0B1730 100%) !important;
    border-right: 1px solid rgba(91,132,255,.45) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #EAF0FF !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #AFC0DE !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 9px;
    padding: 5px 8px;
    transition: background .18s ease, color .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(99,230,216,.12);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(49,92,255,.25);
}
[data-testid="stSidebar"] hr {
    border-color: rgba(190,208,240,.24) !important;
}
.hero {
    position: relative;
    overflow: hidden;
    padding: 29px 34px 25px;
    border: 1px solid #D4E0F4;
    border-radius: 21px;
    background: linear-gradient(112deg,#FFFFFF 0%,#F0F4FF 52%,#E5FAF7 100%);
    margin-bottom: 23px;
    box-shadow: 0 9px 26px rgba(20,33,61,.065);
}
.hero:after {
    content: "";
    position: absolute;
    width: 230px;
    height: 230px;
    right: -95px;
    top: -125px;
    border: 1px solid rgba(49,92,255,.13);
    border-radius: 50%;
    box-shadow: 0 0 0 24px rgba(49,92,255,.035),0 0 0 49px rgba(0,175,163,.025);
    pointer-events: none;
}
.hero-topline {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:12px;
    flex-wrap:wrap;
    position:relative;
    z-index:1;
}
.hero-chip {
    display:inline-flex;
    align-items:center;
    padding:6px 11px;
    border-radius:30px;
    background:#E9F0FF;
    border:1px solid #D7E3FF;
    color:#315CFF;
    font-size:9px;
    font-weight:900;
    letter-spacing:1px;
}
.hero h1 {
    color:#14213D !important;
    font-size:clamp(2rem,3.2vw,2.65rem);
    line-height:1.12;
    letter-spacing:-1.1px;
    margin:17px 0 0;
    font-weight:850;
    position:relative;
    z-index:1;
}
.hero p {
    color:#596B84 !important;
    margin:10px 0 0;
    font-size:1rem;
    line-height:1.65;
    position:relative;
    z-index:1;
}
.hero-bottomline {
    display:flex;
    gap:20px;
    flex-wrap:wrap;
    margin-top:22px;
    padding-top:13px;
    border-top:1px solid #DDE6F3;
    color:#8190A7;
    font-size:8px;
    font-weight:900;
    letter-spacing:1.1px;
    position:relative;
    z-index:1;
}
.section-card {
    border:1px solid #E2E8F2;
    border-radius:16px;
    box-shadow:0 6px 18px rgba(20,33,61,.045);
    padding:20px 22px;
}
.section-card h3 {
    color:#172B4D !important;
    font-weight:800;
    letter-spacing:-.25px;
}
.kpi {
    position:relative;
    overflow:hidden;
    background:linear-gradient(155deg,#FFFFFF 0%,#FBFCFF 100%);
    border:1px solid #E2E8F2;
    border-top:0;
    border-radius:15px;
    padding:18px 18px 17px;
    min-height:118px;
    box-shadow:0 6px 18px rgba(20,33,61,.045);
    transition:transform .18s ease,box-shadow .18s ease;
}
.kpi:before {
    content:"";
    position:absolute;
    left:0; top:0; bottom:0;
    width:4px;
    background:linear-gradient(180deg,#315CFF,#00AFA3);
}
.kpi:after {
    content:"";
    position:absolute;
    width:80px;height:80px;
    right:-39px;bottom:-47px;
    border-radius:50%;
    background:rgba(49,92,255,.045);
}
.kpi:hover {
    transform:translateY(-2px);
    box-shadow:0 10px 22px rgba(20,33,61,.075);
}
.kpi-label {
    color:#74839A !important;
    font-size:.72rem;
    font-weight:800;
    letter-spacing:.65px;
}
.kpi-value {
    color:#172B4D !important;
    font-size:1.85rem;
    font-weight:850;
    letter-spacing:-.7px;
    margin-top:8px;
}
.kpi-note { color:#97A2B3 !important; font-size:.72rem; margin-top:4px; }
.student-info-panel {
    margin:0 0 27px;
    padding:19px 21px 21px;
    border:1px solid #D9E4F5;
    border-left:4px solid #315CFF;
    border-radius:17px;
    background:linear-gradient(112deg,#FFFFFF 0%,#F1F5FF 57%,#EAF9F7 100%);
    box-shadow:0 7px 20px rgba(20,33,61,.05);
}
.student-info-heading { margin-bottom:14px; }
.student-info-kicker { color:#315CFF; }
.student-info-course {
    background:linear-gradient(100deg,#14213D,#263D68);
    box-shadow:0 3px 9px rgba(20,33,61,.12);
}
.student-info-grid { gap:9px; }
.student-info-item {
    background:rgba(255,255,255,.9);
    border:1px solid #E1E8F3;
    border-radius:11px;
    padding:11px 13px;
    transition:border-color .15s ease,transform .15s ease;
}
.student-info-item:hover {
    border-color:#B8C9F0;
    transform:translateY(-1px);
}
.student-info-item span { color:#8290A5; }
.student-info-item strong { color:#1A2D4B; }
.workflow-card, .section-card { transition:box-shadow .18s ease,transform .18s ease; }
.workflow-card:hover, .section-card:hover {
    box-shadow:0 9px 22px rgba(20,33,61,.065);
}
div[data-testid="stForm"] {
    border:1px solid #E2E8F2;
    border-radius:17px;
    box-shadow:0 7px 20px rgba(20,33,61,.045);
}
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background:linear-gradient(100deg,#315CFF,#2448D8) !important;
    border:0 !important;
    border-radius:10px !important;
    box-shadow:0 5px 13px rgba(49,92,255,.18);
    transition:transform .15s ease,box-shadow .15s ease;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background:linear-gradient(100deg,#2448D8,#193BB8) !important;
    transform:translateY(-1px);
    box-shadow:0 8px 16px rgba(49,92,255,.23);
}
div[data-testid="stMetric"], [data-testid="stDataFrame"] {
    border:1px solid #E2E8F2;
    border-radius:13px;
    box-shadow:0 4px 13px rgba(20,33,61,.035);
}
div[data-testid="stAlert"] { border-radius:12px; }
.stProgress > div > div > div > div { background:linear-gradient(90deg,#00AFA3,#315CFF); }
.stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:#172B4D; }
.stApp p,.stApp label { color:#435570; }
.stCaption, [data-testid="stCaptionContainer"] { color:#8290A5; }
@media (max-width:800px) {
    .block-container { padding-top:1rem !important; }
    .hero { padding:23px 21px; }
    .hero-bottomline { gap:9px; }
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# PROJECT DATASET SUMMARY
# These are fixed summary statistics from the prepared dataset.
# No raw customer/order records are loaded by this demo app.
# ---------------------------------------------------------
TOTAL_ORDERS = 46410
RETURNED_ORDERS = 10349
NON_RETURNED_ORDERS = 36061
RETURN_RATE = RETURNED_ORDERS / TOTAL_ORDERS

# Reported held-out evaluation results for the selected models.
RETURN_MODEL_ACCURACY = 0.6675
RETURN_MODEL_RECALL = 0.65
REASON_MODEL_ACCURACY = 0.205

# ---------------------------------------------------------
# LOAD MODELS AND METADATA
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    return (
        ort.InferenceSession("return_prediction_model.onnx"),
        ort.InferenceSession("return_reason_model.onnx")
    )

@st.cache_data
def load_metadata():
    with open("model_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)

try:
    return_model, reason_model = load_models()
    metadata = load_metadata()
except Exception as e:
    st.error("Could not load the model files or metadata.")
    st.code(str(e))
    st.info("Keep app.py, both ONNX files, and model_metadata.json in the same project folder.")
    st.stop()

category_options = metadata["categorical_options"]
defaults = metadata["defaults"]
categorical_features = ["payment_method", "channel", "state", "category"]

# ---------------------------------------------------------
# MODEL FUNCTIONS
# ---------------------------------------------------------
def prepare_input(data, session):
    feed = {}
    for item in session.get_inputs():
        name = item.name
        value = data[name]
        if name in categorical_features:
            feed[name] = np.array([[str(value)]], dtype=object)
        else:
            feed[name] = np.array([[float(value)]], dtype=np.float32)
    return feed

def get_prediction(session, data):
    return session.run(None, prepare_input(data, session))

def get_return_score(outputs):
    if len(outputs) < 2:
        return None
    probabilities = outputs[1]
    if isinstance(probabilities, list):
        probabilities = probabilities[0]
    if isinstance(probabilities, dict):
        return float(probabilities.get(1, probabilities.get("1", 0)))
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 2 and probabilities.shape[1] > 1:
        return float(probabilities[0][1])
    return None

def decode_label(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value

suggestions = {
    "size too small": "Improve size charts and fitting details.",
    "size too large": "Provide clearer sizing information.",
    "fit not as expected": "Add detailed fit and measurement guidance.",
    "colour different": "Use accurate product photos and colour descriptions.",
    "damaged in transit": "Improve packaging and handling.",
    "defective": "Improve product quality checks.",
    "not as described": "Make product descriptions more accurate.",
    "not comfortable": "Provide detailed material and comfort information.",
    "late delivery": "Improve delivery estimates and logistics.",
    "changed mind": "Provide clearer product information before purchase.",
    "allergic reaction": "Clearly mention product ingredients and materials."
}

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------------------------------------------------
# REUSABLE UI
# ---------------------------------------------------------
def show_hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-topline"><div class="kicker">{kicker}</div>'
        f'<span class="hero-chip">✦ AI-POWERED PROJECT</span></div>'
        f'<h1>{title}</h1><p>{subtitle}</p>'
        f'<div class="hero-bottomline"><span>EARLY RETURN RISK INSIGHTS</span>'
        f'<span>BUILT WITH MACHINE LEARNING</span></div></div>',
        unsafe_allow_html=True
    )

def show_kpi(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📦 Return Before It Ships")
    st.caption("INTELLIGENT E-COMMERCE RETURN PREDICTION")
    st.caption("STUDENT EDITION 2.1")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Predict Return", "Model Analytics", "Prediction History", "About Project"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**AI-Powered Risk Insights**")
    st.caption("Estimate return risk before an order is shipped.")
    st.markdown(
        '<div class="student-card">'
        '<strong>PROJECT DETAILS</strong><br>'
        'Student: Iqra Zahid<br>'
        'Registration No.: 013515<br>'
        'Course: Machine Learning Lab<br>'
        'Program: B.Tech Artificial Intelligence<br>'
        'Department: DECE<br>'
        'International Islamic University Islamabad'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div style="padding:12px;border:1px solid #304563;border-radius:12px;'
        'background:#1B2D50;color:#F4F7FF;font-size:12px;">'
        'MODEL STATUS<br><span style="color:#63E6D8;font-weight:700;">● ONNX models loaded</span>'
        '</div>',
        unsafe_allow_html=True
    )
    st.caption("Demo application • Synthetic dataset")

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    show_hero(
        "MACHINE LEARNING • E-COMMERCE",
        "Return Before It Ships",
        "Predict Returns Before They Ship. | Intelligent E-Commerce Return Prediction System."
    )


    st.markdown("""
    <div class="student-info-panel">
      <div class="student-info-heading">
        <span class="student-info-kicker">PROJECT SUBMISSION</span>
        <span class="student-info-course">MACHINE LEARNING LAB</span>
      </div>
      <div class="student-info-grid">
        <div class="student-info-item"><span>STUDENT</span><strong>Iqra Zahid</strong></div>
        <div class="student-info-item"><span>REGISTRATION NO.</span><strong>013515</strong></div>
        <div class="student-info-item"><span>PROGRAM</span><strong>B.Tech Artificial Intelligence</strong></div>
        <div class="student-info-item"><span>DEPARTMENT</span><strong>Electrical & Computer Engineering</strong></div>
        <div class="student-info-item"><span>UNIVERSITY</span><strong>International Islamic University Islamabad</strong></div>
        <div class="student-info-item"><span>COURSE</span><strong>Machine Learning Lab</strong></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Dataset at a glance")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_kpi("TOTAL ELIGIBLE ORDERS", f"{TOTAL_ORDERS:,}", "Prepared dataset")
    with c2:
        show_kpi("RETURNED ORDERS", f"{RETURNED_ORDERS:,}", "Historical labelled outcomes")
    with c3:
        show_kpi("NON-RETURNED ORDERS", f"{NON_RETURNED_ORDERS:,}", "Historical labelled outcomes")
    with c4:
        show_kpi("OVERALL RETURN RATE", f"{RETURN_RATE:.2%}", "In the prepared dataset")

    st.markdown("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="section-card"><h3>Order outcome distribution</h3>'
                    '<p class="small-muted">Counts from the prepared dataset, not live predictions.</p></div>',
                    unsafe_allow_html=True)
        outcome_chart = pd.DataFrame(
            {"Orders": [RETURNED_ORDERS, NON_RETURNED_ORDERS]},
            index=["Returned", "Not returned"]
        )
        st.bar_chart(outcome_chart, use_container_width=True, height=260)
    with right:
        st.markdown('<div class="section-card"><h3>Return share</h3>'
                    '<p class="small-muted">Share of eligible orders that were returned.</p></div>',
                    unsafe_allow_html=True)
        st.metric("Historical return rate", f"{RETURN_RATE:.2%}")
        st.progress(RETURN_RATE)
        st.caption(f"{RETURNED_ORDERS:,} returned orders out of {TOTAL_ORDERS:,} eligible orders.")

    st.markdown("### Live session activity")
    history_df = pd.DataFrame(st.session_state.prediction_history)
    session_total = len(history_df)
    session_high = int((history_df["risk"] == "High").sum()) if session_total else 0
    session_low = session_total - session_high
    s1, s2, s3 = st.columns(3)
    with s1:
        show_kpi("PREDICTIONS THIS SESSION", str(session_total), "Resets when the app session ends")
    with s2:
        show_kpi("HIGH-RISK RESULTS", str(session_high), "From current session predictions")
    with s3:
        show_kpi("LOW-RISK RESULTS", str(session_low), "From current session predictions")

    st.markdown("### How the system works")
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="section-card"><h3>01 · Enter details</h3>'
                    '<p class="small-muted">Provide order, customer, shipping and product information.</p></div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown('<div class="section-card"><h3>02 · ML prediction</h3>'
                    '<p class="small-muted">The trained ONNX classification model estimates return probability.</p></div>',
                    unsafe_allow_html=True)
    with c:
        st.markdown('<div class="section-card"><h3>03 · Take action</h3>'
                    '<p class="small-muted">Review the predicted risk and possible return reason.</p></div>',
                    unsafe_allow_html=True)

    st.info("Start with **Predict Return** in the sidebar to assess an order.")
    st.caption("Dataset summary figures describe the prepared synthetic dataset. Session activity counts only predictions made during this app session.")

# ---------------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------------
elif page == "Predict Return":
    show_hero("PREDICTION WORKSPACE", "Assess an Order",
              "Enter the order attributes below to estimate its return risk.")

    st.markdown("### Order and customer information")
    with st.expander("ℹ️ Input guide — what do these fields mean?"):
        st.write(
            "- **Payment Method / Order Channel:** How and where the order was placed.\\n"
            "- **Customer State:** Customer location category used by the model.\\n"
            "- **Product Category:** Main category of the ordered product.\\n"
            "- **Shipping Fee:** Delivery charge for the order.\\n"
            "- **Days Since Signup:** Number of days since the customer registered.\\n"
            "- **Order and item values:** Quantity, price, discount, rating and item counts.\\n"
            "- **Order Month / Day:** Calendar month and weekday encoded as numbers."
        )
    with st.form("order_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            payment_method = st.selectbox("Payment Method", category_options["payment_method"])
            channel = st.selectbox("Order Channel", category_options["channel"])
            state = st.selectbox("Customer State", category_options["state"])
            category = st.selectbox("Product Category", category_options["category"])
            shipping_fee = st.number_input("Shipping Fee", min_value=0.0,
                                           value=float(defaults["shipping_fee"]), step=1.0)
            days_since_signup = st.number_input("Days Since Signup", min_value=0,
                                                value=int(defaults["days_since_signup"]), step=1)
            total_quantity = st.number_input("Total Quantity", min_value=1,
                                             value=max(1, int(defaults["total_quantity"])), step=1)
            total_value = st.number_input("Total Order Value", min_value=0.0,
                                         value=max(0.0, float(defaults["total_value"])), step=10.0)
        with col_b:
            avg_unit_price = st.number_input("Average Unit Price", min_value=0.0,
                                            value=max(0.0, float(defaults["avg_unit_price"])), step=1.0)
            avg_discount = st.number_input("Average Discount (%)", min_value=0.0, max_value=100.0,
                                          value=float(defaults["avg_discount"]), step=1.0)
            avg_rating = st.number_input("Average Product Rating", min_value=0.0, max_value=5.0,
                                        value=float(defaults["avg_rating"]), step=0.1)
            unique_products = st.number_input("Unique Products", min_value=1,
                                              value=max(1, int(defaults["unique_products"])), step=1)
            item_count = st.number_input("Number of Items", min_value=1,
                                         value=max(1, int(defaults["item_count"])), step=1)
            order_month = st.number_input("Order Month", min_value=1, max_value=12,
                                         value=int(defaults["order_month"]), step=1)
            order_day = st.number_input("Order Day (0 = Monday, 6 = Sunday)", min_value=0,
                                       max_value=6, value=int(defaults["order_day"]), step=1)

        submitted = st.form_submit_button("✨  Predict Return Risk", use_container_width=True)

    if submitted:
        input_data = {
            "payment_method": payment_method,
            "channel": channel,
            "state": state,
            "shipping_fee": shipping_fee,
            "days_since_signup": days_since_signup,
            "total_quantity": total_quantity,
            "total_value": total_value,
            "avg_unit_price": avg_unit_price,
            "avg_discount": avg_discount,
            "avg_rating": avg_rating,
            "unique_products": unique_products,
            "item_count": item_count,
            "category": category,
            "order_month": order_month,
            "order_day": order_day
        }

        try:
            prediction_outputs = get_prediction(return_model, input_data)
            prediction = int(np.asarray(prediction_outputs[0]).reshape(-1)[0])
            score = get_return_score(prediction_outputs)
            risk = "High" if prediction == 1 else "Low"
            reason = "Not generated for low-risk prediction"
            suggestion = "Continue normal order processing and monitoring."

            if prediction == 1:
                reason_outputs = get_prediction(reason_model, input_data)
                reason = str(decode_label(np.asarray(reason_outputs[0]).reshape(-1)[0]))
                suggestion = suggestions.get(reason.lower(),
                                              "Review the product listing and improve its details.")

            st.session_state.prediction_history.insert(0, {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "risk": risk,
                "return_score": round(score * 100, 2) if score is not None else None,
                "possible_reason": reason,
                "category": category,
                "channel": channel
            })

            st.markdown("---")
            st.markdown("## Prediction Result")
            result_col, detail_col = st.columns([1, 1.5])
            with result_col:
                if risk == "High":
                    st.error("HIGH RETURN RISK")
                else:
                    st.success("LOW RETURN RISK")
                if score is not None:
                    st.metric("Estimated Return Score", f"{score * 100:.2f}%")
                    st.progress(float(np.clip(score, 0, 1)))
                    st.caption("Probability estimate returned by the trained model.")
                else:
                    st.info("The model did not return a probability score for this output.")
            with detail_col:
                st.markdown('<div class="section-card"><h3>Prediction insight</h3>'
                            f'<p><b>Risk category:</b> {risk}</p>'
                            f'<p><b>Possible return reason:</b> {reason}</p>'
                            f'<p><b>Suggested action:</b> {suggestion}</p></div>',
                            unsafe_allow_html=True)
            report_lines = [
                "RETURN BEFORE IT SHIPS — PREDICTION REPORT",
                "Student: Iqra Zahid | Registration No.: 013515",
                "Course: Machine Learning Lab | Department: DECE",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
                f"Predicted risk: {risk}",
                f"Estimated return score: {f'{score * 100:.2f}%' if score is not None else 'Not available'}",
                f"Possible return reason: {reason}",
                f"Suggested action: {suggestion}",
                "",
                "ORDER INPUTS"
            ]
            report_lines.extend([f"{key}: {value}" for key, value in input_data.items()])
            report_lines.extend([
                "",
                "LIMITATION",
                "This is an experimental prediction based on a synthetic demonstration dataset. It is not a guarantee of customer behavior. The possible return reason is experimental."
            ])
            st.download_button(
                "⬇ Download this prediction report",
                data="\\n".join(report_lines).encode("utf-8"),
                file_name="return_before_it_ships_prediction_report.txt",
                mime="text/plain",
                use_container_width=True
            )
            st.caption("This is an experimental prediction based on a synthetic demo dataset, not a guarantee of customer behavior.")
        except Exception as e:
            st.error("Prediction could not be completed. Check that the model files match this app.")
            st.code(str(e))

# ---------------------------------------------------------
# MODEL ANALYTICS PAGE
# ---------------------------------------------------------
elif page == "Model Analytics":
    show_hero("MODEL EVALUATION", "Machine Learning Analytics",
              "A transparent view of the selected models and their reported test performance.")

    st.markdown("### Return prediction model")
    m1, m2, m3 = st.columns(3)
    with m1:
        show_kpi("TEST ACCURACY", f"{RETURN_MODEL_ACCURACY:.2%}", "Balanced Logistic Regression")
    with m2:
        show_kpi("RETURN RECALL", f"{RETURN_MODEL_RECALL:.0%}", "Returned orders detected")
    with m3:
        show_kpi("TEST SET SIZE", "9,326", "Temporal hold-out test set")

    st.markdown("")
    st.markdown('<div class="section-card"><h3>Return model: reported metrics</h3>'
                '<p class="small-muted">Accuracy and recall are shown as separate evaluation measures. Recall is especially relevant when identifying returned orders.</p></div>',
                unsafe_allow_html=True)
    metric_chart = pd.DataFrame(
        {"Score (%)": [RETURN_MODEL_ACCURACY * 100, RETURN_MODEL_RECALL * 100]},
        index=["Accuracy", "Return recall"]
    )
    st.bar_chart(metric_chart, height=230)

    st.markdown("### Return reason classifier")
    r1, r2 = st.columns([1, 1.4])
    with r1:
        show_kpi("REASON MODEL ACCURACY", f"{REASON_MODEL_ACCURACY:.2%}", "Experimental multi-class classifier")
    with r2:
        st.markdown('<div class="section-card"><h3>How to interpret this result</h3>'
                    '<p class="small-muted">The reason classifier has limited predictive performance. Its output is an experimental possible reason, not a confirmed explanation for an individual order.</p></div>',
                    unsafe_allow_html=True)

    st.markdown("### Evaluation notes")
    st.write(
        "- The return model was evaluated using a time-based train/test split.\n"
        "- The balanced model prioritizes detecting returned orders more than the original majority-class baseline.\n"
        "- Accuracy alone can hide poor performance on the minority return class, so recall is also reported.\n"
        "- The reason model is less reliable and should be interpreted cautiously."
    )
    st.warning("These are the project's reported evaluation results. They are not live performance measurements and may not generalize to real retail data.")

# ---------------------------------------------------------
# HISTORY PAGE
# ---------------------------------------------------------
elif page == "Prediction History":
    show_hero("SESSION ACTIVITY", "Prediction History",
              "Review, filter and export predictions made during the current app session.")
    history = pd.DataFrame(st.session_state.prediction_history)
    if history.empty:
        st.info("No predictions yet. Go to Predict Return and assess an order first.")
        st.markdown(
            '<div class="section-card"><h3>What you can do here</h3>'
            '<p class="small-muted">Every prediction made in this active session is collected here. '
            'You can review risk categories, compare estimated scores and export the session record.</p></div>',
            unsafe_allow_html=True
        )
    else:
        total = len(history)
        high_count = int((history["risk"] == "High").sum())
        low_count = total - high_count
        avg_score = history["return_score"].dropna().mean() if history["return_score"].notna().any() else None
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total predictions", total)
        h2.metric("High risk", high_count)
        h3.metric("Low risk", low_count)
        h4.metric("Average score", f"{avg_score:.1f}%" if avg_score is not None else "N/A")

        st.markdown("### Filter prediction records")
        selected_risk = st.selectbox("Risk category", ["All", "High", "Low"])
        filtered = history if selected_risk == "All" else history[history["risk"] == selected_risk]

        chart_col, insight_col = st.columns([1.1, 1])
        with chart_col:
            st.markdown("#### Risk distribution")
            risk_counts = history["risk"].value_counts().reindex(["High", "Low"], fill_value=0)
            st.bar_chart(pd.DataFrame({"Predictions": risk_counts}), height=220)
        with insight_col:
            st.markdown("#### Session insight")
            high_share = (high_count / total) * 100 if total else 0
            st.metric("High-risk share in this session", f"{high_share:.1f}%")
            st.caption("This describes only the predictions made in this browser session, not the full dataset or all customers.")

        st.markdown("### Prediction records")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download filtered history as CSV", csv,
                           file_name="return_prediction_history.csv",
                           mime="text/csv")
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()

# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------
elif page == "About Project":
    show_hero("PROJECT INFORMATION", "About the System",
              "A machine-learning application for early e-commerce return-risk estimation.")
    st.markdown(
        '<div class="section-card"><h3>Project and student information</h3>'
        '<p class="small-muted"><b>Project:</b> Return Before It Ships<br>'
        '<b>Student:</b> Iqra Zahid<br>'
        '<b>Registration No.:</b> 013515<br>'
        '<b>Program:</b> B.Tech Artificial Intelligence<br>'
        '<b>Department:</b> Department of Electrical and Computer Engineering (DECE)<br>'
        '<b>Course:</b> Machine Learning Lab<br>'
        '<b>University:</b> International Islamic University Islamabad</p></div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-card"><h3>Project objective</h3>'
                '<p class="small-muted">The system estimates whether an order may be returned and, for high-risk predictions, provides an experimental possible return reason.</p></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-card"><h3>Dataset</h3>'
                '<p class="small-muted">The prepared dataset contains 46,410 eligible orders, including 10,349 returned and 36,061 non-returned orders. It is a synthetic demonstration dataset, not real customer records.</p></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-card"><h3>Technology stack</h3>'
                '<p class="small-muted">Python · Streamlit · Pandas · NumPy · ONNX Runtime · Supervised Machine Learning</p></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-card"><h3>Important limitations</h3>'
                '<p class="small-muted">The project uses a synthetic demonstration dataset. Predictions may not generalize to real retailers or customers. The reason classifier is experimental and its output should not be treated as a confirmed cause. The analytics page displays previously reported test metrics, not a live retraining or evaluation process.</p></div>',
                unsafe_allow_html=True)

st.markdown("---")
st.caption("RETURN BEFORE IT SHIPS  •  Student Edition 2.1  •  Iqra Zahid | 013515  •  Machine Learning Lab | DECE  •  Experimental decision-support demo")
