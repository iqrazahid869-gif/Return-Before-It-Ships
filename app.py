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
    page_title="ReturnIQ | Return Before It Ships",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# DARK PREMIUM THEME
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background: radial-gradient(circle at 15% 0%, #172554 0%, #0b1120 38%, #080d18 100%);
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111b32 0%, #0b1222 100%);
    border-right: 1px solid #263653;
}
[data-testid="stSidebar"] * { color: #e5e7eb; }
.hero {
    padding: 30px 32px; border: 1px solid #33476d; border-radius: 22px;
    background: linear-gradient(120deg, rgba(37,99,235,.27), rgba(124,58,237,.24), rgba(15,23,42,.88));
    margin-bottom: 24px;
}
.hero h1 { color: #fff; font-size: 2.45rem; margin: 5px 0 0 0; font-weight: 800; }
.hero p { color: #b8c7e6; margin: 9px 0 0 0; font-size: 1.02rem; }
.kicker { color:#93c5fd; font-weight:800; letter-spacing:1.7px; font-size:11px; }
.section-card {
    background: linear-gradient(145deg, #15223a, #101a2d);
    border: 1px solid #2b3d5d; border-radius: 18px;
    padding: 20px 22px; margin-bottom: 16px;
}
.section-card h3 { color:#f8fafc; margin-top:0; }
.small-muted { color:#9fb0cc; font-size:.9rem; }
.kpi {
    background: linear-gradient(145deg, #172943, #111c31);
    border: 1px solid #304563; border-radius: 16px;
    padding: 18px; min-height: 112px;
}
.kpi-label { color:#9fb0cc; font-size:.86rem; }
.kpi-value { color:#fff; font-size:1.8rem; font-weight:800; margin-top:7px; }
.kpi-note { color:#91a6c8; font-size:.75rem; margin-top:3px; }
div[data-testid="stForm"] {
    background: rgba(17,28,48,.78); border:1px solid #2b3d5d;
    padding:22px; border-radius:18px;
}
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background:linear-gradient(90deg,#2563eb,#7c3aed); color:white; border:0;
    border-radius:11px; font-weight:700; min-height:46px;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    border:1px solid #93c5fd; color:white;
}
div[data-testid="stMetric"] {
    background:#14233b; border:1px solid #304563;
    padding:15px; border-radius:14px;
}
div[data-testid="stMetricLabel"] { color:#a9bad5; }
div[data-testid="stMetricValue"] { color:white; }
.stProgress > div > div > div > div { background:linear-gradient(90deg,#2563eb,#a78bfa); }
hr { border-color:#2b3d5d; }
label, .stMarkdown, p { color:#dbe5f5; }
[data-testid="stDataFrame"] { border:1px solid #304563; border-radius:12px; }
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
        f'<div class="hero"><div class="kicker">{kicker}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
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
    st.markdown("## 📦 ReturnIQ")
    st.caption("RETURN BEFORE IT SHIPS")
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
        '<div style="padding:12px;border:1px solid #304563;border-radius:12px;'
        'background:#14233b;color:#a9bad5;font-size:12px;">'
        'MODEL STATUS<br><span style="color:#86efac;font-weight:700;">● ONNX models loaded</span>'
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
        "Understand potential return risk before an order leaves the warehouse."
    )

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
              "Review predictions made during the current app session.")
    history = pd.DataFrame(st.session_state.prediction_history)
    if history.empty:
        st.info("No predictions yet. Go to Predict Return and assess an order first.")
    else:
        st.metric("Total predictions in this session", len(history))
        st.dataframe(history, use_container_width=True, hide_index=True)
        csv = history.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download history as CSV", csv,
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
st.caption("RETURN BEFORE IT SHIPS  •  Machine Learning Project  •  Experimental decision-support demo")
