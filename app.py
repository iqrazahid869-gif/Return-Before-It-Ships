
import streamlit as st
import pandas as pd
import numpy as np
import onnxruntime as ort
import json

st.set_page_config(
    page_title="Return Before It Ships",
    page_icon="📦",
    layout="centered"
)

# Load ONNX models and metadata
return_model = ort.InferenceSession("return_prediction_model.onnx")
reason_model = ort.InferenceSession("return_reason_model.onnx")

with open("model_metadata.json", "r") as f:
    metadata = json.load(f)

category_options = metadata["categorical_options"]
defaults = metadata["defaults"]

categorical_features = [
    "payment_method", "channel", "state", "category"
]

numerical_features = [
    "shipping_fee", "days_since_signup",
    "total_quantity", "total_value",
    "avg_unit_price", "avg_discount",
    "avg_rating", "unique_products",
    "item_count", "order_month", "order_day"
]

features = [
    "payment_method", "channel", "state",
    "shipping_fee", "days_since_signup",
    "total_quantity", "total_value",
    "avg_unit_price", "avg_discount",
    "avg_rating", "unique_products",
    "item_count", "category",
    "order_month", "order_day"
]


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
    feed = prepare_input(data, session)
    outputs = session.run(None, feed)
    return outputs


def get_return_score(outputs):
    if len(outputs) < 2:
        return None

    probabilities = outputs[1]

    if isinstance(probabilities, list):
        probabilities = probabilities[0]

    if isinstance(probabilities, dict):
        return float(probabilities.get(1, probabilities.get("1", 0)))

    probabilities = np.asarray(probabilities)

    if probabilities.ndim == 2:
        return float(probabilities[0][1])

    return None


st.title("📦 Return Before It Ships")
st.subheader("AI-Based E-commerce Return Prediction")

st.write(
    "Enter order details to predict whether an order "
    "is likely to be returned."
)

st.header("Enter Order Details")

with st.form("order_form"):

    payment_method = st.selectbox(
        "Payment Method",
        category_options["payment_method"]
    )

    channel = st.selectbox(
        "Order Channel",
        category_options["channel"]
    )

    state = st.selectbox(
        "Customer State",
        category_options["state"]
    )

    category = st.selectbox(
        "Product Category",
        category_options["category"]
    )

    col1, col2 = st.columns(2)

    with col1:
        shipping_fee = st.number_input(
            "Shipping Fee",
            min_value=0.0,
            value=float(defaults["shipping_fee"])
        )

        days_since_signup = st.number_input(
            "Days Since Signup",
            min_value=0,
            value=int(defaults["days_since_signup"])
        )

        total_quantity = st.number_input(
            "Total Quantity",
            min_value=1,
            value=max(1, int(defaults["total_quantity"]))
        )

        total_value = st.number_input(
            "Total Order Value",
            min_value=0.0,
            value=max(0.0, float(defaults["total_value"]))
        )

        avg_unit_price = st.number_input(
            "Average Unit Price",
            min_value=0.0,
            value=max(0.0, float(defaults["avg_unit_price"]))
        )

        avg_discount = st.number_input(
            "Average Discount (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(defaults["avg_discount"])
        )

    with col2:
        avg_rating = st.number_input(
            "Average Product Rating",
            min_value=0.0,
            max_value=5.0,
            value=float(defaults["avg_rating"])
        )

        unique_products = st.number_input(
            "Unique Products",
            min_value=1,
            value=max(1, int(defaults["unique_products"]))
        )

        item_count = st.number_input(
            "Number of Items",
            min_value=1,
            value=max(1, int(defaults["item_count"]))
        )

        order_month = st.number_input(
            "Order Month",
            min_value=1,
            max_value=12,
            value=int(defaults["order_month"])
        )

        order_day = st.number_input(
            "Order Day (0 = Monday, 6 = Sunday)",
            min_value=0,
            max_value=6,
            value=int(defaults["order_day"])
        )

    submitted = st.form_submit_button(
        "Predict Return",
        use_container_width=True
    )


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

    prediction_outputs = get_prediction(
        return_model, input_data
    )

    prediction = prediction_outputs[0][0]

    st.divider()
    st.header("Prediction Result")

    score = get_return_score(prediction_outputs)

    if score is not None:
        st.metric(
            "Model Return Score",
            f"{score * 100:.2f}%"
        )

    if int(prediction) == 1:

        st.error("High Return Risk Predicted")

        st.subheader("Possible Return Reason")

        reason_outputs = get_prediction(
            reason_model, input_data
        )

        predicted_reason = reason_outputs[0][0]

        if isinstance(predicted_reason, bytes):
            predicted_reason = predicted_reason.decode("utf-8")

        st.write(f"**Predicted reason:** {predicted_reason}")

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

        st.subheader("Listing Improvement Suggestion")

        suggestion = suggestions.get(
            str(predicted_reason).lower(),
            "Review the product listing and improve its details."
        )

        st.info(suggestion)

    else:

        st.success("Low Return Risk Predicted")

        st.write(
            "The model predicts that this order is less likely to be returned."
        )

    st.caption(
        "Predictions are experimental and based on a synthetic demo dataset. "
        "They are not guarantees of actual customer behavior."
    )
