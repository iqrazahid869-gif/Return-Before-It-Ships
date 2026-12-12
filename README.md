<img width="1030" height="589" alt="return_before_it_ships_3" src="https://github.com/user-attachments/assets/b9e9ffa8-49f3-45ab-9349-a1a2dec9918c" />
<img width="1292" height="561" alt="return_before_it_ships_2" src="https://github.com/user-attachments/assets/a107c841-cf50-4c6c-bbfd-07148a9bb923" />
<img width="1344" height="642" alt="return_before_it_ships" src="https://github.com/user-attachments/assets/9c34ea1a-f953-4e42-826e-c024b5542aa5" />


# 📦 Return Before It Ships

### AI-Based E-commerce Return Prediction System

Return Before It Ships is a machine learning project designed to predict whether an e-commerce order is likely to be returned before shipment. It also predicts a possible return reason and provides suggestions for improving product listings.

## 🎯 Project Objectives

- Predict the likelihood of an order being returned.
- Identify possible reasons behind product returns.
- Provide suggestions to improve product listings.
- Explore customer return patterns using machine learning.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- ONNX Runtime
- Streamlit
- Git and GitHub

## 📊 Dataset

The project uses a simulated e-commerce retail dataset containing:

- Customers
- Products
- Orders
- Order Items
- Returns
- Reviews

The dataset contains approximately 49,000 orders and related customer, product, return, and review records.

**Note:** The dataset is synthetic and designed for demonstration and experimentation.

## 🤖 Machine Learning Models

Two machine learning pipelines are used:

1. **Return Prediction Model:** Predicts whether an order is likely to be returned.
2. **Return Reason Model:** Predicts a possible reason for a return.

The trained models were converted into ONNX format for deployment.

## 💻 Application Features

- Interactive order input form.
- Return risk prediction.
- Model return score.
- Possible return reason.
- Product listing improvement suggestions.

## 📈 Example Prediction

An example application test produced:

- Return Score: 53.14%
- Prediction: High Return Risk
- Predicted Reason: Colour Different
- Suggestion: Use accurate product photos and colour descriptions.

This is an illustrative prediction, not a guarantee of actual customer behavior.

## 🚀 Installation and Usage

Clone the repository:

```bash
git clone https://github.com/iqrazahid869-gif/Return-Before-It-Ships.git
```

Navigate to the project folder:

```bash
cd Return-Before-It-Ships
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Return-Before-It-Ships/
│
├── app.py
├── model_metadata.json
├── requirements.txt
├── return_prediction_model.onnx
├── return_reason_model.onnx
└── .gitignore
```

## ⚠️ Disclaimer

This project is developed for academic and educational purposes. Predictions are experimental and based on a synthetic dataset. They should not be treated as guarantees of actual customer behavior.

## 👩‍💻 Author

**Iqra Zahid**

B.E.Tech Artificial Intelligence

International Islamic University Islamabad

## Application Screenshots
## Application Screenshots

### 1. Application Interface
![Application Interface](https://github.com/user-attachments/assets/9c34ea1a-f953-4e42-826e-c024b5542aa5)

### 2. Prediction Results
![Prediction Results](https://github.com/user-attachments/assets/a107c841-cf50-4c6c-bbfd-07148a9bb923)

### 3. Model Output
![Model Output](https://github.com/user-attachments/assets/b9e9ffa8-49f3-45ab-9349-a1a2dec9918c)
