import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Athlete Performance Predictor",
    page_icon="🏃",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
with open("Linear_Athlete_model.pkl", "rb") as file:
    model = pickle.load(file)

# ---------------- HEADER ----------------
st.markdown(
    "<h1 style='text-align: center; color: #FF4B4B;'>🏆 Athlete Performance Predictor</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Predict an athlete's performance based on weekly training hours</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.header("📌 About This App")
st.sidebar.write(
    """
    This app uses **Linear Regression** to predict  
    **Athlete Performance Metric**  
    based on **Training Hours per Week**.
    """
)

st.sidebar.success("Model: Linear Regression")

# ---------------- INPUT SECTION ----------------
st.subheader("⏱️ Enter Training Details")

training_hours = st.slider(
    "Training Hours per Week",
    min_value=0.0,
    max_value=40.0,
    value=5.0,
    step=0.5
)

input_data = np.array([[training_hours]])

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Performance"):
    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("📊 Prediction Result")

    st.metric(
        label="🏅 Performance Metric",
        value=f"{prediction:.2f}"
    )

    if prediction >= 80:
        st.success("🔥 Excellent performance expected!")
    elif prediction >= 50:
        st.info("💪 Good performance expected!")
    else:
        st.warning("⚠️ Performance may need improvement")

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<p style='text-align: center; font-size: 12px;'>Built with ❤️ using Machine Learning</p>",
    unsafe_allow_html=True
)
