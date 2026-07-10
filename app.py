"""
app.py
──────
Streamlit web app for Diabetes Risk Assessment.
Uses all 3 trained models: Logistic Regression, Random Forest, XGBoost
"""

import streamlit as st
import pickle
import numpy as np
import os

st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetes Risk Assessment")
st.write("Enter your health indicators below to assess your diabetes risk using 3 ML models.")
st.caption("Dataset: BRFSS 2015 | Models: Logistic Regression, Random Forest, XGBoost")

# ── Load models & scaler ──────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        with open("models/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("models/logistic_regression.pkl", "rb") as f:
            lr = pickle.load(f)
        with open("models/random_forest.pkl", "rb") as f:
            rf = pickle.load(f)
        with open("models/xgboost.pkl", "rb") as f:
            xgb = pickle.load(f)
        return scaler, lr, rf, xgb
    except FileNotFoundError as e:
        return None, None, None, None

scaler, lr, rf, xgb = load_models()

if scaler is None:
    st.error("❌ Models not found! Please run prepare_data.py then train_models.py first.")
    st.stop()

st.success("✅ All 3 models loaded successfully!")
st.divider()

# ── Input Form ────────────────────────────────────────────────
st.subheader("📋 Enter Your Health Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🫀 Cardiovascular**")
    HighBP             = st.selectbox("High Blood Pressure?",       [0, 1], format_func=lambda x: "Yes" if x else "No")
    HighChol           = st.selectbox("High Cholesterol?",          [0, 1], format_func=lambda x: "Yes" if x else "No")
    CholCheck          = st.selectbox("Cholesterol Check in 5 yrs?",[0, 1], format_func=lambda x: "Yes" if x else "No")
    Stroke             = st.selectbox("Ever had a Stroke?",         [0, 1], format_func=lambda x: "Yes" if x else "No")
    HeartDiseaseorAttack = st.selectbox("Heart Disease / Attack?",  [0, 1], format_func=lambda x: "Yes" if x else "No")

with col2:
    st.markdown("**🏃 Lifestyle**")
    BMI               = st.slider("BMI", 10.0, 60.0, 25.0, 0.5)
    Smoker            = st.selectbox("Smoker (100+ cigarettes ever)?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    HvyAlcoholConsump = st.selectbox("Heavy Alcohol Consumption?",     [0, 1], format_func=lambda x: "Yes" if x else "No")
    PhysActivity      = st.selectbox("Physical Activity (last 30 days)?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    Fruits            = st.selectbox("Eat Fruits daily?",  [0, 1], format_func=lambda x: "Yes" if x else "No")
    Veggies           = st.selectbox("Eat Veggies daily?", [0, 1], format_func=lambda x: "Yes" if x else "No")

with col3:
    st.markdown("**👤 Demographics & Health**")
    Age       = st.slider("Age Group (1=18-24 … 13=80+)", 1, 13, 7)
    Sex       = st.selectbox("Sex", [0, 1], format_func=lambda x: "Male" if x else "Female")
    Education = st.slider("Education Level (1=None … 6=College grad)", 1, 6, 4)
    Income    = st.slider("Income Level (1=<$10k … 8=>$75k)", 1, 8, 5)
    GenHlth   = st.slider("General Health (1=Excellent … 5=Poor)", 1, 5, 3)
    MentHlth  = st.slider("Poor Mental Health Days (last 30)", 0, 30, 0)
    PhysHlth  = st.slider("Poor Physical Health Days (last 30)", 0, 30, 0)
    DiffWalk  = st.selectbox("Difficulty Walking?",  [0, 1], format_func=lambda x: "Yes" if x else "No")
    AnyHealthcare = st.selectbox("Have Healthcare Coverage?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    NoDocbcCost   = st.selectbox("Skipped Doctor due to Cost?", [0, 1], format_func=lambda x: "Yes" if x else "No")

st.divider()

# ── Predict ───────────────────────────────────────────────────
if st.button("🔍 Assess Diabetes Risk", use_container_width=True, type="primary"):

    features = np.array([[
        HighBP, HighChol, CholCheck, BMI, Smoker,
        Stroke, HeartDiseaseorAttack, PhysActivity, Fruits,
        Veggies, HvyAlcoholConsump, AnyHealthcare, NoDocbcCost,
        GenHlth, MentHlth, PhysHlth, DiffWalk,
        Sex, Age, Education, Income
    ]])

    features_scaled = scaler.transform(features)

    # Predictions from all 3 models
    models = {
        "Logistic Regression": lr,
        "Random Forest":       rf,
        "XGBoost":             xgb,
    }
    icons  = {"Logistic Regression": "📈", "Random Forest": "🌲", "XGBoost": "⚡"}
    colors = {"Logistic Regression": "#4C72B0", "Random Forest": "#55A868", "XGBoost": "#C44E52"}

    preds  = {}
    probas = {}
    for name, model in models.items():
        preds[name]  = model.predict(features_scaled)[0]
        probas[name] = model.predict_proba(features_scaled)[0][1] * 100

    # Ensemble (majority vote)
    votes = sum(preds.values())
    ensemble_risk = "HIGH RISK 🔴" if votes >= 2 else "LOW RISK 🟢"
    avg_proba = np.mean(list(probas.values()))

    st.subheader("📊 Prediction Results")

    # Ensemble result
    if votes >= 2:
        st.error(f"### ⚠️ Ensemble Decision: {ensemble_risk}")
    else:
        st.success(f"### ✅ Ensemble Decision: {ensemble_risk}")

    st.metric("Average Risk Probability", f"{avg_proba:.1f}%")
    st.progress(int(avg_proba))

    st.divider()

    # Individual model results
    st.subheader("🤖 Individual Model Predictions")
    cols = st.columns(3)
    for i, (name, model) in enumerate(models.items()):
        with cols[i]:
            risk = probas[name]
            label = "HIGH RISK 🔴" if preds[name] == 1 else "LOW RISK 🟢"
            if preds[name] == 1:
                st.error(f"**{icons[name]} {name}**\n\n{label}")
            else:
                st.success(f"**{icons[name]} {name}**\n\n{label}")
            st.metric("Risk Probability", f"{risk:.1f}%")
            st.progress(int(risk))

    st.divider()

    # Risk factor breakdown
    st.subheader("⚠️ Your Key Risk Factors")
    risk_factors = []
    if HighBP:            risk_factors.append("🔴 High Blood Pressure")
    if HighChol:          risk_factors.append("🔴 High Cholesterol")
    if BMI >= 30:         risk_factors.append(f"🔴 Obese BMI ({BMI})")
    elif BMI >= 25:       risk_factors.append(f"🟡 Overweight BMI ({BMI})")
    if Smoker:            risk_factors.append("🔴 Smoker")
    if HeartDiseaseorAttack: risk_factors.append("🔴 Heart Disease / Attack history")
    if Stroke:            risk_factors.append("🔴 Stroke history")
    if GenHlth >= 4:      risk_factors.append("🔴 Poor General Health")
    if PhysActivity == 0: risk_factors.append("🟡 No Physical Activity")
    if DiffWalk:          risk_factors.append("🟡 Difficulty Walking")
    if Age >= 9:          risk_factors.append("🟡 Age 60+")
    if HvyAlcoholConsump: risk_factors.append("🟡 Heavy Alcohol Use")

    protective = []
    if Fruits:            protective.append("✅ Eats Fruits Daily")
    if Veggies:           protective.append("✅ Eats Vegetables Daily")
    if PhysActivity:      protective.append("✅ Physically Active")
    if not Smoker:        protective.append("✅ Non-Smoker")
    if BMI < 25:          protective.append("✅ Healthy BMI")
    if AnyHealthcare:     protective.append("✅ Has Healthcare Coverage")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Risk Factors Present:**")
        if risk_factors:
            for rf_item in risk_factors:
                st.write(rf_item)
        else:
            st.write("None identified 🎉")
    with col_b:
        st.markdown("**Protective Factors:**")
        if protective:
            for p in protective:
                st.write(p)
        else:
            st.write("Consider improving lifestyle factors")

    # Model comparison chart
    if os.path.exists("outputs/model_comparison.png"):
        st.divider()
        st.subheader("📈 Model Performance Comparison")
        st.image("outputs/model_comparison.png", use_container_width=True)

    if os.path.exists("outputs/feature_importance.png"):
        st.subheader("🔑 Feature Importance (Random Forest)")
        st.image("outputs/feature_importance.png", use_container_width=True)

st.divider()
st.caption("⚠️ Disclaimer: This tool is for educational purposes only. Not a medical diagnosis. Consult a doctor for medical advice.")
st.caption("Dataset: BRFSS 2015 | Models: Logistic Regression, Random Forest (200 trees), XGBoost (200 trees)")
