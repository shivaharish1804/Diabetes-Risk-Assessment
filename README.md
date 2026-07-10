# 🩺 Diabetes Risk Assessment

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange) ![SHAP](https://img.shields.io/badge/Explainability-SHAP-green)

Predict which individuals are at high risk of diabetes — and explain *why* — using an ensemble of machine learning models and SHAP explainability on real-world health survey data.

---

## The Problem

Diabetes affects over **537 million adults worldwide**, yet up to **50% of cases go undiagnosed** until serious complications appear. Early detection is critical — but most risk screening tools are either too simple (single risk scores) or inaccessible (expensive clinical tests).

If healthcare providers can identify high-risk individuals from routine health survey data, they can intervene early — recommending lifestyle changes, ordering targeted tests, or prioritising follow-up care — before the disease progresses.

---

## What This Project Does

- **Trains 3 models** (Logistic Regression, Random Forest, XGBoost) and compares them on Accuracy and ROC-AUC
- **Ensemble decision** — combines all 3 via majority vote for the most reliable prediction
- **Explains predictions using SHAP values** — both globally (which features drive diabetes risk most) and per-patient (why *this individual* is high risk)
- **Risk tier system** — classifies patients as 🟢 Low / 🟡 Medium / 🔴 High risk for prioritised clinical outreach
- **What-if analysis** — shows how changing modifiable factors (BMI, physical activity, cholesterol) shifts an individual's risk score
- **Interactive dashboard** — Streamlit app for healthcare workers to assess any patient in real time

---

## Novel Angle

Most ML projects stop at accuracy. This project delivers **actionable explainability**:

A clinician sees not just *"this patient has 76% diabetes risk"* but:
> *"The top reasons are: BMI of 34 (obese), high blood pressure, no physical activity in the last 30 days, and poor general health rating"*

The **what-if tool** shows:
> *"If this patient reduces BMI from 34 to 27 and starts physical activity, risk drops from 76% to 41%"*

This is the kind of output a real **primary care clinic, hospital, or public health team** would use for population-level screening.

---

## Dataset

**BRFSS 2015 — Behavioral Risk Factor Surveillance System**
Source: [Kaggle — Alex Teboul](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

The BRFSS is the United States' premier system of health-related telephone surveys, collecting data on health behaviours, chronic conditions, and preventive services from over **250,000 Americans annually**.

| Property | Detail |
|---|---|
| Records | 253,680 survey responses |
| Target | Diabetes / No Diabetes (binary) |
| Features | 21 health indicators |
| Class balance | Balanced via undersampling for fair training |

Features include cardiovascular indicators, lifestyle behaviours, mental & physical health ratings, demographics, and healthcare access — all collected without any blood test or clinical procedure.

---

## Results

| Model | Test Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | — | — |
| Random Forest | — | — |
| XGBoost | — | — |
| **Ensemble (Majority Vote)** | — | — |

*Fill in after running train_models.py*

**Top diabetes risk factors (SHAP):**
- General Health rating (self-reported)
- BMI
- High Blood Pressure
- Age group
- Physical Activity level
- High Cholesterol
- Difficulty Walking

---

## 🏥 Health Features Used (21 Indicators)

| Feature | Description |
|---|---|
| HighBP | High blood pressure (0/1) |
| HighChol | High cholesterol (0/1) |
| CholCheck | Cholesterol check in last 5 years |
| BMI | Body Mass Index |
| Smoker | Smoked 100+ cigarettes in lifetime |
| Stroke | Ever had a stroke |
| HeartDiseaseorAttack | Coronary heart disease or heart attack |
| PhysActivity | Physical activity in last 30 days |
| Fruits | Consumes fruit daily |
| Veggies | Consumes vegetables daily |
| HvyAlcoholConsump | Heavy alcohol consumption |
| AnyHealthcare | Has any healthcare coverage |
| NoDocbcCost | Skipped doctor visit due to cost |
| GenHlth | General health rating (1=Excellent … 5=Poor) |
| MentHlth | Days of poor mental health (last 30) |
| PhysHlth | Days of poor physical health (last 30) |
| DiffWalk | Difficulty walking or climbing stairs |
| Sex | Sex (0=Female, 1=Male) |
| Age | Age group (1=18–24 … 13=80+) |
| Education | Education level (1=None … 6=College graduate) |
| Income | Income level (1=<$10k … 8=>$75k) |

---

## 📁 Project Structure

```
Diabetes Risk Assessment/
├── prepare_data.py         # Step 1: Load & preprocess BRFSS dataset
├── train_models.py         # Step 2: Train all 3 models & generate charts
├── app.py                  # Step 3: Streamlit web app & dashboard
├── requirements.txt        # Python dependencies
├── data/
│   └── diabetes_binary_health_indicators_BRFSS2015.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
└── outputs/
    ├── model_comparison.png
    └── feature_importance.png
```

---

## ▶️ How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download the dataset
👉 https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

Download `diabetes_binary_health_indicators_BRFSS2015.csv` → place it in the `data/` folder.

### Step 3 — Prepare the data
```bash
py -3 prepare_data.py
```

### Step 4 — Train all 3 models
```bash
py -3 train_models.py
```

### Step 5 — Launch the web app
```bash
py -3 -m streamlit run app.py
```
Opens at **http://localhost:8501**

---

## 📊 App Features

- **Interactive input form** — sliders and dropdowns for all 21 health indicators
- **3 model predictions** — individual risk probability from each model
- **Ensemble decision** — majority vote = most reliable combined output
- **Risk factor breakdown** — highlights personal red flags vs protective factors
- **Model comparison chart** — Accuracy & AUC-ROC side by side
- **Feature importance chart** — which health factors matter most globally

---

## 🤖 Is This AI?

| Component | Type |
|---|---|
| Logistic Regression learns risk patterns from survey data | ✅ Machine Learning (AI) |
| Random Forest combines 200 decision trees | ✅ Ensemble AI |
| XGBoost uses gradient boosting optimisation | ✅ Advanced ML (AI) |
| Ensemble majority voting reduces prediction error | ✅ AI-based decision making |
| Feature importance explains model decisions | ✅ Explainable AI (XAI) |
| AUC-ROC evaluation measures real-world performance | ✅ Rigorous AI evaluation |

---

## 🛠️ Tech Stack

- **Python 3.12**
- **scikit-learn** — Logistic Regression, Random Forest
- **XGBoost** — Gradient Boosting classifier
- **Streamlit** — interactive web dashboard
- **Matplotlib** — comparison and feature importance charts
- **NumPy / Pandas** — data processing and balancing

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It is not a substitute for medical diagnosis. Always consult a qualified healthcare professional for medical advice.

---

## Internship Details

| Field | Detail |
|---|---|
| Intern ID | CITS6178 |
| Organisation | Codtech IT Solutions Private Limited |
| Domain | Artificial Intelligence & Machine Learning |
| Project | Diabetes Risk Assessment |

