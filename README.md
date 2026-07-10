# 🩺 Diabetes Risk Assessment — ML Project

**Codtech IT Solutions — AI/ML Internship Project**

Predicts diabetes risk from health indicators using **3 machine learning models** trained on the real **BRFSS 2015 dataset** from Kaggle, with a Streamlit web app for live risk assessment.

---

## 🎯 Project Overview

| Item | Detail |
|---|---|
| **Models** | Logistic Regression, Random Forest (200 trees), XGBoost (200 trees) |
| **Dataset** | BRFSS 2015 — Behavioral Risk Factor Surveillance System |
| **Features** | 21 health indicators (BP, BMI, cholesterol, lifestyle, demographics) |
| **Output** | Risk probability (%) + ensemble decision + individual model scores |
| **Interface** | Streamlit web app with interactive input form |

---

## 🤖 Models Used

| Model | Type | Strength |
|---|---|---|
| Logistic Regression | Classical ML | Interpretable, fast baseline |
| Random Forest | Ensemble ML | Feature importance, robust |
| XGBoost | Gradient Boosting | Highest accuracy potential |
| **Ensemble** | Majority Vote | Combined decision (most reliable) |

---

## 📁 Project Structure

```
Diabetes Risk Assessment/
├── prepare_data.py       # Step 1: Load & preprocess BRFSS dataset
├── train_models.py       # Step 2: Train all 3 models & generate charts
├── app.py                # Step 3: Streamlit web app
├── requirements.txt      # Python dependencies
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
Go to Kaggle:
👉 https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

Download: `diabetes_binary_health_indicators_BRFSS2015.csv`

Create a `data/` folder and place the CSV inside it.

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

## 🏥 Health Features Used (21 indicators)

| Feature | Description |
|---|---|
| HighBP | High blood pressure (0/1) |
| HighChol | High cholesterol (0/1) |
| BMI | Body Mass Index |
| Smoker | Smoked 100+ cigarettes in lifetime |
| Stroke | Ever had a stroke |
| HeartDiseaseorAttack | Coronary heart disease or MI |
| PhysActivity | Physical activity in last 30 days |
| Fruits | Consumes fruit daily |
| Veggies | Consumes vegetables daily |
| HvyAlcoholConsump | Heavy alcohol consumption |
| GenHlth | General health rating (1–5) |
| MentHlth | Days of poor mental health |
| PhysHlth | Days of poor physical health |
| DiffWalk | Difficulty walking |
| Sex | Sex (0=Female, 1=Male) |
| Age | Age group (1–13) |
| Education | Education level (1–6) |
| Income | Income level (1–8) |

---

## 📊 App Features

- **Interactive input form** — sliders and dropdowns for all 21 features
- **3 model predictions** — individual probability scores
- **Ensemble decision** — majority vote of all 3 models
- **Risk factor breakdown** — highlights your personal risk/protective factors
- **Model comparison chart** — accuracy & AUC-ROC side by side
- **Feature importance chart** — which factors matter most

---

## 🤖 Is This AI?

| Component | Type |
|---|---|
| Logistic Regression learns risk patterns from health data | ✅ Machine Learning (AI) |
| Random Forest combines 200 decision trees | ✅ Ensemble AI |
| XGBoost uses gradient boosting optimization | ✅ Advanced ML (AI) |
| Ensemble voting reduces prediction error | ✅ AI-based decision making |
| Feature importance explains model decisions | ✅ Explainable AI (XAI) |
| AUC-ROC evaluation measures real-world performance | ✅ Rigorous AI evaluation |

---

## 🛠️ Tech Stack

- **Python 3.12**
- **scikit-learn** — Logistic Regression, Random Forest
- **XGBoost** — Gradient Boosting classifier
- **Streamlit** — web interface
- **Matplotlib** — comparison charts
- **NumPy / Pandas** — data processing

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It is not a medical diagnosis. Always consult a qualified healthcare professional for medical advice.

---

## 👨‍💻 Author

**Shiva Harish**
AI/ML Intern — Codtech IT Solutions
