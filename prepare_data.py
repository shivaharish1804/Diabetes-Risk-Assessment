"""
prepare_data.py
───────────────
Loads the BRFSS Diabetes dataset from Kaggle and prepares it for training.

Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
File to download: diabetes_binary_health_indicators_BRFSS2015.csv
Place it in the data/ folder before running.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CSV_FILE = os.path.join(DATA_DIR, "diabetes_binary_health_indicators_BRFSS2015.csv")

print("=" * 60)
print("  BRFSS Diabetes Dataset — Data Preparation")
print("=" * 60)

# ── Check file ────────────────────────────────────────────────
if not os.path.exists(CSV_FILE):
    print(f"\n❌ File not found: {CSV_FILE}")
    print("\nTo fix:")
    print("  1. Go to: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset")
    print("  2. Download: diabetes_binary_health_indicators_BRFSS2015.csv")
    print("  3. Create a 'data' folder in this project")
    print("  4. Move the CSV file into it")
    print("  5. Run this script again")
    exit(1)

# ── Load ──────────────────────────────────────────────────────
print(f"\n✅ Loading: {CSV_FILE}")
df = pd.read_csv(CSV_FILE)
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}")

# ── Class distribution ────────────────────────────────────────
target_col = "Diabetes_binary"
counts = df[target_col].value_counts()
print(f"\nClass Distribution:")
print(f"  No Diabetes (0): {counts[0]:,} ({counts[0]/len(df)*100:.1f}%)")
print(f"  Diabetes    (1): {counts[1]:,} ({counts[1]/len(df)*100:.1f}%)")

# ── Balance classes (undersample majority) ────────────────────
print("\nBalancing classes (undersample)...")
df_no  = df[df[target_col] == 0].sample(n=counts[1], random_state=42)
df_yes = df[df[target_col] == 1]
df_bal = pd.concat([df_no, df_yes]).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"  Balanced shape: {df_bal.shape}")

# ── Features & target ─────────────────────────────────────────
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker",
    "Stroke", "HeartDiseaseorAttack", "PhysActivity", "Fruits",
    "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk",
    "Sex", "Age", "Education", "Income"
]

X = df_bal[FEATURES].values
y = df_bal[target_col].values

# ── Train/test split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nSplit: Train={len(X_train):,} | Test={len(X_test):,}")

# ── Scale features ────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Save prepared data ────────────────────────────────────────
with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f, protocol=4)

np.save(f"{OUTPUT_DIR}/X_train.npy", X_train_scaled)
np.save(f"{OUTPUT_DIR}/X_test.npy",  X_test_scaled)
np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
np.save(f"{OUTPUT_DIR}/y_test.npy",  y_test)

# Save feature names
with open(f"{MODEL_DIR}/feature_names.pkl", "wb") as f:
    pickle.dump(FEATURES, f, protocol=4)

print(f"\n✅ Scaler saved    → {MODEL_DIR}/scaler.pkl")
print(f"✅ Train/test data → {OUTPUT_DIR}/")
print(f"✅ Feature names   → {MODEL_DIR}/feature_names.pkl")
print(f"\nFeatures used: {len(FEATURES)}")
print("  " + ", ".join(FEATURES))
print("\n✅ Data preparation complete! Now run: py -3 train_models.py")
