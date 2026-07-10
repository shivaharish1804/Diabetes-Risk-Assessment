"""
train_models.py
───────────────
Trains 3 models on the BRFSS Diabetes dataset and compares them:
  1. Logistic Regression
  2. Random Forest
  3. XGBoost

Run AFTER prepare_data.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from xgboost import XGBClassifier

OUTPUT_DIR = "outputs"
MODEL_DIR  = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  Diabetes Risk Assessment — Model Training")
print("=" * 60)

# ── Load prepared data ────────────────────────────────────────
try:
    X_train = np.load(f"{OUTPUT_DIR}/X_train.npy")
    X_test  = np.load(f"{OUTPUT_DIR}/X_test.npy")
    y_train = np.load(f"{OUTPUT_DIR}/y_train.npy")
    y_test  = np.load(f"{OUTPUT_DIR}/y_test.npy")
    with open(f"{MODEL_DIR}/feature_names.pkl", "rb") as f:
        FEATURES = pickle.load(f)
except FileNotFoundError:
    print("❌ Prepared data not found. Run prepare_data.py first!")
    exit(1)

print(f"\nData loaded: Train={len(X_train):,} | Test={len(X_test):,}")
print(f"Features: {len(FEATURES)}")

results = {}

# ══════════════════════════════════════════════════════════════
# 1. LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("1️⃣  Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
lr.fit(X_train, y_train)
lr_pred  = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]
lr_acc   = accuracy_score(y_test, lr_pred)
lr_auc   = roc_auc_score(y_test, lr_proba)
results["Logistic Regression"] = {"model": lr, "pred": lr_pred, "proba": lr_proba, "acc": lr_acc, "auc": lr_auc}
print(f"   Accuracy: {lr_acc*100:.2f}%  |  AUC: {lr_auc:.4f}")
print(classification_report(y_test, lr_pred, target_names=["No Diabetes", "Diabetes"]))

with open(f"{MODEL_DIR}/logistic_regression.pkl", "wb") as f:
    pickle.dump(lr, f, protocol=4)
print(f"   ✅ Saved → {MODEL_DIR}/logistic_regression.pkl")

# ══════════════════════════════════════════════════════════════
# 2. RANDOM FOREST
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("2️⃣  Training Random Forest (200 trees)...")
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, verbose=1)
rf.fit(X_train, y_train)
rf_pred  = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]
rf_acc   = accuracy_score(y_test, rf_pred)
rf_auc   = roc_auc_score(y_test, rf_proba)
results["Random Forest"] = {"model": rf, "pred": rf_pred, "proba": rf_proba, "acc": rf_acc, "auc": rf_auc}
print(f"\n   Accuracy: {rf_acc*100:.2f}%  |  AUC: {rf_auc:.4f}")
print(classification_report(y_test, rf_pred, target_names=["No Diabetes", "Diabetes"]))

with open(f"{MODEL_DIR}/random_forest.pkl", "wb") as f:
    pickle.dump(rf, f, protocol=4)
print(f"   ✅ Saved → {MODEL_DIR}/random_forest.pkl")

# ══════════════════════════════════════════════════════════════
# 3. XGBOOST
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("3️⃣  Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    use_label_encoder=False, eval_metric="logloss",
    random_state=42, n_jobs=-1, verbosity=1
)
xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)
xgb_pred  = xgb.predict(X_test)
xgb_proba = xgb.predict_proba(X_test)[:, 1]
xgb_acc   = accuracy_score(y_test, xgb_pred)
xgb_auc   = roc_auc_score(y_test, xgb_proba)
results["XGBoost"] = {"model": xgb, "pred": xgb_pred, "proba": xgb_proba, "acc": xgb_acc, "auc": xgb_auc}
print(f"\n   Accuracy: {xgb_acc*100:.2f}%  |  AUC: {xgb_auc:.4f}")
print(classification_report(y_test, xgb_pred, target_names=["No Diabetes", "Diabetes"]))

with open(f"{MODEL_DIR}/xgboost.pkl", "wb") as f:
    pickle.dump(xgb, f, protocol=4)
print(f"   ✅ Saved → {MODEL_DIR}/xgboost.pkl")

# ══════════════════════════════════════════════════════════════
# COMPARISON CHARTS
# ══════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("📊 Generating comparison charts...")

COLORS = {"Logistic Regression": "#4C72B0", "Random Forest": "#55A868", "XGBoost": "#C44E52"}
names  = list(results.keys())
accs   = [results[n]["acc"] * 100 for n in names]
aucs   = [results[n]["auc"] for n in names]
colors = [COLORS[n] for n in names]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Diabetes Risk Assessment — Model Comparison", fontsize=16, fontweight="bold")

# Chart 1: Accuracy
bars = axes[0].bar(names, accs, color=colors, edgecolor="white", linewidth=1.5)
axes[0].set_title("Accuracy (%)", fontweight="bold")
axes[0].set_ylim(60, 100)
axes[0].set_ylabel("Accuracy (%)")
for bar, val in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}%", ha="center", va="bottom", fontweight="bold")
axes[0].tick_params(axis="x", rotation=15)

# Chart 2: AUC-ROC
bars2 = axes[1].bar(names, aucs, color=colors, edgecolor="white", linewidth=1.5)
axes[1].set_title("AUC-ROC Score", fontweight="bold")
axes[1].set_ylim(0.5, 1.0)
axes[1].set_ylabel("AUC Score")
for bar, val in zip(bars2, aucs):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontweight="bold")
axes[1].tick_params(axis="x", rotation=15)

# Chart 3: ROC Curves
for name, color in COLORS.items():
    fpr, tpr, _ = roc_curve(y_test, results[name]["proba"])
    axes[2].plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={results[name]['auc']:.3f})")
axes[2].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
axes[2].set_title("ROC Curves", fontweight="bold")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/model_comparison.png", dpi=150, bbox_inches="tight")
print(f"   ✅ Saved → {OUTPUT_DIR}/model_comparison.png")

# Feature importance (Random Forest)
fi = rf.feature_importances_
fi_sorted = sorted(zip(FEATURES, fi), key=lambda x: x[1], reverse=True)
feat_names, feat_vals = zip(*fi_sorted)

fig2, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(feat_names[::-1], feat_vals[::-1], color="#55A868", edgecolor="white")
ax.set_title("Feature Importance — Random Forest", fontweight="bold", fontsize=13)
ax.set_xlabel("Importance Score")
for bar, val in zip(bars, feat_vals[::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
print(f"   ✅ Saved → {OUTPUT_DIR}/feature_importance.png")

# ── Final Summary ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)
best = max(results, key=lambda n: results[n]["auc"])
for name in names:
    tag = " ← BEST" if name == best else ""
    print(f"  {name:25s}  Acc={results[name]['acc']*100:.1f}%  AUC={results[name]['auc']:.4f}{tag}")

print(f"\n✅ All models saved in {MODEL_DIR}/")
print(f"✅ Charts saved in {OUTPUT_DIR}/")
print("\nNow run: py -3 -m streamlit run app.py")
