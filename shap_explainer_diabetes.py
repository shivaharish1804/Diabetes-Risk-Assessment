"""
shap_explainer.py
─────────────────
Adds SHAP explainability to the Diabetes Risk Assessment models.
Run AFTER train_models.py

Generates:
  - outputs/shap_summary.png         (global top features)
  - outputs/shap_beeswarm.png        (beeswarm — direction of impact)
  - outputs/shap_waterfall_sample.png (single patient explanation)
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import os

OUTPUT_DIR = "outputs"
MODEL_DIR  = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  Diabetes Risk Assessment — SHAP Explainability")
print("=" * 60)

# ── Load models & data ────────────────────────────────────────
print("\nLoading models and data...")
with open(f"{MODEL_DIR}/random_forest.pkl", "rb") as f:
    rf = pickle.load(f)
with open(f"{MODEL_DIR}/xgboost.pkl", "rb") as f:
    xgb = pickle.load(f)
with open(f"{MODEL_DIR}/feature_names.pkl", "rb") as f:
    FEATURES = pickle.load(f)

X_test  = np.load(f"{OUTPUT_DIR}/X_test.npy")
y_test  = np.load(f"{OUTPUT_DIR}/y_test.npy")

# Use 500 samples for speed
idx      = np.random.choice(len(X_test), size=min(500, len(X_test)), replace=False)
X_sample = X_test[idx]
y_sample = y_test[idx]
print(f"Sample: {len(X_sample)} patients for SHAP analysis")

# ══════════════════════════════════════════════════════════════
# RANDOM FOREST SHAP
# ══════════════════════════════════════════════════════════════
print("\n📊 Calculating SHAP values for Random Forest...")
rf_explainer   = shap.TreeExplainer(rf)
rf_shap_values = rf_explainer.shap_values(X_sample)
# For binary classification, class 1 = Diabetes
rf_shap = rf_shap_values[1] if isinstance(rf_shap_values, list) else rf_shap_values

# Summary bar plot
fig, ax = plt.subplots(figsize=(10, 7))
mean_shap = np.abs(rf_shap).mean(axis=0)
sorted_idx = np.argsort(mean_shap)[::-1]
feat_sorted = [FEATURES[i] for i in sorted_idx]
val_sorted  = mean_shap[sorted_idx]

bars = ax.barh(feat_sorted[::-1], val_sorted[::-1], color="#e74c3c", edgecolor="white")
ax.set_title("SHAP — Feature Impact on Diabetes Risk\n(Random Forest)", fontweight="bold", fontsize=13)
ax.set_xlabel("Mean |SHAP Value| (average impact on prediction)")
for bar, val in zip(bars, val_sorted[::-1]):
    ax.text(bar.get_width()+0.0005, bar.get_y()+bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_summary_rf.png", dpi=150, bbox_inches="tight")
print(f"✅ Saved → {OUTPUT_DIR}/shap_summary_rf.png")

# ══════════════════════════════════════════════════════════════
# XGBOOST SHAP
# ══════════════════════════════════════════════════════════════
print("\n📊 Calculating SHAP values for XGBoost...")
xgb_explainer   = shap.TreeExplainer(xgb)
xgb_shap_values = xgb_explainer.shap_values(X_sample)

fig2, ax2 = plt.subplots(figsize=(10, 7))
mean_shap_xgb  = np.abs(xgb_shap_values).mean(axis=0)
sorted_idx_xgb = np.argsort(mean_shap_xgb)[::-1]
feat_xgb = [FEATURES[i] for i in sorted_idx_xgb]
val_xgb  = mean_shap_xgb[sorted_idx_xgb]

bars2 = ax2.barh(feat_xgb[::-1], val_xgb[::-1], color="#e67e22", edgecolor="white")
ax2.set_title("SHAP — Feature Impact on Diabetes Risk\n(XGBoost)", fontweight="bold", fontsize=13)
ax2.set_xlabel("Mean |SHAP Value| (average impact on prediction)")
for bar, val in zip(bars2, val_xgb[::-1]):
    ax2.text(bar.get_width()+0.0005, bar.get_y()+bar.get_height()/2,
             f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_summary_xgb.png", dpi=150, bbox_inches="tight")
print(f"✅ Saved → {OUTPUT_DIR}/shap_summary_xgb.png")

# ══════════════════════════════════════════════════════════════
# SINGLE PATIENT WATERFALL (XGBoost)
# ══════════════════════════════════════════════════════════════
print("\n📊 Generating single patient explanation (waterfall)...")
# Find a high-risk patient
high_risk_idx = np.where(y_sample == 1)[0]
if len(high_risk_idx) > 0:
    patient_idx = high_risk_idx[0]
    patient_shap = xgb_shap_values[patient_idx]
    patient_feat = X_sample[patient_idx]

    fig3, ax3 = plt.subplots(figsize=(10, 7))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in patient_shap]
    bars3  = ax3.barh(FEATURES, patient_shap, color=colors, edgecolor="white")
    ax3.axvline(0, color="black", linewidth=0.8)
    ax3.set_title("SHAP — Why This Patient Is High Risk\n(XGBoost — Single Patient Explanation)",
                  fontweight="bold", fontsize=12)
    ax3.set_xlabel("SHAP Value (red = increases risk, green = reduces risk)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/shap_waterfall_sample.png", dpi=150, bbox_inches="tight")
    print(f"✅ Saved → {OUTPUT_DIR}/shap_waterfall_sample.png")

# ── Final summary ─────────────────────────────────────────────
print("\n🔑 Top 5 Diabetes Risk Factors (SHAP — XGBoost):")
for i, (name, val) in enumerate(zip(feat_xgb[:5], val_xgb[:5])):
    print(f"  {i+1}. {name:30s}  SHAP={val:.4f}")

print("\n✅ SHAP analysis complete! Charts saved to outputs/")
print("Add these images to your Streamlit app for full explainability.")