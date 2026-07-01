import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# Create Output Folder
# ==========================================================

os.makedirs("outputs/shap", exist_ok=True)

print("=" * 70)
print("Employee Attrition SHAP Explainability")
print("=" * 70)

# ==========================================================
# Load Model
# ==========================================================

if os.path.exists("models/final_xgboost_model.pkl"):
    model = joblib.load("models/final_xgboost_model.pkl")
    print("Loaded : final_xgboost_model.pkl")
else:
    model = joblib.load("models/employee_attrition_model.pkl")
    print("Loaded : employee_attrition_model.pkl")

print(type(model))

# ==========================================================
# Load Test Data
# ==========================================================

X_test = joblib.load("models/X_test.pkl")

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()

print("\nTest Shape :", X_test.shape)

# ==========================================================
# Load Feature Names
# ==========================================================

if os.path.exists("models/feature_names.pkl"):
    feature_names = joblib.load("models/feature_names.pkl")
else:
    preprocessor = joblib.load("models/preprocessor.pkl")
    feature_names = preprocessor.get_feature_names_out()

print("Number of Features :", len(feature_names))

# ==========================================================
# Create DataFrame
# ==========================================================

X_test_df = pd.DataFrame(X_test, columns=feature_names)

# ==========================================================
# Create SHAP Explainer
# ==========================================================

print("\nCreating SHAP Explainer...")

explainer = shap.Explainer(model, X_test_df)

print("Done!")

# ==========================================================
# Calculate SHAP Values
# ==========================================================

print("\nCalculating SHAP Values...")

shap_values = explainer(X_test_df)

print("Done!")

# ==========================================================
# Summary Plot (Beeswarm)
# ==========================================================

print("\nGenerating Summary Plot...")

plt.figure(figsize=(12, 8))

shap.plots.beeswarm(
    shap_values,
    max_display=20,
    show=False
)

plt.savefig(
    "outputs/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# Bar Plot
# ==========================================================

print("Generating Bar Plot...")

plt.figure(figsize=(10, 8))

shap.plots.bar(
    shap_values,
    max_display=20,
    show=False
)

plt.savefig(
    "outputs/shap/shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# Waterfall Plot
# ==========================================================

print("Generating Waterfall Plot...")

plt.figure(figsize=(10, 8))

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.savefig(
    "outputs/shap/waterfall_employee0.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# Feature Importance
# ==========================================================

importance = np.abs(shap_values.values).mean(axis=0)

importance_df = pd.DataFrame({

    "Feature": feature_names,
    "SHAP Importance": importance

})

importance_df = importance_df.sort_values(
    by="SHAP Importance",
    ascending=False
)

print("\nTop 20 Important Features\n")

print(importance_df.head(20))

importance_df.to_csv(
    "outputs/shap/shap_feature_importance.csv",
    index=False
)

# ==========================================================
# Prediction Example
# ==========================================================

prediction = model.predict(X_test)

probability = model.predict_proba(X_test)

print("\n")
print("=" * 70)
print("Prediction Example")
print("=" * 70)

print("Employee Index :", 0)

print(
    "Prediction :",
    "Leave" if prediction[0] == 1 else "Stay"
)

print(
    "Stay Probability : {:.2f}%".format(
        probability[0][0] * 100
    )
)

print(
    "Leave Probability : {:.2f}%".format(
        probability[0][1] * 100
    )
)

# ==========================================================
# Save Prediction CSV
# ==========================================================

prediction_df = pd.DataFrame({

    "Prediction": prediction,

    "Stay Probability": probability[:, 0],

    "Leave Probability": probability[:, 1]

})

prediction_df.to_csv(
    "outputs/shap/predictions.csv",
    index=False
)

# ==========================================================
# Finished
# ==========================================================

print("\n")
print("=" * 70)
print("SHAP Explainability Completed Successfully!")
print("=" * 70)

print("\nGenerated Files")

print("✓ outputs/shap/shap_summary.png")
print("✓ outputs/shap/shap_bar.png")
print("✓ outputs/shap/waterfall_employee0.png")
print("✓ outputs/shap/shap_feature_importance.csv")
print("✓ outputs/shap/predictions.csv")