import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ====================================================
# Create Output Folder
# ====================================================

os.makedirs("outputs/plots", exist_ok=True)

# ====================================================
# Load Model
# ====================================================

print("=" * 60)
print("Loading Model...")
print("=" * 60)

model = joblib.load("models/employee_attrition_model.pkl")

X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

# Convert target labels to numeric if needed
if y_test.dtype == object:
    y_test = y_test.map({"Yes": 1, "No": 0})

# ====================================================
# Prediction
# ====================================================

print("\nMaking Predictions...\n")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# ====================================================
# Evaluation Metrics
# ====================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc:.4f}")

# ====================================================
# Classification Report
# ====================================================

print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_test, y_pred))

# ====================================================
# Confusion Matrix
# ====================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("outputs/plots/confusion_matrix.png")

plt.show()

# ====================================================
# ROC Curve
# ====================================================

RocCurveDisplay.from_predictions(
    y_test,
    y_prob
)

plt.title("ROC Curve")

plt.savefig("outputs/plots/roc_curve.png")

plt.show()

# ====================================================
# Feature Importance
# ====================================================

print("\n")
print("=" * 60)
print("TOP IMPORTANT FEATURES")
print("=" * 60)

preprocessor = joblib.load("models/preprocessor.pkl")

feature_names = preprocessor.get_feature_names_out()

importance = model.feature_importances_

feature_df = pd.DataFrame({

    "Feature": feature_names,
    "Importance": importance

})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

print(feature_df.head(20))

feature_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# ====================================================
# Plot Feature Importance
# ====================================================

top20 = feature_df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"],
    top20["Importance"]
)

plt.gca().invert_yaxis()

plt.title("Top 20 Important Features")

plt.xlabel("Importance")

plt.tight_layout()

plt.savefig("outputs/plots/feature_importance.png")

plt.show()

print("\n")
print("=" * 60)
print("Evaluation Completed Successfully!")
print("=" * 60)

print("\nSaved Files:")

print("✔ confusion_matrix.png")
print("✔ roc_curve.png")
print("✔ feature_importance.png")
print("✔ feature_importance.csv")