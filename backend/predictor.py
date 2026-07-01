
import os
import joblib
import pandas as pd

# ==========================================
# Project Root
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "final_xgboost_model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "preprocessor.pkl")

print("Project Root :", BASE_DIR)
print("Model Path   :", MODEL_PATH)
print("Preprocessor :", PREPROCESSOR_PATH)

# ==========================================
# Load Model
# ==========================================

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

print("✅ Model Loaded Successfully!")

# ==========================================
# Prediction Function
# ==========================================

def predict_employee(employee):

    # ======================================
    # Default values for hidden features
    # ======================================

    defaults = {

        "BusinessTravel": "Travel_Rarely",
        "DailyRate": 800,
        "DistanceFromHome": 5,
        "Education": 3,
        "EducationField": "Life Sciences",
        "Gender": "Male",
        "HourlyRate": 60,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "MaritalStatus": "Single",
        "MonthlyRate": 15000,
        "NumCompaniesWorked": 2,
        "PercentSalaryHike": 15,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 3,
        "StockOptionLevel": 1,
        "TrainingTimesLastYear": 3,
        "YearsInCurrentRole": 3,
        "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 3
    }

    # Merge defaults with user inputs
    employee = {**defaults, **employee}

    # ======================================
    # Convert to DataFrame
    # ======================================

    df = pd.DataFrame([employee])

    # ======================================
    # Feature Engineering
    # ======================================

    # Experience Level

    years = df.loc[0, "TotalWorkingYears"]

    if years <= 5:
        df["ExperienceLevel"] = "Junior"

    elif years <= 10:
        df["ExperienceLevel"] = "Mid"

    else:
        df["ExperienceLevel"] = "Senior"

    # Income Category

    income = df.loc[0, "MonthlyIncome"]

    if income < 5000:
        df["IncomeCategory"] = "Low"

    elif income < 10000:
        df["IncomeCategory"] = "Medium"

    else:
        df["IncomeCategory"] = "High"

    # Promotion Gap

    df["PromotionGap"] = (
        df["YearsAtCompany"] -
        df["YearsSinceLastPromotion"]
    )

    # ======================================
    # Preprocess
    # ======================================

    processed = preprocessor.transform(df)

    # ======================================
    # Prediction
    # ======================================

    prediction = model.predict(processed)[0]

    probability = model.predict_proba(processed)[0]

    return {

        "prediction":
            "Employee Will Leave"
            if prediction == 1
            else
            "Employee Will Stay",

        "stay_probability":
            round(float(probability[0]) * 100, 2),

        "leave_probability":
            round(float(probability[1]) * 100, 2)

    }

