import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/employee_clean.csv")

# ---------------------------------------
# Feature Engineering
# ---------------------------------------

# Years since last promotion gap
df["PromotionGap"] = (
    df["YearsAtCompany"] -
    df["YearsSinceLastPromotion"]
)

# Experience level
def experience_level(years):
    if years < 3:
        return "Junior"
    elif years < 8:
        return "Mid"
    elif years < 15:
        return "Senior"
    else:
        return "Expert"

df["ExperienceLevel"] = df["TotalWorkingYears"].apply(experience_level)

# Income Category
def income_category(income):
    if income < 5000:
        return "Low"
    elif income < 10000:
        return "Medium"
    else:
        return "High"

df["IncomeCategory"] = df["MonthlyIncome"].apply(income_category)

# Save feature engineered dataset
df.to_csv("dataset/employee_features.csv", index=False)

print("Feature Engineering Completed Successfully!")
print(df.head())