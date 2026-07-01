# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt

# # Load Dataset
# df = pd.read_csv("dataset/employee_attrition.csv")

# print("=" * 50)
# print("First 5 Rows")
# print(df.head())

# print("=" * 50)
# print("Last 5 Rows")
# print(df.tail())

# print("=" * 50)
# print("Shape")
# print(df.shape)

# print("=" * 50)
# print("Columns")
# print(df.columns)

# print("=" * 50)
# print("Dataset Info")
# print(df.info())

# print("=" * 50)
# print("Missing Values")
# print(df.isnull().sum())

# print("=" * 50)
# print("Total Missing Values")
# print(df.isnull().sum().sum())

# print("=" * 50)
# print("Duplicate Rows")
# print(df.duplicated().sum())

# print("=" * 50)
# print("Data Types")
# print(df.dtypes)

# print("=" * 50)
# print("Numerical Statistics")
# print(df.describe())

# print("=" * 50)
# print("Categorical Statistics")
# print(df.describe(include="object"))

# print("=" * 50)
# print("Unique Values")
# print(df.nunique())

# print("=" * 50)
# print("Attrition Count")
# print(df["Attrition"].value_counts())

# df.to_csv("dataset/employee_clean.csv", index=False)

# print("\nClean dataset saved successfully!")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================
# Create output directories
# ==========================

os.makedirs("outputs/plots", exist_ok=True)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("dataset/employee_clean.csv")

print("=" * 60)
print("EMPLOYEE ATTRITION DATASET")
print("=" * 60)

# ==========================
# Basic Information
# ==========================

print("\nShape of Dataset")
print(df.shape)

print("\nColumn Names")
print(df.columns.tolist())

print("\nDataset Information")
print(df.info())

print("\nData Types")
print(df.dtypes)

print("\nFirst Five Rows")
print(df.head())

print("\nLast Five Rows")
print(df.tail())

# ==========================
# Missing Values
# ==========================

print("\nMissing Values")
print(df.isnull().sum())

print("\nTotal Missing Values")
print(df.isnull().sum().sum())

# ==========================
# Duplicate Values
# ==========================

print("\nDuplicate Rows")
print(df.duplicated().sum())

# ==========================
# Statistics
# ==========================

print("\nNumerical Statistics")
print(df.describe())

print("\nCategorical Statistics")
print(df.describe(include='object'))

# Save Statistics

df.describe(include='all').to_csv("outputs/eda_summary.csv")

# ==========================
# Unique Values
# ==========================

print("\nUnique Values")

for column in df.columns:
    print(f"{column} : {df[column].nunique()}")

# ==========================================================
# Visualization 1 : Attrition Count
# ==========================================================

plt.figure(figsize=(6,4))

df["Attrition"].value_counts().plot(kind="bar")

plt.title("Employee Attrition")

plt.xlabel("Attrition")

plt.ylabel("Employees")

plt.tight_layout()

plt.savefig("outputs/plots/attrition_distribution.png")

plt.show()

# ==========================================================
# Visualization 2 : Gender Distribution
# ==========================================================

plt.figure(figsize=(6,4))

df["Gender"].value_counts().plot(kind="bar")

plt.title("Gender Distribution")

plt.tight_layout()

plt.savefig("outputs/plots/gender_distribution.png")

plt.show()

# ==========================================================
# Visualization 3 : Department Distribution
# ==========================================================

plt.figure(figsize=(8,5))

df["Department"].value_counts().plot(kind="bar")

plt.title("Department Distribution")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig("outputs/plots/department_distribution.png")

plt.show()

# ==========================================================
# Visualization 4 : Job Role
# ==========================================================

plt.figure(figsize=(10,5))

df["JobRole"].value_counts().plot(kind="bar")

plt.title("Job Role")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("outputs/plots/job_role_distribution.png")

plt.show()

# ==========================================================
# Visualization 5 : Overtime
# ==========================================================

plt.figure(figsize=(6,4))

df["OverTime"].value_counts().plot(kind="bar")

plt.title("OverTime")

plt.tight_layout()

plt.savefig("outputs/plots/overtime_distribution.png")

plt.show()

# ==========================================================
# Visualization 6 : Age Histogram
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df["Age"], bins=20)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Employees")

plt.tight_layout()

plt.savefig("outputs/plots/age_distribution.png")

plt.show()

# ==========================================================
# Visualization 7 : Monthly Income
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df["MonthlyIncome"], bins=20)

plt.title("Monthly Income Distribution")

plt.xlabel("Monthly Income")

plt.tight_layout()

plt.savefig("outputs/plots/monthly_income.png")

plt.show()

# ==========================================================
# Visualization 8 : Distance From Home
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df["DistanceFromHome"], bins=20)

plt.title("Distance From Home")

plt.tight_layout()

plt.savefig("outputs/plots/distance_from_home.png")

plt.show()

# ==========================================================
# Visualization 9 : Years At Company
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df["YearsAtCompany"], bins=20)

plt.title("Years At Company")

plt.tight_layout()

plt.savefig("outputs/plots/years_at_company.png")

plt.show()

# ==========================================================
# Visualization 10 : Job Satisfaction
# ==========================================================

plt.figure(figsize=(6,4))

df["JobSatisfaction"].value_counts().sort_index().plot(kind="bar")

plt.title("Job Satisfaction")

plt.tight_layout()

plt.savefig("outputs/plots/job_satisfaction.png")

plt.show()

# ==========================================================
# Visualization 11 : Environment Satisfaction
# ==========================================================

plt.figure(figsize=(6,4))

df["EnvironmentSatisfaction"].value_counts().sort_index().plot(kind="bar")

plt.title("Environment Satisfaction")

plt.tight_layout()

plt.savefig("outputs/plots/environment_satisfaction.png")

plt.show()

# ==========================================================
# Correlation Heatmap
# ==========================================================

numeric_df = df.select_dtypes(include=["int64","float64"])

corr = numeric_df.corr()

plt.figure(figsize=(14,10))

plt.imshow(corr,
           cmap="coolwarm",
           aspect="auto")

plt.colorbar()

plt.xticks(range(len(corr.columns)),
           corr.columns,
           rotation=90)

plt.yticks(range(len(corr.columns)),
           corr.columns)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("outputs/plots/correlation_heatmap.png")

plt.show()

# ==========================================================
# Dataset Insights
# ==========================================================

print("\nAverage Age")

print(df["Age"].mean())

print("\nAverage Monthly Income")

print(df["MonthlyIncome"].mean())

print("\nHighest Salary")

print(df["MonthlyIncome"].max())

print("\nLowest Salary")

print(df["MonthlyIncome"].min())

print("\nAverage Total Working Years")

print(df["TotalWorkingYears"].mean())

print("\nAttrition Percentage")

print(df["Attrition"].value_counts(normalize=True) * 100)

print("\nGender Count")

print(df["Gender"].value_counts())

print("\nDepartment Count")

print(df["Department"].value_counts())

print("\nJob Role Count")

print(df["JobRole"].value_counts())

print("\nEDA Completed Successfully!")

print("\nPlots saved inside outputs/plots/")