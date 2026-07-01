from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from schemas import Employee
from predictor import predict_employee
from database import SessionLocal
from db_models import Prediction



from fastapi import UploadFile, File
from fastapi.responses import FileResponse

import pandas as pd
import os



# Import History Router

DOWNLOAD_FOLDER = "downloads"

os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)

# =====================================================
# FastAPI App
# =====================================================

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="AI Powered Employee Attrition Prediction System",
    version="1.0.0",
)


# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# Routers
# =====================================================




# =====================================================
# Home
# =====================================================

@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Employee Attrition Prediction System 🚀"
    }


# =====================================================
# Health Check
# =====================================================

@app.get("/health")
def health():
    return {
        "status": "Healthy"
    }


# =====================================================
# Prediction
# =====================================================

from database import SessionLocal
from db_models import Prediction

@app.post("/predict")
def predict(employee: Employee):

    result = predict_employee(employee.dict())

    db = SessionLocal()

    row = Prediction(

        Age=employee.Age,

        Department=employee.Department,

        Gender=employee.Gender,

        JobRole=employee.JobRole,

        MonthlyIncome=employee.MonthlyIncome,

        YearsAtCompany=employee.YearsAtCompany,

        OverTime=employee.OverTime,

        BusinessTravel=employee.BusinessTravel,

        Education=employee.Education,

        MaritalStatus=employee.MaritalStatus,

        JobLevel=employee.JobLevel,

        WorkLifeBalance=employee.WorkLifeBalance,

        JobSatisfaction=employee.JobSatisfaction,

        EnvironmentSatisfaction=employee.EnvironmentSatisfaction,

        prediction=result["prediction"],

        stay_probability=result["stay_probability"],

        leave_probability=result["leave_probability"]

    )

    db.add(row)

    db.commit()

    db.close()

    return result







