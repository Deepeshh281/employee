from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.sql import func

from database import Base


class Prediction(Base):

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    # Employee Information

    Age = Column(Integer)

    Department = Column(String(100))

    Gender = Column(String(50))

    JobRole = Column(String(100))

    MonthlyIncome = Column(Float)

    YearsAtCompany = Column(Integer)

    OverTime = Column(String(20))

    BusinessTravel = Column(String(100))

    Education = Column(Integer)

    MaritalStatus = Column(String(50))

    JobLevel = Column(Integer)

    WorkLifeBalance = Column(Integer)

    JobSatisfaction = Column(Integer)

    EnvironmentSatisfaction = Column(Integer)

    # Prediction

    prediction = Column(String(100))

    stay_probability = Column(Float)

    leave_probability = Column(Float)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )