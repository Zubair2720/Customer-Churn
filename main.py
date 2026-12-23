from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Model main.py wale folder se load hoga
model = joblib.load(Path(__file__).parent / "customer-churn.pkl")

app = FastAPI(title="Customer Churn Prediction API")

# Frontend (HTML/JS) se request allow karne ke liye (sirf development)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

YesNo = Literal["Yes", "No"]
NetService = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    SeniorCitizen: Literal[0, 1]
    tenure: int = Field(ge=0, description="Months")
    MonthlyCharges: float = Field(ge=0)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    gender: Literal["Male", "Female"]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: NetService
    OnlineBackup: NetService
    DeviceProtection: NetService
    TechSupport: NetService
    StreamingTV: NetService
    StreamingMovies: NetService
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]

    model_config = {
        "json_schema_extra": {
            "example": {
                "SeniorCitizen": 0, "tenure": 2, "MonthlyCharges": 70.7,
                "Contract": "Month-to-month", "gender": "Female",
                "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "No", "StreamingMovies": "No",
                "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
            }
        }
    }


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])
    prediction = str(model.predict(data)[0])
    churn_index = list(model.classes_).index("Yes")
    probability = float(model.predict_proba(data)[0][churn_index])
    return {"churn": prediction, "churn_probability": round(probability, 4)}