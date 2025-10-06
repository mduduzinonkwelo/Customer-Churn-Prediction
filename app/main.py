from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model & scaler
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Create the FastAPI app
app = FastAPI(title="Churn Prediction API")

# Define the data structure expected from client
class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    gender_Male: int
    Partner_Yes: int
    Dependents_Yes: int
    PhoneService_Yes: int
    InternetService_Fiber_optic: int
    Contract_One_year: int
    Contract_Two_year: int
    PaymentMethod_Electronic_check: int

# API endpoint
@app.post("/predict")
def predict_churn(data: CustomerData):
    input_data = np.array([[
        data.tenure, data.MonthlyCharges, data.TotalCharges,
        data.gender_Male, data.Partner_Yes, data.Dependents_Yes,
        data.PhoneService_Yes, data.InternetService_Fiber_optic,
        data.Contract_One_year, data.Contract_Two_year,
        data.PaymentMethod_Electronic_check
    ]])

    # Scale the input data
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    return {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability)
    }
