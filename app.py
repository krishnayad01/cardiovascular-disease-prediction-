from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("cardio_model.pkl")

class Patient(BaseModel):

    age_years: float
    height_cm: float
    weight_kg: float
    ap_hi: int
    ap_lo: int
    cholesterol: int
    gluc: int
    smoke: int
    alco: int
    active: int


@app.post("/predict")
def predict(data: Patient):

    features = np.array([[

        data.age_years,
        data.height_cm,
        data.weight_kg,
        data.ap_hi,
        data.ap_lo,
        data.cholesterol,
        data.gluc,
        data.smoke,
        data.alco,
        data.active

    ]])

    prediction = model.predict(features)[0]

    if prediction == 1:
        label = "High Risk of Cardiovascular Disease"
    else:
        label = "Low Risk"

    return {"label": label}