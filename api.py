from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np

# Load trained model
model = joblib.load("cardio_model.pkl")

app = FastAPI()

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input structure from frontend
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


@app.get("/")
def home():
    return {"message": "Cardiovascular Disease Prediction API"}


@app.post("/predict")
def predict(data: Patient):

    # Feature Engineering (same as training)

    BMI = data.weight_kg / ((data.height_cm / 100) ** 2)

    bp_diff = data.ap_hi - data.ap_lo

    bp_ratio = data.ap_hi / data.ap_lo

    lifestyle_risk = data.smoke + data.alco + (1 - data.active)

    age_bp = data.age_years * data.ap_hi

    chol_gluc = data.cholesterol * data.gluc

    # BMI category
    if BMI < 18.5:
        BMI_category = 0
    elif BMI < 25:
        BMI_category = 1
    elif BMI < 30:
        BMI_category = 2
    else:
        BMI_category = 3

    # BP category
    if data.ap_hi < 120:
        bp_category = 0
    elif data.ap_hi < 140:
        bp_category = 1
    else:
        bp_category = 2

    # Model feature order (must match training)
    features = np.array([[
        data.weight_kg,
        data.ap_hi,
        data.ap_lo,
        data.cholesterol,
        data.gluc,
        data.active,
        data.age_years,
        BMI,
        BMI_category,
        bp_diff,
        bp_ratio,
        bp_category,
        lifestyle_risk,
        age_bp,
        chol_gluc
    ]])

    prediction = model.predict(features)[0]

    if prediction == 1:
        label = "High Risk of Cardiovascular Disease"
    else:
        label = "Low Risk of Cardiovascular Disease"

    return {
    "label": label,
    "BMI": round(BMI, 2)
}