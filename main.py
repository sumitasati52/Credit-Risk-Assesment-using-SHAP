
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
import joblib


# -------------------------------
# Project paths
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"
STATIC_DIR = BASE_DIR / "static"

ml_model = {}


# -------------------------------
# Load ML models
# -------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        ml_model["model"] = joblib.load(MODEL_PATH)
        ml_model["threshold"] = float(joblib.load(THRESHOLD_PATH))

        print("Credit Risk Model loaded successfully!")
        print("Threshold:", ml_model["threshold"])

    except Exception as e:
        raise RuntimeError(f"Model loading failed: {e}")

    yield

    ml_model.clear()
    print("Application stopped.")


# -------------------------------
# Initialize FastAPI
# -------------------------------

app = FastAPI(
    title="Credit Risk Assessment API",
    description="Machine Learning based Loan Default Risk Prediction",
    version="1.0.0",
    lifespan=lifespan
)


# -------------------------------
# CORS Configuration
# -------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------
# Input Data Schema
# -------------------------------

class LoanApplication(BaseModel):

    person_age: int = Field(..., ge=18, le=100)
    person_income: float = Field(..., gt=0)
    person_home_ownership: str
    person_emp_length: float = Field(..., ge=0)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(..., gt=0)
    loan_int_rate: float = Field(..., ge=0)
    loan_percent_income: float = Field(..., ge=0)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int = Field(..., ge=0)


# -------------------------------
# Home Route
# -------------------------------

@app.get("/api")
def home():

    return {
        "message": "Welcome to Credit Risk Assessment API",
        "status": "Running",
        "docs": "/docs"
    }


# -------------------------------
# Health Check
# -------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": "model" in ml_model
    }


# -------------------------------
# Prediction API
# -------------------------------

@app.post("/predict")
def predict(data: LoanApplication):

    try:

        if "model" not in ml_model:
            raise HTTPException(
                status_code=503,
                detail="ML Model is not loaded"
            )

        input_df = pd.DataFrame([data.model_dump()])

        probability = float(
            ml_model["model"].predict_proba(input_df)[0, 1]
        )

        threshold = float(ml_model["threshold"])

        prediction = int(probability >= threshold)

        return {
            "default_probability": probability,
            "default_prediction": prediction,
            "threshold": threshold,
            "Result": "High Risk" if prediction == 1 else "Low Risk"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# -------------------------------
# Serve Frontend
# -------------------------------

if STATIC_DIR.exists():

    app.mount(
        "/",
        StaticFiles(directory=str(STATIC_DIR), html=True),
        name="static"
    )
