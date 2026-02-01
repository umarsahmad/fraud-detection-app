# app/main.py
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from src.feature_engineer import FeatureEngineer
from src.explainer import ModelExplainer

app = FastAPI(title="Fraud Detection System")

# 1. Load Artifacts
model_path = "models/model.joblib"
if not os.path.exists(model_path):
    raise RuntimeError("Model not found! Run src/trainer.py first.")

artifact = joblib.load(model_path)
model = artifact["model"]
threshold = artifact["threshold"]
feature_names = artifact["features"]

# Initialize helpers
fe = FeatureEngineer()
explainer = ModelExplainer(model, feature_names)

# 2. Define Input Schema
class Transaction(BaseModel):
    step: int
    type: str # TRANSFER, CASH_OUT, PAYMENT, etc.
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float

# 3. API Endpoints

@app.get("/", response_class=HTMLResponse)
async def read_root():
    # We will serve the HTML file directly
    with open("app/templates/index.html", "r") as f:
        return f.read()

@app.post("/predict")
async def predict_fraud(txn: Transaction):
    try:
        # Convert Pydantic item to DataFrame (1 row)
        data = txn.dict()
        df_input = pd.DataFrame([data])
        
        # Preprocess (Same logic as training!)
        df_processed = fe.preprocess(df_input)
        
        # Align columns (Ensure order matches training)
        # Add missing columns with 0, drop extra columns
        for col in feature_names:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[feature_names]
        
        # Predict Probability
        prob = model.predict_proba(df_processed)[0, 1]
        
        # Apply "Gold Line" Threshold
        prediction = 1 if prob >= threshold else 0
        
        # Get Explanation (SHAP)
        factors = explainer.explain(df_processed)
        
        return {
            "prediction": "FRAUD" if prediction == 1 else "LEGITIMATE",
            "probability": float(prob),
            "threshold_used": float(threshold),
            "risk_factors": factors
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))