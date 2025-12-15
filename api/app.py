from fastapi import FastAPI
import pandas as pd
import pickle

app = FastAPI(title="Fraud Detection API")

model = pickle.load(open("models/xgb_fraud_model.pkl", "rb"))

@app.get("/")
def health():
    return {"status": "API is running"}

@app.post("/predict")
def predict(transaction: dict):
    df = pd.DataFrame([transaction])
    prob = model.predict_proba(df)[0][1]

    return {
        "fraud_probability": round(float(prob), 4),
        "fraud": prob > 0.3
    }
with open("models/features.pkl", "rb") as f:
    FEATURES = pickle.load(f)
