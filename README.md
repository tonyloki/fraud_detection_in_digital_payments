# Fraud Detection in Digital Payments

## Problem
Digital payment fraud is increasing rapidly, requiring real-time detection systems.

## Solution
Built a machine learning–based fraud detection system using XGBoost on highly imbalanced data.

## Features
- Class imbalance handling using class weights
- Threshold tuning for business risk
- SHAP explainability
- Real-time FastAPI deployment

## Results
- Fraud Recall: ~95%
- ROC-AUC: ~0.98

## Run API
uvicorn api.app:app --reload
