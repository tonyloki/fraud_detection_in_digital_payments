import pickle
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from preprocess import load_and_preprocess

# Load and preprocess data (same as training)
X, y = load_and_preprocess("data/creditcard.csv")

# Split data (using same random_state as train.py to get test set)
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Load model
model = pickle.load(open("models/xgb_fraud_model.pkl", "rb"))

# Make predictions
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.3).astype(int)

# Print evaluation metrics
print("=" * 50)
print("FRAUD DETECTION MODEL EVALUATION")
print("=" * 50)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print("=" * 50)
