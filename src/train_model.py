import pickle
import numpy as np
from sklearn.datasets import make_classification
from xgboost import XGBClassifier

# Create synthetic training data
X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, 
                          n_redundant=5, weights=[0.97, 0.03], random_state=42)

# Train XGBoost model
model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, 
                     scale_pos_weight=32, random_state=42)
model.fit(X, y)

# Save model
with open("models/xgb_fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")
