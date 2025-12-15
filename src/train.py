import pickle
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from preprocess import load_and_preprocess

X, y = load_and_preprocess("data/creditcard.csv")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

with open("models/xgb_fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully")
