import pickle
import pandas as pd

# Load model
model = pickle.load(open('models/xgb_fraud_model.pkl', 'rb'))

# Test case 1: Normal transaction
normal_tx = {f'feature_{i}': 0.1 for i in range(20)}
df1 = pd.DataFrame([normal_tx])
prob1 = model.predict_proba(df1)[0][1]
print('=== Normal Transaction ===')
print(f'Fraud Probability: {prob1:.4f}')
print(f'Fraud: {prob1 > 0.3}')

# Test case 2: Suspicious transaction
suspicious_tx = {f'feature_{i}': 2.5 for i in range(20)}
df2 = pd.DataFrame([suspicious_tx])
prob2 = model.predict_proba(df2)[0][1]
print('\n=== Suspicious Transaction ===')
print(f'Fraud Probability: {prob2:.4f}')
print(f'Fraud: {prob2 > 0.3}')

# Test case 3: Mixed features
mixed_tx = {f'feature_{i}': (0.5 if i % 2 == 0 else 1.5) for i in range(20)}
df3 = pd.DataFrame([mixed_tx])
prob3 = model.predict_proba(df3)[0][1]
print('\n=== Mixed Features Transaction ===')
print(f'Fraud Probability: {prob3:.4f}')
print(f'Fraud: {prob3 > 0.3}')
