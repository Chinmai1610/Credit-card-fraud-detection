import joblib
import numpy as np

model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_fraud(time, amount):
    data = np.array([[time, amount]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    return prediction
