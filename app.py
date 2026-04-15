from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return "Model Deployment Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # expect JSON input
    features = np.array(data["features"]).reshape(1, -1)
    
    # Scale if you used a scaler
    features_scaled = scaler.transform(features)
    
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0].tolist()
    
    return jsonify({"prediction": int(prediction), "probability": probability})

if __name__ == "__main__":
    app.run(debug=True)
