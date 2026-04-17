from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("heart_model.pkl")

@app.route('/')
def home():
    return "Server Running ✅"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        print("Received:", data)

        features = np.array([[
            float(data.get('age', 0)),
            int(data.get('sex', 0)),
            int(data.get('cp', 0)),
            float(data.get('trestbps', 0)),
            float(data.get('chol', 0)),
            int(data.get('fbs', 0)),
            int(data.get('restecg', 0)),
            float(data.get('thalach', 0)),
            int(data.get('exang', 0)),
            float(data.get('oldpeak', 0)),
            int(data.get('slope', 0)),
            int(data.get('ca', 0)),
            int(data.get('thal', 0))
        ]])

        prediction = model.predict(features)[0]

        result = "Heart Disease" if prediction == 1 else "No Heart Disease"

        return jsonify({"result": result})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"result": "Error occurred"})

if __name__ == "__main__":
    app.run(debug=True)