from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
from utils.preprocess import prepare_input  # ✅ import yahan se kar

app = Flask(__name__)

# Load trained model
model = joblib.load('model/random_forest_patient_readmission.pkl')

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ✅ Debug: show raw POST data
        print("🔹 Raw form data:", request.form)

        # Extract all form fields safely
        age = float(request.form.get('age', 0))
        cholesterol = float(request.form.get('cholesterol', 0))
        bmi = float(request.form.get('bmi', 0))
        medication_count = float(request.form.get('medication_count', 0))
        length_of_stay = float(request.form.get('length_of_stay', 0))
        gender = request.form.get('gender', 'Male')

        # ✅ Build user input dict for preprocessing
        user_input = {
            'age': age,
            'cholesterol': cholesterol,
            'bmi': bmi,
            'medication_count': medication_count,
            'length_of_stay': length_of_stay,
            'gender': gender,
            'blood_pressure': '110/70',      # default value
            'diabetes': 'No',
            'hypertension': 'No',
            'discharge_destination': 'Home'
        }

        # ✅ Preprocess to match 1596 features
        processed_input = prepare_input(user_input)
        print("✅ Processed input shape:", processed_input.shape)

        # Predict
        prediction = model.predict(processed_input)[0]
        probability = model.predict_proba(processed_input)[0][1]

        result = "High Risk" if prediction == 1 else "Low Risk"

        return render_template(
            'result.html',
            result=result,
            probability=round(probability * 100, 2)
        )

    except Exception as e:
        print("❌ Error:", e)
        return f"Error: {e}"


if __name__ == '__main__':
    app.run(debug=True)
