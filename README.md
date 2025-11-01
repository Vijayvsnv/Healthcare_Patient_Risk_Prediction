# Patient Readmission Prediction System

This project is a web-based machine learning application that predicts whether a patient is at risk of hospital readmission. The system uses a trained Random Forest model to make predictions based on user input data such as age, cholesterol, BMI, medication count, length of stay, and gender.

## Features
- User-friendly web interface made with Flask and HTML/CSS
- Takes patient details as input
- Displays prediction result and readmission probability
- Works with pre-trained Random Forest model

## Files Included
- app.py → Flask main application
- utils/preprocess.py → Data preprocessing
- model/ → Trained ML models and scaler
- templates/ → HTML files (frontend)
- static/ → CSS, images, JS
- README.md → Project overview


## Technologies Used
- Python
- Flask
- HTML, CSS
- Pandas, Scikit-learn, Joblib


## How to Run
1. Install required libraries:
pip install -r requirements.txt

2. Run the Flask app:
python app.py

3. Open your browser and go to:
http://127.0.0.1:5000/

## Output

Prediction Result
Predicted Risk: 
Probability of Readmission: %
Back to Home