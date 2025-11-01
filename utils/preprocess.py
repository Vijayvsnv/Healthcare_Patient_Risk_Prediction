# preprocess.py

import pandas as pd
import joblib

# Paths (ensure these files exist in your 'model' folder)
TRAIN_COLUMNS_PATH = "model/train_columns.pkl"
SCALER_PATH = "model/scaler.pkl"

# Function: prepare input for model prediction
def prepare_input(user_input_dict):
    """
    Convert user inputs into same format used in training (1596 features).
    """
    # Convert dict → DataFrame
    df_input = pd.DataFrame([user_input_dict])
    
    # Load scaler and columns
    scaler = joblib.load(SCALER_PATH)
    train_columns = joblib.load(TRAIN_COLUMNS_PATH)
    
    # Numeric columns to scale (same as training)
    num_cols = ['age', 'cholesterol', 'bmi', 'medication_count', 'length_of_stay']
    
    # Scale numeric features
    df_input[num_cols] = scaler.transform(df_input[num_cols])
    
    # One-hot encode categorical columns
    df_input = pd.get_dummies(df_input, dtype=int)
    
    # ✅ Align columns exactly with training data
    df_input = df_input.reindex(columns=train_columns, fill_value=0)
    
    return df_input
