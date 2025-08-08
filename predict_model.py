import pandas as pd
import joblib
import os

# Load model and encoders
model = joblib.load("model/course_completion_model.pkl")
user_encoder = joblib.load("model/user_encoder.pkl")
course_encoder = joblib.load("model/course_encoder.pkl")
style_encoder = joblib.load("model/style_encoder.pkl")

def safe_encode(label, encoder):
    if label in encoder.classes_:
        return encoder.transform([label])[0]
    else:
        print(f"⚠️ Warning: Unseen label '{label}' - using default (0)")
        return 0  # or you can skip the prediction or handle differently

# Sample input (change values here)
sample_input = {
    "user_id": "user_5",  # unseen value
    "course_id": "course_1",
    "topic": "Topic A",
    "score": 75,
    "time_spent": 50,
    "preferred_learning_style": "Visual"
}

try:
    encoded_input = [
        safe_encode(sample_input["user_id"], user_encoder),
        safe_encode(sample_input["course_id"], course_encoder),
        sample_input["score"],
        sample_input["time_spent"],
        safe_encode(sample_input["preferred_learning_style"], style_encoder)
    ]
except Exception as e:
    print("Error encoding input:", e)
    exit()

# Predict
prediction = model.predict([encoded_input])[0]
print("✅ Predicted course completion (1=Yes, 0=No):", prediction)
