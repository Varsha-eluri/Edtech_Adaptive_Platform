import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # go one level up from backend/
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load model and encoders
try:
    model = joblib.load(os.path.join(MODEL_DIR, "course_completion_model.pkl"))
    le_user = joblib.load(os.path.join(MODEL_DIR, "user_encoder.pkl"))
    le_course = joblib.load(os.path.join(MODEL_DIR, "course_encoder.pkl"))
    le_topic = joblib.load(os.path.join(MODEL_DIR, "topic_encoder.pkl"))
    le_style = joblib.load(os.path.join(MODEL_DIR, "style_encoder.pkl"))
except Exception as e:
    raise RuntimeError(f"Error loading model files: {e}")

class InputData(BaseModel):
    user_id: str
    course_id: str
    topic: str
    learning_style: str
    previous_score: float  # <-- this is the 5th required input

@app.post("/predict")
def predict(data: InputData):
    try:
        # Check if the labels are known
        if data.user_id not in le_user.classes_:
            return {"detail": f"user_id '{data.user_id}' is unknown to the model."}
        if data.course_id not in le_course.classes_:
            return {"detail": f"course_id '{data.course_id}' is unknown to the model."}
        if data.topic not in le_topic.classes_:
            return {"detail": f"topic '{data.topic}' is unknown to the model."}
        if data.learning_style not in le_style.classes_:
            return {"detail": f"learning_style '{data.learning_style}' is unknown to the model."}

        # Encode categorical features
        user_encoded = le_user.transform([data.user_id])[0]
        course_encoded = le_course.transform([data.course_id])[0]
        topic_encoded = le_topic.transform([data.topic])[0]
        style_encoded = le_style.transform([data.learning_style])[0]

        # Include previous_score as the 5th feature
        input_features = np.array([[user_encoded, course_encoded, topic_encoded, style_encoded, data.previous_score]])
        
        # Predict
        prediction = model.predict(input_features)
        return {"completion_probability": float(prediction[0])}
        
    except Exception as e:
        return {"error": str(e)}
