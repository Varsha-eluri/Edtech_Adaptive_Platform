import streamlit as st
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

# Load model and encoders
model = joblib.load("model/course_completion_model.pkl")
le_user = joblib.load("model/user_encoder.pkl")
le_course = joblib.load("model/course_encoder.pkl")
le_topic = joblib.load("model/topic_encoder.pkl")
le_style = joblib.load("model/style_encoder.pkl")

# Input data model
class InputData(BaseModel):
    user_id: str
    course_id: str
    topic: str
    learning_style: str

@app.post("/predict")
def predict(data: InputData):
    # Handle unknown values gracefully
    if data.user_id not in le_user.classes_:
        return {"detail": f"user_id '{data.user_id}' is unknown to the model."}
    if data.course_id not in le_course.classes_:
        return {"detail": f"course_id '{data.course_id}' is unknown to the model."}
    if data.topic not in le_topic.classes_:
        return {"detail": f"topic '{data.topic}' is unknown to the model."}
    if data.learning_style not in le_style.classes_:
        return {"detail": f"learning_style '{data.learning_style}' is unknown to the model."}

    # Transform values
    user = le_user.transform([data.user_id])[0]
    course = le_course.transform([data.course_id])[0]
    topic = le_topic.transform([data.topic])[0]
    style = le_style.transform([data.learning_style])[0]

    features = np.array([[user, course, topic, style]])
    prediction = model.predict(features)

    return {"completion_probability": float(prediction[0])}
