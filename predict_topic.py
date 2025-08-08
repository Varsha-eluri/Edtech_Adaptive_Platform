# predict_topic.py
import joblib
import pandas as pd

# Load encoders and model
user_encoder = joblib.load("model/user_encoder.pkl")
course_encoder = joblib.load("model/course_encoder.pkl")
style_encoder = joblib.load("model/style_encoder.pkl")
model = joblib.load("model/topic_recommender_model.pkl")

# User input (must match values from training data)
raw_user_id = "U001"
raw_course_id = "C001"
score = 85
time_spent = 120
raw_learning_style = "audio"

# Encode inputs with fallback
try:
    user_id = user_encoder.transform([raw_user_id])[0]
except:
    print(f"⚠️ Warning: Unknown user_id '{raw_user_id}', assigning placeholder value.")
    user_id = -1

try:
    course_id = course_encoder.transform([raw_course_id])[0]
except:
    print(f"⚠️ Warning: Unknown course_id '{raw_course_id}', assigning placeholder value.")
    course_id = -1

try:
    learning_style = style_encoder.transform([raw_learning_style])[0]
except:
    print(f"⚠️ Warning: Unknown learning_style '{raw_learning_style}', assigning  placeholder value.")
    learning_style = -1

# Predict
X = pd.DataFrame([{
    "user_id": user_id,
    "course_id": course_id,
    "score": score,
    "time_spent": time_spent,
    "preferred_learning_style": learning_style
}])

prediction = model.predict(X)[0]
print("✅ Prediction result:")
print("Completed" if prediction == 1 else "Not Completed")
