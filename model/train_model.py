# train_model.py

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load your data
df = pd.read_csv("data/sample_user_data.csv")  # Replace with your actual filename

# Label encode categorical features
le_user = LabelEncoder()
le_course = LabelEncoder()
le_topic = LabelEncoder()
le_style = LabelEncoder()
le_target = LabelEncoder()

df["user_encoded"] = le_user.fit_transform(df["user_id"])
df["course_encoded"] = le_course.fit_transform(df["course_id"])
df["topic_encoded"] = le_topic.fit_transform(df["topic"])
df["style_encoded"] = le_style.fit_transform(df["preferred_learning_style"])
df["target"] = le_target.fit_transform(df["completed"])  # yes → 1, no → 0

# Features and target
X = df[["user_encoded", "course_encoded", "topic_encoded", "score", "time_spent"]]  # 5 features
y = df["target"]

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model and encoders
joblib.dump(model, "model/course_completion_model.pkl")
joblib.dump(le_user, "model/user_encoder.pkl")
joblib.dump(le_course, "model/course_encoder.pkl")
joblib.dump(le_topic, "model/topic_encoder.pkl")
joblib.dump(le_style, "model/style_encoder.pkl")
joblib.dump(le_target, "model/target_encoder.pkl")  # Optional, in case you want to decode later

print("✅ Model and encoders saved!")
