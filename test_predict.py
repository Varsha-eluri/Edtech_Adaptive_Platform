from predict_model import predict_completion

# Example test input (replace with actual encoded values from training data)
user_id = "user_1"
course_id = "course_1"
topic = "Math"
score = 85.0
time_spent = 10.5
learning_style = "Visual"

# Run prediction
result = predict_completion(user_id, course_id, topic, score, time_spent, learning_style)

print("Prediction result:", result)
