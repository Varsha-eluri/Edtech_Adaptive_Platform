import streamlit as st
import pandas as pd
import numpy as np
import joblib
import csv
import difflib
from datetime import datetime

# -------------------
# Load ML model and encoders
# -------------------
ml_model = joblib.load("model/course_completion_model.pkl")
le_user = joblib.load("model/user_encoder.pkl")
le_course = joblib.load("model/course_encoder.pkl")
le_topic = joblib.load("model/topic_encoder.pkl")
le_style = joblib.load("model/style_encoder.pkl")
# -------------------
# Custom knowledge base for chatbot
# -------------------
custom_knowledge = {
    "what is machine learning": "Machine Learning is a subset of AI that allows systems to learn from data and improve over time without being explicitly programmed.",
    "what is deep learning": "Deep Learning is a subfield of Machine Learning that uses neural networks with many layers.",
    "what is nlp": "Natural Language Processing (NLP) is a branch of AI that helps machines understand and process human language.",
    "what is artificial intelligence": "Artificial Intelligence is the simulation of human intelligence in machines that are programmed to think and learn.",
    "what is supervised learning": "Supervised Learning is a type of Machine Learning where the model is trained on labeled data.",
    "what is unsupervised learning": "Unsupervised Learning is a type of Machine Learning that works with unlabeled data to find hidden patterns.",
    "what is reinforcement learning": "Reinforcement Learning teaches agents to make decisions by rewarding them for good actions and penalizing bad ones.",
    "what is overfitting": "Overfitting is when a model performs well on training data but poorly on unseen data.",
    "what is underfitting": "Underfitting is when a model is too simple to capture the underlying structure of the data."
}

def get_bot_response(user_question):
    # Normalize input
    question = user_question.lower().strip()
    closest_match = difflib.get_close_matches(question, custom_knowledge.keys(), n=1, cutoff=0.4)
    if closest_match:
        return custom_knowledge[closest_match[0]]
    else:
        return "Sorry, I don't have information about that topic."
# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="EdTech Dashboard", layout="wide")
st.title("🎓 Adaptive EdTech Platform")

# Navigation
menu = st.sidebar.radio("📌 Navigate", ["Dashboard", "Chatbot", "Feedback", "Progress"])

# Upload CSV
uploaded_file = st.sidebar.file_uploader("📤 Upload User Data CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        required_cols = {'user_id', 'course_id', 'topic', 'score', 'time_spent', 'preferred_learning_style'}
        if not required_cols.issubset(df.columns):
            st.error(f"CSV must contain: {required_cols}")
            st.stop()
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    # ====================
    # 🧠 DASHBOARD SECTION
    # ====================
    if menu == "Dashboard":
        st.header("📊 Dashboard & Prediction")

        st.sidebar.subheader("Filter Data")
        selected_user = st.sidebar.selectbox("Select User ID", options=["All"] + sorted(df['user_id'].unique()))
        selected_course = st.sidebar.selectbox("Select Course ID", options=["All"] + sorted(df['course_id'].unique()))

        filtered_df = df.copy()
        if selected_user != "All":
            filtered_df = filtered_df[filtered_df['user_id'] == selected_user]
        if selected_course != "All":
            filtered_df = filtered_df[filtered_df['course_id'] == selected_course]

        if not filtered_df.empty:
            st.subheader("📄 Filtered Data")
            st.dataframe(filtered_df)

            st.subheader("📈 Summary Statistics")
            st.write(filtered_df.describe(include='all'))
        else:
            st.warning("⚠️ No data found for the selected filters.")

        # Prediction
        st.subheader("🎯 Predict Course Completion")
        user_input = st.selectbox("User ID", df['user_id'].unique())
        course_input = st.selectbox("Course ID", df['course_id'].unique())
        topic_input = st.selectbox("Topic", df['topic'].unique())
        score_input = st.slider("Score", 0, 100, 50)
        time_spent_input = st.slider("Time Spent (hours)", 0, 100, 10)
        style_input = st.selectbox("Learning Style", df['preferred_learning_style'].unique())

        if st.button("🚀 Predict Completion"):
            try:
                user_encoded = le_user.transform([user_input])[0] if user_input in le_user.classes_ else 0
                course_encoded = le_course.transform([course_input])[0] if course_input in le_course.classes_ else 0
                topic_encoded = le_topic.transform([topic_input])[0] if topic_input in le_topic.classes_ else 0

                input_data = np.array([[user_encoded, course_encoded, topic_encoded, score_input, time_spent_input]])
                prediction = ml_model.predict(input_data)[0]
                result = "✅ Likely to Complete the Course" if prediction == 1 else "❌ Unlikely to Complete the Course"
                st.success(result)
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

    # ====================
    # 🤖 CHATBOT SECTION
    # ====================
    elif menu == "Chatbot":
        st.header("🤖 AI Chatbot Assistant")
        chat_input = st.text_input("Ask a question about your learning, course, or completion tips:")

        if st.button("Ask"):
            with st.spinner("Thinking..."):
                try:
                    bot_response = get_bot_response(chat_input)
                    st.markdown(f"**🤖 Bot:** {bot_response}")
                except Exception as e:
                    st.error(f"Chatbot error: {e}")

    # ====================
    # 📝 FEEDBACK SECTION
    # ====================
    elif menu == "Feedback":
        st.header("📝 Feedback Form")

        with st.form("feedback_form"):
            fb_user = st.text_input("Your User ID")
            fb_course = st.text_input("Course ID")
            fb_rating = st.slider("Rating (1–5)", 1, 5)
            fb_comments = st.text_area("Comments or suggestions")
            fb_submit = st.form_submit_button("Submit Feedback")

            if fb_submit:
                try:
                    with open("feedback.csv", "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([datetime.now(), fb_user, fb_course, fb_rating, fb_comments])
                    st.success("✅ Feedback submitted!")
                except Exception as e:
                    st.error(f"Error saving feedback: {e}")

    # ====================
    # 📈 PROGRESS SECTION
    # ====================
    elif menu == "Progress":
        st.header("📈 Your Learning Progress")

        selected_user = st.selectbox("Select Your User ID", df['user_id'].unique(), key="progress_user")
        user_data = df[df['user_id'] == selected_user]

        if not user_data.empty:
            st.subheader(f"Progress for User ID: {selected_user}")
            for idx, row in user_data.iterrows():
                course_name = row['course_id']
                progress = row.get('completion_percentage', np.random.randint(10, 100))
                st.write(f"**{course_name}** - {progress}% completed")
                st.progress(progress / 100)
        else:
            st.warning("No data available for the selected user.")

else:
    st.warning("⚠️ Please upload a CSV file from the sidebar to begin.")
