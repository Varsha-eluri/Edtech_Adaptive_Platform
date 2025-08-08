# backend/forecast_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

def train_forecast_model(csv_path):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Select features and label
    X = df[['time_spent', 'completed', 'preferred_learning_style']]
    y = df['score']

    # Encode categorical features
    X['completed'] = X['completed'].map({'yes': 1, 'no': 0})

    # Define preprocessor for 'preferred_learning_style'
    preprocessor = ColumnTransformer(transformers=[
        ('style', OneHotEncoder(), ['preferred_learning_style'])
    ], remainder='passthrough')  # Keep other columns

    # Create pipeline
    pipeline = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('model', LinearRegression())
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    pipeline.fit(X_train, y_train)

    # Return model and test data (optional)
    return pipeline
