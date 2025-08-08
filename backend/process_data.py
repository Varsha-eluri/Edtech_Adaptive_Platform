# backend/process_data.py

import pandas as pd

def load_and_clean_data(csv_file):
    df = pd.read_csv(csv_file)

    # Convert 'completed' column to binary
    df['completed'] = df['completed'].map({'yes': 1, 'no': 0})

    # Handle missing values if any
    df.fillna({
        'score': df['score'].mean(),
        'time_spent': df['time_spent'].mean(),
        'preferred_learning_style': 'V'  # Default to Visual
    }, inplace=True)

    return df
