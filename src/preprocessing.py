"""
===========================================
PREPROCESSING MODULE
===========================================

This module handles:
1. Dataset loading
2. Feature-target separation
3. Label conversion
4. Train-test splitting
5. Feature scaling

Functions:
- load_dataset()
- preprocess_data()

Author: Susheel Kumar Naik
Project: Phishing Website Detection Using Machine Learning
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    # Separate features and target
    X = df.drop("Result", axis=1)
    y = df["Result"]

    # Convert labels
    y = y.replace(-1, 0)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled
    )