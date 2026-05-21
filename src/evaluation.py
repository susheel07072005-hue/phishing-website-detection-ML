"""
===========================================
MODEL EVALUATION MODULE
===========================================

This module evaluates machine learning
models using classification metrics.

Metrics Used:
1. Accuracy Score
2. Classification Report
3. Confusion Matrix

Functions:
- evaluate_model()

Author: Susheel Kumar Naik
Project: Phishing Website Detection Using Machine Learning
"""
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions)

    matrix = confusion_matrix(y_test, predictions)

    return accuracy, report, matrix