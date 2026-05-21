"""
===========================================
VISUALIZATION MODULE
===========================================

This module contains visualization
functions used for displaying:
1. Confusion Matrices
2. Feature Importance Graphs

Functions:
- plot_confusion_matrix()
- plot_feature_importance()

Author: Susheel Kumar Naik
Project: Phishing Website Detection Using Machine Learning
"""
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d'
    )

    plt.title(title)

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.show()


def plot_feature_importance(feature_importance):
    plt.figure(figsize=(10, 6))

    sns.barplot(
        x='Importance',
        y='Feature',
        data=feature_importance.head(10)
    )

    plt.title("Top 10 Important Features")

    plt.show()