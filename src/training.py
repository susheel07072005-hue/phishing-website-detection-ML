"""
===========================================
MODEL TRAINING MODULE
===========================================

This module contains functions used for
training machine learning models for
phishing website detection.

Models Included:
1. Logistic Regression
2. Decision Tree
3. Naive Bayes
4. Random Forest
5. XGBoost

Functions:
- train_logistic_regression()
- train_decision_tree()
- train_naive_bayes()
- train_random_forest()
- train_xgboost()

Author: Susheel Kumar Naik
Project: Phishing Website Detection Using Machine Learning
"""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_logistic_regression(X_train_scaled, y_train):
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    return model


def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


def train_naive_bayes(X_train_scaled, y_train):
    model = GaussianNB()
    model.fit(X_train_scaled, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)
    return model