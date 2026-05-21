# Phishing Website Detection Using Machine Learning

## Project Overview
This project focuses on detecting phishing websites using multiple machine learning classification algorithms. The project performs exploratory data analysis, preprocessing, model training, evaluation, and comparative analysis using a structured phishing website dataset.

---

# Dataset
- Dataset Name: `PhisingData.csv`
- Total Records: 11,055
- Total Features: 30
- Target Variable: `Result`

Target Labels:
- `0` → Phishing Website
- `1` → Legitimate Website

---

# Machine Learning Models Used

1. Logistic Regression
2. Decision Tree
3. Naive Bayes
4. Random Forest
5. XGBoost

---

# Best Performing Model

| Model | Accuracy |
|---|---|
| Random Forest | 96.70% |

---

# Project Workflow

1. Dataset Understanding
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Train-Test Split
5. Feature Scaling
6. Model Training
7. Model Evaluation
8. Comparative Analysis
9. Feature Importance Analysis

---

# Important Features Identified

- SSLfinal_State
- URL_of_Anchor
- web_traffic
- having_Sub_Domain
- Prefix_Suffix

---

# Folder Structure

```text
Phishing_Website_Detection_Project/
│
├── dataset/
├── notebooks/
├── outputs/
├── report/
├── src/
├── README.md
└── requirements.txt
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

---

# Conclusion

The project demonstrates that ensemble tree-based machine learning models such as Random Forest and XGBoost provide highly effective phishing website detection performance on structured cybersecurity datasets.