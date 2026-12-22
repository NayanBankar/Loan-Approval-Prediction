# Loan-Approval-Prediction
This project uses Machine Learning algorithms to predict loan approval based on applicant details such as income, education, employment status, credit history, and loan amount. It involves data preprocessing, exploratory data analysis, model training, and evaluation to classify loan applications as approved or rejected.

## 1. Project Title
**Loan Approval Prediction using Machine Learning**

## 2. Introduction
Loan approval is an important process in banks and financial institutions. Traditionally, banks evaluate loan applications manually by considering factors such as applicant income, education, employment status, credit history and loan amount.

This project uses Machine Learning algorithms to predict whether a loan application will be approved or rejected based on applicant information.

The system analyzes historical loan application data and builds a classification model to support the loan evaluation process.

## 3. Objectives
- To understand the application of Machine Learning in banking.
- To analyze loan applicant information.
- To perform data cleaning and preprocessing.
- To apply classification algorithms.
- To predict loan approval status.
- To evaluate model performance using accuracy and other metrics.

## 4. Dataset Description

**Dataset Name:** Loan Prediction Dataset

**Dataset Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

The dataset contains information about loan applicants, including:

| Feature | Description |
|---|---|
| Loan_ID | Unique loan identification |
| Gender | Applicant gender |
| Married | Marital status |
| Dependents | Number of dependents |
| Education | Education qualification |
| Self_Employed | Employment status |
| ApplicantIncome | Applicant income |
| CoapplicantIncome | Co-applicant income |
| LoanAmount | Requested loan amount |
| Loan_Amount_Term | Loan repayment period |
| Credit_History | Credit history |
| Property_Area | Property location |
| Loan_Status | Loan approval status (Target) |

## 5. Technologies Used
- Python
- Jupyter Notebook / Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Git and GitHub

## 6. System Requirements

### Hardware Requirements
- Computer or laptop
- Minimum 4 GB RAM
- Internet connection

### Software Requirements
- Python 3.x
- Jupyter Notebook or Google Colab
- Required Python libraries
- GitHub account

## 7. Project Structure

```text
Loan-Approval-Prediction/
│
├── dataset/
│   └── loan_prediction.csv
│
├── notebooks/
│   └── loan_prediction.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 8. Implementation Steps

### Step 1: Import Required Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
```

### Step 2: Load the Dataset

```python
df = pd.read_csv("dataset/loan_prediction.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
```

### Step 3: Data Preprocessing

- Handle missing values.
- Remove duplicate records if present.
- Convert categorical data into numerical values.
- Separate input and output features.

### Step 4: Exploratory Data Analysis

Perform data visualization using:
- Bar charts
- Count plots
- Histograms
- Correlation heatmaps

### Step 5: Split the Dataset

```python
X = df.drop(["Loan_ID", "Loan_Status"], axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### Step 6: Train the Machine Learning Model

Apply classification algorithms such as:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

### Step 7: Model Evaluation

Evaluate the model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 9. Expected Output

The model predicts the loan application status:

- **Y:** Loan Approved
- **N:** Loan Rejected

Example:

```text
Applicant Income: 50000
Coapplicant Income: 10000
Loan Amount: 150
Credit History: 1

Predicted Loan Status: Approved
```

*Note: This is an illustrative example, not an actual model prediction.*

## 10. Advantages
- Reduces manual loan evaluation effort.
- Provides faster predictions.
- Helps analyze applicant information.
- Supports data-driven decision-making.
- Demonstrates practical use of Machine Learning.

## 11. Applications
- Banking systems.
- Financial institutions.
- Loan processing systems.
- Credit risk analysis.
- Financial data analytics.

## 12. Result
Successfully developed a Loan Approval Prediction system using Machine Learning classification algorithms. The model analyzes applicant details and predicts whether a loan application is likely to be approved or rejected.

## 13. Conclusion
This project demonstrates how Machine Learning can be applied to loan approval prediction. By analyzing historical applicant data and using classification algorithms, the system predicts loan approval status efficiently. It provides a basic understanding of data preprocessing, model training, prediction and evaluation.

The predictions are for educational purposes and should not be used as the sole basis for real lending decisions.

## 14. References
1. Kaggle – Loan Prediction Dataset.
2. Python Documentation – https://docs.python.org/3/
3. Pandas Documentation – https://pandas.pydata.org/docs/
4. Scikit-learn Documentation – https://scikit-learn.org/
