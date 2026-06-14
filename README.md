# Loan Approval Prediction using Machine Learning

## Project Overview

This project aims to predict loan approval status using machine learning classification algorithms. The objective is to identify whether a loan application is likely to be approved based on applicant financial and credit-related information.

The project covers the complete machine learning workflow including:

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Model Training
* Model Evaluation
* Hyperparameter Tuning

---

## Dataset Features

The dataset contains applicant and financial information such as:

* Credit Score
* Annual Income
* Co-Applicant Income
* Loan Amount
* Loan Term
* Debt-to-Income Ratio
* Loan-to-Value Ratio
* Credit History
* Number of Delinquencies
* Existing Loans Count
* Employment Type
* Education
* Property Area
* Years Employed
* Dependents

### Target Variable

* Loan_Status

  * 1 = Approved
  * 0 = Rejected

---

## Data Preprocessing

The following preprocessing steps were performed:

* Handling Missing Values
* Duplicate Record Removal
* Data Type Conversion
* One-Hot Encoding using `pd.get_dummies()`
* Train-Test Split
* Correlation Analysis

---

## Machine Learning Models Used

### 1. Logistic Regression

Accuracy: 60.87%

### 2. Decision Tree Classifier

Accuracy: 78.35%

### 3. Random Forest Classifier

Accuracy: 87.03%

After hyperparameter tuning:

* Training Accuracy: 90.37%
* Testing Accuracy: 86.98%

Random Forest was selected as the final model due to its superior performance and balanced precision-recall tradeoff.

---

## Model Evaluation Metrics

| Model               | Accuracy | Precision | Recall | F1 Score |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | 60.87%   | 58.28%    | 64.39% | 61.18%   |
| Decision Tree       | 78.35%   | 73.32%    | 86.15% | 79.22%   |
| Random Forest       | 87.03%   | 86.68%    | 86.15% | 86.41%   |

---

## Visualizations

### Data Analysis Dashboard

<img width="1280" height="620" alt="Figure_1" src="https://github.com/user-attachments/assets/d542c743-a6c2-4c7d-9c1f-0d03ec134d6c" />


### Model Evaluation Dashboard

<img width="1280" height="620" alt="figure_2" src="https://github.com/user-attachments/assets/faeda9d2-61e5-49a7-8275-60d599fed5a1" />


---

## Key Insights

* Credit Score showed the strongest positive relationship with loan approval.
* Credit History significantly influenced approval decisions.
* Higher Debt-to-Income Ratio reduced approval probability.
* Random Forest outperformed Logistic Regression and Decision Tree models.
* Hyperparameter tuning reduced overfitting while maintaining strong predictive performance.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn


---

## Author

Simran

This project was created as part of my machine learning learning journey to gain hands-on experience with real-world classification problems and model evaluation techniques.
