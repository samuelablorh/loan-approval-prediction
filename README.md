# Loan Approval Prediction

## Project Overview

An end-to-end machine learning project for predicting whether a loan application will be approved or rejected using classification models, Python, and Scikit-learn.

The project uses applicant demographic information, financial details, credit history, and property location to identify patterns associated with historical loan approval decisions.

### Objective

Build and evaluate classification models capable of predicting loan approval outcomes using applicant characteristics.

### Project Information

- **Project Name:** Loan Approval Prediction
- **Project Type:** Supervised Learning / Binary Classification
- **Author:** Samuel Ablordeppey
- **Date Started:** 2026-12-17
- **Date Completed:** 2026-12-17
- **Dataset:** Loan Prediction Dataset
- **Dataset Source:** [Kaggle](https://www.kaggle.com/datasets/ninzaami/loan-predication)

## Dataset

- **Dataset File:** `loan_approval_prediction.csv`
- **Rows:** 614 (commonly distributed version)
- **Columns:** 13
- **Predictor Features:** 11 (excluding the identifier)
- **Target Variable:** `loan_status`

### Features

The dataset contains the following input features:

- `gender`
- `married`
- `dependents`
- `education`
- `self_employed`
- `applicant_income`
- `coapplicant_income`
- `loan_amount`
- `loan_amount_term`
- `credit_history`
- `property_area`

**Identifier:** `id`

**Target:** `loan_status`

- `N`: Rejected
- `Y`: Approved

### Data Preprocessing

The preprocessing workflow included:

- Missing-value handling using numerical and categorical imputation.
- Numerical feature scaling using `StandardScaler`.
- Categorical feature encoding using One-Hot Encoding.
- Feature engineering and feature selection.
- Multicollinearity and correlation analysis.
- Preprocessing pipelines to prevent data leakage.

### Engineered Features

- `total_income`
- `loan_to_income_ratio`
- `loan_amount_per_month`
- `income_contribution_ratio`

## Technologies & Libraries

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- XGBoost
- LightGBM
- CatBoost
- Statsmodels
- SciPy

## Methodology

1. Data loading and initial inspection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Feature engineering.
5. Feature selection.
6. Baseline model development.
7. Classification model training.
8. Stratified cross-validation.
9. Hyperparameter tuning using Grid Search.
10. Model comparison and evaluation.
11. Error analysis and model interpretation.
12. Final model selection and persistence.

## Models Evaluated

- Logistic Regression
- Ridge Classifier
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Specificity
- ROC-AUC
- PR-AUC
- Cross-Validation Recall
- Cross-Validation Recall Standard Deviation

**Validation Strategy:**
- Training: 80%
- Testing: 20%
- Cross-Validation: 5-fold Stratified Cross-Validation
- Random State: 42

## Final Model

**Model:** Support Vector Machine (SVM) Classifier

**Version:** 1.0

**Kernel:** RBF

**Best Parameters:**

- `C`: 0.1
- `class_weight`: None
- `kernel`: rbf

**Selection Criterion:** Highest tuned cross-validation Recall.

**Positive Class:** Approved (1)

**Primary Metric:** Recall

### Final Performance

| Metric | Final Result |
|---|---:|
| Tuned Cross-Validation Recall | 0.985162 |
| Tuned Cross-Validation Recall Std | 0.018811 |
| Test Accuracy | 0.845528 |
| Test Precision | 0.823529 |
| Test Recall | 0.988235 |
| Test F1 | 0.898396 |
| Test Specificity | 0.526316 |
| Test ROC-AUC | 0.757276 |
| Test PR-AUC | 0.821971 |

### Key Findings

1. The Support Vector Machine achieved the highest tuned cross-validation Recall among the evaluated models.
2. The tuned model achieved a cross-validation Recall of 0.985162 across five folds.
3. The model correctly identified approximately 98.82% of approved applications in the test set.
4. The test Specificity of 0.526316 indicates difficulty correctly identifying rejected applications.
5. Hyperparameter tuning improved cross-validation Recall but resulted in slightly lower test performance across several metrics compared with the initial model.

## Model Persistence

**Method:** Joblib

**Saved Model:**

    models/
     └── best_classification_model.joblib

The saved pipeline contains the fitted preprocessing steps and tuned Support Vector Classifier required to generate predictions.

## Prediction / Inference

The final model accepts the original 11 predictor features and predicts whether a loan application will be approved or rejected.

**Input Requirements:**
- Supply the original predictor columns used during model training.
- Do not include `id` or `loan_status`.
- Keep `dependents` as a categorical feature, including the `3+` category.
- Do not manually apply preprocessing transformations already included in the saved pipeline.

**Prediction Output:**
- Predicted Class: `0` (Rejected) or `1` (Approved).
- Predicted Label: Rejected or Approved.
- Prediction Probability: Class probabilities, since probability estimation is enabled in the fitted SVC.

## Project Structure

    loan-approval-prediction/
     │
     ├── data/
     │   ├── raw/
     │   ├── external/
     │   └── processed/
     │
     ├── notebooks/
     │
     ├── src/
     │   ├── data/
     │   ├── features/
     │   ├── models/
     │   ├── evaluation/
     │   └── visualization/
     │
     ├── models/
     ├── outputs/
     ├── tests/
     ├── config/
     ├── scripts/
     ├── docs/
     │
     ├── README.md
     ├── requirements.txt
     └── .gitignore

## Installation & Setup

### 1. Clone the Repository

    git clone <repository-url>
    cd loan-approval-prediction

### 2. Create a Virtual Environment

    python -m venv .venv

### 3. Activate the Environment

**Windows PowerShell:**

    .\.venv\Scripts\Activate.ps1

### 4. Upgrade pip

    python -m pip install --upgrade pip

### 5. Install Dependencies

    python -m pip install -r requirements.txt

## Reproducibility

- **Python Version:** 3.12
- **Random Seed:** 42
- **Environment:** Python virtual environment (`.venv`)
- **Dependency Management:** `requirements.txt`
- **Development Dataset Version:** 0.1.0

## Limitations

1. Model performance depends on the quality and representativeness of the dataset.
2. The dataset represents historical loan approval decisions and may not reflect current lending policies.
3. The model may not generalize equally well to different financial institutions or applicant populations.
4. The model achieved relatively low test Specificity, indicating limitations in identifying rejected applications.
5. Predictions may be less reliable for observations that differ substantially from the training data.
6. The model may produce false approvals and false rejections.

## Future Improvements

1. Evaluate the model using additional representative loan application datasets.
2. Investigate false approvals and false rejections.
3. Explore additional feature engineering and meaningful feature interactions.
4. Evaluate alternative classification thresholds.
5. Investigate model calibration where reliable prediction probabilities are required.
6. Develop an API for serving predictions.
7. Build a web application for interactive loan approval predictions.

## Disclaimer

This model is intended for educational and predictive modeling purposes. It should not be used as the sole basis for real-world loan approval decisions.

## References

### Dataset

- [Loan Prediction Dataset - Kaggle](https://www.kaggle.com/datasets/ninzaami/loan-predication)

### Documentation

- [Python Documentation](https://docs.python.org/3/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/en/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)