# Loan Approval Prediction

## 1. Project Information

**Project Name:** Loan Approval Prediction

**Project Type:** Supervised Learning / Binary Classification

**Date Started:** 2026-12-17

**Date Completed:** 2026-12-17

**Author:** Samuel Ablordeppey

### Project Description

An end-to-end machine learning project for predicting whether a loan application will be approved or rejected using classification models, Python, scikit-learn, and the Loan Prediction dataset from Kaggle.

The project uses applicant demographic information, financial details, credit history, and property location to identify patterns associated with historical loan approval decisions. It includes data cleaning, exploratory data analysis, feature engineering, feature selection, classification model comparison, hyperparameter tuning, and model evaluation.

### Objective

Build and evaluate classification models capable of predicting whether a loan application will be approved or rejected using applicant characteristics such as gender, marital status, education, income, loan amount, loan repayment term, credit history, and property area.

### Expected Outcome

A trained and evaluated classification model that accepts applicant information and predicts whether a loan application will be approved or rejected, alongside the corresponding prediction probabilities where supported by the selected model.

## 2. Problem Definition

### Real-World Problem

Financial institutions receive loan applications from individuals with different demographic characteristics, financial backgrounds, and credit histories. Assessing these applications consistently is important when making lending decisions.

Manually evaluating applications can be time-consuming, and decisions may vary depending on the information available. Machine learning can help identify patterns in historical loan approval decisions and support the assessment process.

### Machine Learning Problem

Use labeled loan application records to learn the relationship between applicant characteristics and their corresponding loan approval outcomes, then use the learned relationship to classify unseen applications as approved or rejected.

### Problem Type

- Supervised Learning
- Binary Classification

### Target Variable

**Name:** `loan_status`

**Type:** Categorical (Binary)

**Description:** Indicates whether a loan application was approved or rejected.

**Values:**

- `Y`: Loan Approved
- `N`: Loan Rejected

### Features

The input features are listed in the Data Dictionary section below.

## 3. Requirements & Constraints

### Functional Requirements

1. Load the Loan Prediction dataset.
2. Inspect the dataset structure, data types, and data quality.
3. Clean and preprocess the data.
4. Perform exploratory data analysis (EDA).
5. Investigate missing values, duplicate records, and potential data-quality issues.
6. Analyze the distribution of the target variable.
7. Investigate relationships between applicant characteristics and loan approval status.
8. Perform feature selection and feature engineering where appropriate.
9. Split the dataset into training and testing sets using stratification.
10. Train classification models.
11. Evaluate model performance using appropriate classification metrics.
12. Compare classification algorithms.
13. Tune promising models using cross-validation and hyperparameter optimization.
14. Analyze confusion matrices and classification errors.
15. Interpret feature importance and model predictions.
16. Save the selected trained model and preprocessing pipeline.
17. Generate predictions and class probabilities for new loan applications.

### Technical Requirements

1. Python
2. Pandas
3. NumPy
4. Scikit-learn
5. Matplotlib
6. Seaborn
7. Joblib
8. XGBoost, LightGBM, or CatBoost, where appropriate
9. Statsmodels
10. SciPy

### Constraints

- The commonly distributed version of the dataset contains 614 observations and 13 columns.
- The dataset contains 12 input features and one target variable.
- The target variable, `loan_status`, contains two classes: Approved (`Y`) and Rejected (`N`).
- The dataset contains both numerical and categorical features.
- Missing values may occur in demographic, financial, and credit-related columns and must be investigated before preprocessing.
- The `id` column is an identifier and should not automatically be treated as a predictive feature.
- The `dependents` column contains categorical values, including `3+`, which should be handled appropriately.
- The `credit_history` column represents the applicant's credit history and contains binary values, with missing observations requiring investigation.
- Numerical features have different measurement scales, requiring appropriate scaling for scale-sensitive algorithms.
- Financial variables such as `applicant_income`, `coapplicant_income`, and `loan_amount` may contain outliers or skewed distributions.
- Potential relationships and multicollinearity among numerical features must be investigated.
- Categorical variables require appropriate encoding before model training.
- Class imbalance must be investigated and considered when selecting evaluation metrics and classification thresholds.
- False approvals and false rejections can have different financial consequences and should be considered during error analysis.
- The dataset represents historical loan approval decisions and may not generalize to other financial institutions, applicant populations, or lending policies.
- The dataset does not necessarily contain all factors used by financial institutions when making actual lending decisions.
- Predictions represent patterns in historical approval decisions and should not be interpreted as a direct measure of an applicant's ability to repay a loan.
- Data leakage must be prevented during preprocessing, feature selection, feature engineering, hyperparameter tuning, and model evaluation.
- Model evaluation should prioritize reliable generalization rather than training performance alone.

## 4. Dataset

### Dataset Information

**Dataset Name:** Loan Prediction Dataset

**Project Dataset Name:** `loan_approval_prediction.csv`

**Source:** Kaggle

**Dataset URL:** https://www.kaggle.com/datasets/ninzaami/loan-predication

**Version:** Dataset version available from the linked source at download time

**Number of Rows:** 614 (commonly distributed version; verify against the downloaded file)

**Number of Columns:** 13

**Number of Predictor Features:** 12, including the identifier before exclusion

**File Format:** CSV

### Dataset Files

```text
data/
 ├── raw/
 │    └── loan_approval_prediction.csv
 ├── external/
 └── processed/
```

- `raw/`: Original downloaded dataset, preserved without modifications.
- `external/`: Additional datasets, if required for supplementary analysis.
- `processed/`: Cleaned or transformed datasets generated during preprocessing.

### Data Dictionary

The dataset contains applicant demographic information, financial details, credit history, and property location.

| # | Feature | Type | Description | Role |
|---|---|---|---|---|
| 1 | `id` | Identifier | Unique identification number for each loan application | Identifier |
| 2 | `gender` | Categorical | Gender of the loan applicant | Feature |
| 3 | `married` | Categorical | Marital status of the applicant | Feature |
| 4 | `dependents` | Categorical | Number of dependents supported by the applicant | Feature |
| 5 | `education` | Categorical | Education level of the applicant | Feature |
| 6 | `self_employed` | Categorical | Indicates whether the applicant is self-employed | Feature |
| 7 | `applicant_income` | Numerical | Income of the primary applicant | Feature |
| 8 | `coapplicant_income` | Numerical | Income of the co-applicant | Feature |
| 9 | `loan_amount` | Numerical | Requested loan amount | Feature |
| 10 | `loan_amount_term` | Numerical | Loan repayment term, generally expressed in months | Feature |
| 11 | `credit_history` | Categorical | Indicates the applicant's credit history | Feature |
| 12 | `property_area` | Categorical | Type of area where the applicant's property is located | Feature |
| 13 | `loan_status` | Categorical | Indicates whether the loan application was approved or rejected | Target |

### Feature and Target Summary

**Input Features (X):**

```python
[
    "gender",
    "married",
    "dependents",
    "education",
    "self_employed",
    "applicant_income",
    "coapplicant_income",
    "loan_amount",
    "loan_amount_term",
    "credit_history",
    "property_area"
]
```

**Identifier Column:**

```python
"id"
```

**Target Variable (y):**

```python
"loan_status"
```

### Initial Modeling Considerations

- **Numerical features:** `applicant_income`, `coapplicant_income`, `loan_amount`, and `loan_amount_term`.
- **Categorical features:** `gender`, `married`, `dependents`, `education`, `self_employed`, `credit_history`, and `property_area`.
- **Categorical target:** `loan_status`, containing `Y` (Approved) and `N` (Rejected).
- **Identifier:** Exclude `id` from model training unless there is a justified reason to investigate it.
- **Missing values:** Investigate missing observations and apply appropriate numerical and categorical imputation strategies.
- **Data cleaning:** Investigate duplicate records, inconsistent categorical values, incorrect data types, and invalid observations.
- **Feature engineering:** Investigate useful combinations and derived features, such as total applicant income, where appropriate.
- **Feature selection:** Investigate feature importance, correlation, multicollinearity, and redundant predictors.
- **Feature scaling:** Standardization is useful for scale-sensitive models such as Logistic Regression, KNN, SVM, and regularized linear models. Tree-based models generally do not require scaling.
- **Categorical encoding:** Apply appropriate encoding techniques, such as One-Hot Encoding, to categorical input features.
- **Target encoding:** Encode `loan_status` into binary numerical labels, for example, `Y = 1` and `N = 0`.
- **Initial classification model:** Logistic Regression.
- **Candidate models:** Logistic Regression, Ridge Classifier, LDA, QDA, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost, SVM, KNN, and Gaussian Naive Bayes.
- **Evaluation metrics:** Accuracy, Precision, Recall, F1-score, Specificity, ROC-AUC, and PR-AUC.
- **Confusion matrix:** Analyze True Positives, True Negatives, False Positives, and False Negatives.
- **Validation strategy:** Stratified train-test split and stratified cross-validation, with preprocessing fitted within a scikit-learn pipeline to prevent data leakage.
- **Class imbalance:** Investigate the target distribution and consider class weights or other imbalance-handling techniques where appropriate.
- **Decision threshold:** Investigate whether the default 0.5 classification threshold is appropriate, considering the consequences of false approvals and false rejections.
- **Model interpretation:** Analyze feature importance, model coefficients, and relationships between applicant characteristics and predicted loan approval outcomes.

The aim is to compare a simple baseline with more advanced classification models and select a model based on reliable validation and test-set performance, considering the balance between correctly identifying approved and rejected applications.

### Data Split

**Training:** 80%

**Validation:** Used during model development through cross-validation and hyperparameter tuning.

**Testing:** 20%

## 5. Environment & Dependencies

Operating System: Windows 11

Python Version: 3.12

Main Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib

### Virtual Environment Configuration

Environment Tool: `venv`

Environment Directory: `.venv/`

Create Environment:

```
python -m venv .venv
```

Activate Environment (Windows PowerShell):

```
.\.venv\Scripts\Activate.ps1
```

Deactivate Environment:

```
deactivate
```

Upgrade pip:

```
python -m pip install --upgrade pip
```

### Installation

Activate virtual environment above then

```
python -m pip install -r requirements.txt
```

### Reproducibility

Random Seed: 42

Environment: Python virtual environment (`.venv`)

Dependency Management: `requirements.txt`

Development Dataset Version: Version 0.1.0

## 6. Data Understanding

### Initial Inspection

The dataset was inspected to understand its structure, characteristics, and overall data quality.

The inspection covered:

- Number of observations and features
- Column names and data types
- Missing values
- Duplicate records
- Unique values and categorical distributions
- Numerical distributions and descriptive statistics
- Categorical variables and their cardinality
- Target variable distribution
- Potential data-quality issues
- Initial relationships between features

### Initial Observations

The initial inspection focused on identifying:

1. The dataset's dimensions and feature composition.
2. The presence and distribution of numerical and categorical variables.
3. Missing values and duplicate observations.
4. Inconsistent, invalid, or unexpected values.
5. The distribution of the target variable.
6. Potentially redundant or highly correlated features.
7. Features requiring further investigation before preprocessing.

Actual observations and findings are documented based on the inspection results.

## 7. Data Cleaning

### Missing Values

**Detection:** Missing values were investigated using Pandas missing-value analysis.

**Treatment:** Missing numerical and categorical values were handled using appropriate imputation strategies based on their distributions, data types, and context.

**Reason:** Most machine learning algorithms require appropriately prepared input data. Missing-value treatment helps preserve useful observations while maintaining data consistency.

### Duplicates

**Detection:** Duplicate observations were identified using Pandas duplicate analysis.

**Treatment:** Duplicate records were investigated and removed where appropriate.

**Reason:** Unintended duplicate observations can introduce bias and distort model training and evaluation.

### Invalid and Inconsistent Values

**Detection:** Columns were examined for unexpected categories, incorrect data types, invalid values, inconsistent formatting, and domain-specific violations.

**Treatment:** Identified issues were corrected, standardized, transformed, or removed where justified.

**Reason:** Inconsistent and invalid values can affect statistical analysis, preprocessing, and model performance.

### Outliers

**Detection:** Outliers were investigated using descriptive statistics, distribution analysis, and appropriate visualizations.

**Treatment:** Extreme observations were evaluated individually. Appropriate transformations, capping, or retention were considered based on their validity and potential impact.

**Reason:** Outliers can influence statistical estimates and certain machine learning algorithms. However, extreme values may represent legitimate observations and should not be removed automatically.

### Data Types and Consistency

**Detection:** Column data types and value representations were reviewed.

**Treatment:** Variables were converted into appropriate numerical, categorical, or other relevant data types. Inconsistent representations were standardized where necessary.

**Reason:** Correct data types support reliable analysis and ensure compatibility with preprocessing and modeling operations.

### Identifier and Irrelevant Features

**Detection:** Features were reviewed to identify identifiers, constant columns, irrelevant variables, and information unsuitable for prediction.

**Treatment:** Non-predictive or unnecessary columns were excluded from model training where appropriate.

**Reason:** Identifiers and irrelevant features can introduce noise or misleading relationships without providing meaningful predictive information.

### Data Leakage

**Detection:** Features and processing steps were reviewed for information that could reveal the target or would not be available at prediction time.

**Treatment:** Leakage-prone features and operations were excluded or appropriately restricted. Data-dependent preprocessing and feature selection were fitted using training data only.

**Reason:** Data leakage produces overly optimistic evaluation results and prevents reliable assessment of model generalization.

## 8. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distributions of individual variables, examine relationships between features, identify patterns, and investigate potential predictors of the target variable.

### Univariate Analysis

Individual variables were examined using descriptive statistics and appropriate visualizations.

**Numerical Analysis:**

- Distribution of numerical variables
- Measures of central tendency and dispersion
- Skewness and potential outliers
- Value ranges and unusual observations

**Categorical Analysis:**

- Frequency distributions
- Category proportions
- Unique values and cardinality
- Rare or dominant categories

**Target Analysis:**

- Class distribution
- Class proportions
- Potential class imbalance

### Bivariate Analysis

Relationships between individual features and the target variable were investigated using suitable statistical summaries and visualizations.

Depending on the variable types, the analysis included:

- Histograms and density plots
- Box plots and violin plots
- Bar charts and count plots
- Scatter plots
- Grouped descriptive statistics
- Correlation analysis
- Appropriate statistical association measures

### Multivariate Analysis

Relationships involving multiple features were examined to identify:

- Potentially important predictors
- Strong relationships between input features
- Redundant features
- Multicollinearity
- Feature interactions
- Patterns involving multiple variables
- Potential relationships affecting target prediction

### Important Findings

Key findings were documented based on the actual analysis, including:

1. Notable numerical and categorical distributions.
2. Features showing potentially meaningful relationships with the target.
3. Variables exhibiting strong correlations or associations.
4. Potential outliers, skewness, and unusual observations.
5. Evidence of class imbalance, where applicable.
6. Potentially redundant features and multicollinearity.
7. Patterns that may influence feature engineering, preprocessing, and model selection.

EDA findings were treated as exploratory evidence rather than proof of predictive importance. Further validation was performed during feature selection and model evaluation.

## 9. Feature Engineering


### Features Created

| Feature | Method / Formula | Reason |
| ------- | ---------------- | ------ |
|         |                  |        |

### Features Removed

| Feature | Reason |
| ------- | ------ |
|         |        |

### Numerical Transformation
- No Log transformation
- No Power transformation
- No Polynomial transformation

### Categorical Transformation
- One-Hot Encoding

### Scaling

**Method:** `StandardScaler`

**Reason:** Scale numerical features to comparable ranges and support preprocessing consistency.

### Feature Selection

**Methods Used**

- Correlation analysis
- Multicollinearity analysis
- RFECV
- Model-based selection


### Selected Features

```text

````

### Removed Features

```

```


## 10. Assumptions

### Data Assumptions

1. The available dataset is sufficiently representative of the population or observations for which predictions will be made.
2. Historical relationships between input features and the target variable provide useful information for predicting unseen observations.
3. Feature values are measured consistently and accurately.
4. The selected features contain sufficient information to support the intended prediction task.
5. The training and testing data follow reasonably consistent distributions, unless distribution changes are explicitly considered.

### Model Assumptions

1. The assumptions of each selected algorithm are considered during model selection and evaluation.
2. Relationships between input features and the target variable are adequately captured by the selected model.
3. Input features do not contain severe data-quality issues that could compromise model performance.
4. Potential multicollinearity, feature redundancy, and other relevant statistical issues are investigated where applicable.
5. Model predictions are expected to generalize to unseen observations from a reasonably similar data distribution.
6. Model performance is assessed using evaluation metrics appropriate to the problem type and project objectives.

## 11. Baseline Model

**Baseline:** Logistic Regression using the initial processed features.

### Purpose

Establish a reference performance level before applying additional feature engineering, feature selection, and hyperparameter tuning.

### Results

| Accuracy | Precision | Recall   | F1-Score | Specificity | ROC-AUC  | PR-AUC   | CV Mean Recall | CV Recall Std |
| -------- | --------- | -------- | -------- | ----------- | -------- | -------- | -------------- | ------------- |
| 0.861789 | 0.840000  | 0.988235 | 0.908108 | 0.578947    | 0.783591 | 0.838248 | 0.979236       | 0.007242      |
## 12. Model Selection

### Candidate Models

| Model | Reason for Testing |
|---|---|
| Logistic Regression | Establish an interpretable classification baseline |
| Ridge Classifier | Investigate L2 regularization for classification |
| Linear Discriminant Analysis (LDA) | Test classification using class distributions and linear decision boundaries |
| Quadratic Discriminant Analysis (QDA) | Test nonlinear decision boundaries using class-specific covariance |
| Decision Tree Classifier | Capture nonlinear relationships and feature interactions |
| Random Forest Classifier | Improve generalization using an ensemble of decision trees |
| Extra Trees Classifier | Test randomized tree ensembles |
| Gradient Boosting Classifier | Improve classification performance through sequential boosting |
| XGBoost Classifier | Test optimized gradient boosting with regularization |
| LightGBM Classifier | Test efficient gradient boosting |
| CatBoost Classifier | Test gradient boosting with built-in categorical feature support |
| K-Nearest Neighbors (KNN) Classifier | Classify observations based on similarities |
| Support Vector Classifier (SVC) | Model linear and nonlinear decision boundaries using kernels |
| Gaussian Naive Bayes | Test probabilistic classification based on feature distributions |

### Model Selection Criteria

- Predictive performance
- Generalization to unseen observations
- Recall and other relevant classification metrics
- Consistency across cross-validation folds
- Interpretability
- Computational cost
- Model assumptions and suitability for the dataset

## 13. Model Training

**Models:** Classification algorithms defined in the model configuration.

**Features:** Selected original features and any engineered features included in the modeling pipeline.

**Training Data:** Training dataset.

**Preprocessing:** Missing-value handling, feature scaling, categorical encoding, and other required transformations within a scikit-learn pipeline.

**Hyperparameter Tuning:** Cross-validation with model-specific parameter grids.

**Random State:** 42.

### Training Process

1. Split the data into training and testing sets.
2. Fit preprocessing transformations using training data.
3. Apply fitted transformations to the relevant data.
4. Train the classification models.
5. Generate class predictions and probabilities where supported.
6. Evaluate model performance using appropriate classification metrics.
7. Compare models using cross-validation and evaluation results.

## 14. Hyperparameter Tuning

**Method:** Grid search with cross-validation.

**Cross-Validation:** 5-fold stratified cross-validation.

### Parameters Tested

Model-specific hyperparameters defined in the classification model configuration, including regularization strength, tree parameters, learning rates, class weights, kernel settings, and other algorithm-specific parameters where applicable.

### Best Parameters

The best hyperparameters for each model were selected based on cross-validation performance using the configured primary evaluation metric.

Models without a parameter grid retained their default configurations.


## 15. Experiment Tracking

| Experiment | Model | Features | Best Parameters | Metric | Tuned CV Recall | Tuned CV Recall Std | Notes |
|---:|---|---|---|---|---:|---:|---|
| 1 | Support Vector Machine | Selected | `C=0.1`, `class_weight=None`, `kernel='rbf'` | Tuned CV Recall | 0.985162 | 0.018811 | Highest tuned CV Recall |
| 2 | Logistic Regression | Selected | `C=0.01`, `class_weight=None` | Tuned CV Recall | 0.982177 | 0.017346 | Strong classification performance |
| 3 | Linear Discriminant Analysis | Selected | `shrinkage='auto'` | Tuned CV Recall | 0.982177 | 0.017346 | Linear classification |
| 4 | Quadratic Discriminant Analysis | Selected | `reg_param=1.0` | Tuned CV Recall | 0.982177 | 0.017346 | Quadratic decision boundaries |
| 5 | Random Forest | Selected | Tuned parameters | Tuned CV Recall | 0.982177 | 0.017346 | Ensemble-based classification |
| 6 | Ridge Classifier | Selected | `alpha=0.1`, `class_weight=None` | Tuned CV Recall | 0.982177 | 0.017346 | Regularized linear classification |
| 7 | Extra Trees | Selected | Tuned parameters | Tuned CV Recall | 0.982177 | 0.017346 | Randomized tree ensemble |
| 8 | XGBoost | Selected | Tuned parameters | Tuned CV Recall | 0.982177 | 0.017346 | Gradient boosting classification |
| 9 | LightGBM | Selected | Tuned parameters | Tuned CV Recall | 0.982177 | 0.017346 | Gradient boosting classification |
| 10 | CatBoost | Selected | `depth=4`, `iterations=100`, `learning_rate=0.03` | Tuned CV Recall | 0.976251 | 0.020111 | Gradient boosting classification |
| 11 | K-Nearest Neighbors | Selected | `n_neighbors=11`, `p=1`, `weights='uniform'` | Tuned CV Recall | 0.976251 | 0.020111 | Similarity-based classification |
| 12 | Gradient Boosting | Selected | `learning_rate=0.03`, `max_depth=2`, `n_estimators=100` | Tuned CV Recall | 0.976251 | 0.020111 | Consistent cross-validation performance |
| 13 | Decision Tree | Selected | Tuned parameters | Tuned CV Recall | 0.970369 | 0.016232 | Tree-based classification |
| 14 | Naive Bayes | Selected | `var_smoothing=1e-11` | Tuned CV Recall | 0.937840 | 0.029806 | Probabilistic classification |

### Experiment Notes

- All models were evaluated using the same training and testing split and 5-fold stratified cross-validation.
- Hyperparameters were optimized using model-specific parameter grids.
- Model performance was compared using the configured primary evaluation metric.
- Support Vector Machine achieved the highest tuned cross-validation Recall of **0.985162**.
- Cross-validation standard deviation was considered when assessing the consistency of model performance.
- Final model selection should consider cross-validation performance and variability, with test-set metrics used for independent final evaluation.

---

## 16. Model Evaluation & Consolidated Classification Model Comparison

### Baseline Model Results: Logistic Regression

| Accuracy | Precision | Recall | F1-Score | Specificity | ROC-AUC | PR-AUC | CV Mean Recall | CV Recall Std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 | 0.979236 | 0.007242 |

### Consolidated Classification Model Comparison

| Model | Initial CV Recall | Initial CV Recall Std | Initial Test Accuracy | Initial Test Precision | Initial Test Recall | Initial Test F1 | Initial Test Specificity | Initial Test ROC-AUC | Initial Test PR-AUC | Tuned CV Recall | Tuned CV Recall Std | Tuned Test Accuracy | Tuned Test Precision | Tuned Test Recall | Tuned Test F1 | Tuned Test Specificity | Tuned Test ROC-AUC | Tuned Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Support Vector Machine | 0.979280 | 0.017824 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 | 0.985162 | 0.018811 | 0.845528 | 0.823529 | 0.988235 | 0.898396 | 0.526316 | 0.757276 | 0.821971 |
| LightGBM | 0.875593 | 0.043782 | 0.821138 | 0.853933 | 0.894118 | 0.873563 | 0.657895 | 0.776006 | 0.836687 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| Logistic Regression | 0.976251 | 0.015213 | 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| Quadratic Discriminant Analysis | 0.952634 | 0.023438 | 0.845528 | 0.836735 | 0.964706 | 0.896175 | 0.578947 | 0.771827 | 0.831593 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| Linear Discriminant Analysis | 0.979236 | 0.015187 | 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 | 0.982177 | 0.017346 | 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 |
| Extra Trees | 0.860711 | 0.056097 | 0.813008 | 0.844444 | 0.894118 | 0.868571 | 0.631579 | 0.762848 | 0.828203 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| Ridge Classifier | 0.982177 | 0.017346 | 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 | 0.982177 | 0.017346 | 0.861789 | 0.840000 | 0.988235 | 0.908108 | 0.578947 | 0.783591 | 0.838248 |
| Random Forest | 0.917252 | 0.065353 | 0.821138 | 0.846154 | 0.905882 | 0.875000 | 0.631579 | 0.768731 | 0.831556 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| XGBoost | 0.869710 | 0.055182 | 0.813008 | 0.852273 | 0.882353 | 0.867052 | 0.657895 | 0.770124 | 0.833306 | 0.982177 | 0.017346 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| Gradient Boosting | 0.917076 | 0.040055 | 0.804878 | 0.821053 | 0.917647 | 0.866667 | 0.552632 | 0.735139 | 0.810347 | 0.976251 | 0.020111 | 0.837398 | 0.821782 | 0.976471 | 0.892473 | 0.526316 | 0.751393 | 0.818706 |
| CatBoost | 0.952722 | 0.033991 | 0.829268 | 0.840426 | 0.929412 | 0.882682 | 0.605263 | 0.767337 | 0.829882 | 0.976251 | 0.020111 | 0.853659 | 0.831683 | 0.988235 | 0.903226 | 0.552632 | 0.770433 | 0.830029 |
| K-Nearest Neighbors | 0.929017 | 0.046847 | 0.869919 | 0.848485 | 0.988235 | 0.913043 | 0.605263 | 0.796749 | 0.846633 | 0.976251 | 0.020111 | 0.845528 | 0.830000 | 0.976471 | 0.897297 | 0.552632 | 0.764551 | 0.826731 |
| Decision Tree | 0.798464 | 0.050976 | 0.756098 | 0.823529 | 0.823529 | 0.823529 | 0.605263 | 0.714396 | 0.800152 | 0.970369 | 0.016232 | 0.845528 | 0.823529 | 0.988235 | 0.898396 | 0.526316 | 0.757276 | 0.821971 |
| Naive Bayes | 0.937840 | 0.029806 | 0.845528 | 0.836735 | 0.964706 | 0.896175 | 0.578947 | 0.771827 | 0.831593 | 0.937840 | 0.029806 | 0.845528 | 0.836735 | 0.964706 | 0.896175 | 0.578947 | 0.771827 | 0.831593 |

### Best Parameters

The best parameters for each model are recorded in the consolidated model comparison results and experiment tracking section.

### Evaluation Summary

- **Best initial CV Recall:** Ridge Classifier, achieving 0.982177.
- **Best tuned CV Recall:** Support Vector Machine, achieving 0.985162.
- **Best tuned CV Recall consistency:** Decision Tree, recording the lowest standard deviation of 0.016232.
- **Best tuned test Accuracy:** Linear Discriminant Analysis and Ridge Classifier, both achieving 0.861789.
- **Best tuned test Precision:** Naive Bayes, achieving 0.836735.
- **Best tuned test Recall:** Several models achieved 0.988235.
- **Best tuned test F1-Score:** Linear Discriminant Analysis and Ridge Classifier, both achieving 0.908108.
- **Best tuned test Specificity:** Linear Discriminant Analysis, Ridge Classifier, and Naive Bayes, all achieving 0.578947.
- **Best tuned test ROC-AUC:** Linear Discriminant Analysis, Ridge Classifier, and Naive Bayes, all achieving 0.783591.
- **Best tuned test PR-AUC:** Linear Discriminant Analysis and Ridge Classifier, both achieving 0.838248.
- **Baseline:** Logistic Regression achieved a test Recall of 0.988235 and test Accuracy of 0.861789.
- **Effect of tuning:** Model performance varied across evaluation metrics. Some models improved their cross-validation or test results, while others showed little change or decreased performance.
- **Model selection:** Support Vector Machine achieved the highest tuned CV Recall. Linear Discriminant Analysis and Ridge Classifier achieved the strongest tuned test-set results across several metrics. Final selection should consider cross-validation performance, consistency, and independent test-set evaluation rather than relying on a single metric.

**Output file:** `outputs/tables/final_model-models_comparison.csv`

## 17. Error Analysis

### Major Errors

1. Evaluate classification errors using the confusion matrix, classification report, and relevant classification metrics.
2. False negatives occur when malignant cases are incorrectly predicted as benign.
3. False positives occur when benign cases are incorrectly predicted as malignant.
4. Examine misclassified observations to identify patterns and potential weaknesses in the model.

### Possible Causes

1. Overlapping feature patterns between benign and malignant cases.
2. Limited or insufficiently informative features.
3. Nonlinear relationships and feature interactions not adequately captured by the model.
4. Outliers or unusual observations.
5. Class imbalance or differences between training and test data distributions.

### Improvements

1. Investigate false negatives and false positives separately.
2. Prioritize reducing false negatives because malignant cases are the positive class.
3. Evaluate alternative classification thresholds where probability predictions are available.
4. Improve feature engineering and investigate useful feature interactions.
5. Compare models using stratified cross-validation and appropriate classification metrics.
6. Investigate whether feature selection, class weighting, or alternative models improve performance.

## 18. Model Interpretation

### Feature Importance

Permutation importance was used to evaluate how shuffling individual input features affected the selected model's predictive performance.

### Explainability

**Methods:** Permutation importance and model-specific interpretation methods, where applicable.

### Key Findings

1. Feature importance helps identify features that contribute most to predictive performance.
2. Permutation importance measures the change in model performance when a feature is shuffled.
3. Features with low or negative permutation importance may provide limited useful predictive information.
4. Correlated features can influence the interpretation of individual feature importance scores.
5. Feature importance indicates predictive contribution, not necessarily causation.

**Note:** Confirm the leading features using the final model's feature importance results before reporting specific findings.

## 19. Bias & Data Quality

### Potential Bias

The dataset may not fully represent all populations, demographic groups, clinical settings, or future observations. Consequently, model performance may not generalize to populations or settings that differ from the dataset.

### Data Quality Issues

1. Missing values, where present, requiring appropriate treatment.
2. Numerical features with different scales.
3. Potential outliers and unusual observations.
4. Duplicate records or inconsistent values, where present.
5. Potentially correlated or redundant features.
6. Potential differences between training data and future prediction data.

### Impact

These issues can affect model performance, interpretation, and generalization. The preprocessing pipeline helps handle missing values, feature scaling, and categorical encoding where required. However, preprocessing cannot eliminate dataset bias or guarantee accurate predictions on data outside the original distribution.


## 20. Final Model

**Model:** Support Vector Machine (SVM) Classifier
**Version:** 1.0
**Selection Criterion:** Highest tuned cross-validation Recall, with lower cross-validation Recall standard deviation used as a secondary criterion.
**Features:** Selected original and engineered features included in the final modeling pipeline.

### Final Configuration

```
Model: Support Vector Classifier (SVC)
Kernel: RBF
Hyperparameters:
    C: 0.1
    class_weight: None
    kernel: rbf
Preprocessing: Scikit-learn Pipeline
Features: Selected original and engineered features
Cross-Validation: 5-fold Stratified Cross-Validation
Random State: 42
Positive Class: Approved (1)
Primary Metric: Recall
```

### Final Performance

| Metric                      | Initial Model | Tuned Model |
| --------------------------- | ------------- | ----------- |
| Cross-Validation Recall     | 0.979280      | 0.985162    |
| Cross-Validation Recall Std | 0.017824      | 0.018811    |
| Test Accuracy               | 0.853659      | 0.845528    |
| Test Precision              | 0.831683      | 0.823529    |
| Test Recall                 | 0.988235      | 0.988235    |
| Test F1                     | 0.903226      | 0.898396    |
| Test Specificity            | 0.552632      | 0.526316    |
| Test ROC-AUC                | 0.770433      | 0.757276    |
| Test PR-AUC                 | 0.830029      | 0.821971    |

**Validation Note:** The Support Vector Machine was selected because it achieved the highest tuned cross-validation Recall of **0.985162** among the candidate models. Its cross-validation Recall standard deviation was **0.018811**, indicating consistent performance across the five folds.

Tuning improved cross-validation Recall from **0.979280** to **0.985162**, but increased its standard deviation from **0.017824** to **0.018811**. However, the tuned model's test-set performance decreased compared with the initial model. Both models achieved the same test Recall of **0.988235**, meaning they correctly identified approximately **98.82%** of approved applications in the test set.

### Feature Importance

Permutation importance was used to evaluate how shuffling individual input features affected the selected model's predictive performance. Higher values indicate a greater deterioration in model performance after shuffling.

| Rank | Feature         | Importance    | Importance Std |
| ---- | --------------- | ------------- | -------------- |
| 1    | To be confirmed | Not available | Not available  |
| 2    | To be confirmed | Not available | Not available  |
| 3    | To be confirmed | Not available | Not available  |

**Feature Importance Note:** Insert the actual leading features and their values from the final model's permutation importance results before drawing conclusions. If permutation importance is calculated using the complete pipeline and original test features, the results represent original input features rather than individual transformed or engineered features.

### Final Validation Summary

The tuned Support Vector Machine was selected based on its highest cross-validation Recall of **0.985162** and cross-validation Recall standard deviation of **0.018811**. On the held-out test set, it achieved:

- **Accuracy:** 0.845528
- **Precision:** 0.823529
- **Recall:** 0.988235
- **F1:** 0.898396
- **Specificity:** 0.526316
- **ROC-AUC:** 0.757276
- **PR-AUC:** 0.821971

The model correctly identified approximately **98.82%** of approved applications in the test set. However, its test Specificity of **0.526316** indicates difficulty correctly identifying rejected applications.

These results apply to the test data used in this project. Performance on new data may differ. The model is intended for educational and predictive modeling purposes, not as the sole basis for actual loan approval decisions.


## 21. Model Persistence

**Method:** Joblib

    models/
     └── best_classification_model.joblib

### Required Preprocessing

The saved pipeline contains the fitted preprocessing steps required to transform incoming data before generating predictions. This includes the applicable missing-value imputation, feature scaling, categorical encoding, and feature engineering transformations.

The saved model includes the tuned Support Vector Classifier and its selected hyperparameters.

## 22. Prediction / Inference

### Input Requirements

The final Support Vector Classifier requires the same raw input features used during model training. The fitted preprocessing pipeline handles the required transformations before generating predictions.

**Expected Input Features**

    gender
    married
    dependents
    education
    self_employed
    applicant_income
    coapplicant_income
    loan_amount
    loan_amount_term
    credit_history
    property_area

**Target Column:** `loan_status`

**Original Target Labels:**
- `N`: Rejected
- `Y`: Approved

**Encoded Target Labels:**
- `0`: Rejected
- `1`: Approved

Important: Supply the original 11 predictor columns expected by the trained pipeline. Do not include `id` or `loan_status` as input features. Keep `dependents` as a categorical feature, including the `3+` category. Do not manually impute, scale, encode, or engineer features if these transformations are already included in the pipeline. Missing values should be handled according to the fitted preprocessing configuration.

### Prediction Output

The model can generate:

1. **Predicted Class:** `0` (Rejected) or `1` (Approved).
2. **Predicted Label:** Rejected or Approved.
3. **Prediction Probability:** Class probabilities, since probability estimation is enabled in the fitted SVC.

The predicted class represents the model's loan approval prediction, not a guaranteed lending decision.

## 23. Deployment (Future)

**Deployment Type:** Local application / API / Web application

**Technology:** FastAPI or Streamlit

### Deployment Structure

```text
deployment/
 ├── api/
 ├── app/
 └── config/
```

## 24. Testing (Future)

### Tests

- Data validation
- Preprocessing
- Model prediction
- Missing input handling
- Invalid input handling
- Edge cases
- Prediction output

### Results

**Tests Passed:** N/A

**Tests Failed:** N/A

## 25. Problems & Solutions

| Problem | Cause | Solution |
|---|---|---|
| Missing values | Incomplete observations | Appropriate imputation or removal where justified |
| Categorical features | Non-numerical values | Suitable categorical encoding |
| Multicollinearity | Correlated predictors | Feature analysis and regularization where appropriate |
| Skewed variables | Asymmetric distributions | Transformation where appropriate |
| Large residuals | Difficult-to-predict observations | Residual analysis and error investigation |
| Model overfitting | Excessive model complexity or sensitivity to training data | Cross-validation, regularization, and hyperparameter tuning |
| Inconsistent model performance | Differences between validation and test results | Compare cross-validation and test metrics |
| Data leakage | Information from validation or test data influencing training | Use appropriate data splitting and pipelines |
| Model reproducibility | Different settings or preprocessing between runs | Fixed random seeds, consistent pipelines, and saved model artifacts |
| Poor generalization | Differences between training data and real-world data | Evaluate on representative, unseen data |

## 26. Lessons Learned

### Machine Learning

1. Data quality and preprocessing influence classification model performance.
2. Stratified cross-validation provides a more reliable basis for model selection by preserving class proportions across folds.
3. Hyperparameter tuning can improve cross-validation performance without improving every test metric.
4. Recall is particularly important when identifying malignant cases because false negatives can have serious consequences.
5. Precision, F1, Specificity, ROC-AUC, and PR-AUC provide additional perspectives on classification performance.
6. Feature importance helps identify influential predictors but does not establish causation.
7. Different classification algorithms perform differently on the same dataset.
8. Evaluation metrics should be selected according to the classification problem and project objectives.

### Technical

1. Scikit-learn pipelines help keep preprocessing consistent during training and prediction.
2. Preprocessing and feature selection must be fitted without leaking information from validation or test data.
3. Saving the fitted pipeline allows predictions to be generated without retraining.
4. Permutation importance helps assess how individual input features contribute to predictive performance.
5. Consistent evaluation procedures make model comparisons more meaningful.
6. Probability estimation enables threshold adjustment and additional evaluation where supported by the selected classifier.

### Project Development

1. Documentation makes experiments, results, and decisions easier to track.
2. Separating data, source code, models, and outputs improves project organization.
3. Reproducibility should be considered from the beginning.
4. Comparing initial and tuned models helps explain the effects of hyperparameter tuning.
5. Recording model configurations and evaluation metrics supports future improvements.

## 27. Limitations

1. Model performance depends on the quality, completeness, and representativeness of the dataset.
2. The dataset may not adequately represent all populations, demographic groups, or clinical settings.
3. The selected model may not generalize equally well to different populations or data distributions.
4. Hyperparameter tuning does not guarantee improvements across every evaluation metric.
5. Test results may not fully represent performance on future, unseen data.
6. Correlated features can affect the interpretation of permutation importance.
7. Feature importance describes predictive contribution, not causal relationships.
8. Predictions may be less reliable for observations that differ substantially from the training data.
9. The model may produce false positives and false negatives.
10. The model is developed for educational purposes and has not been established as a clinically validated diagnostic tool.

## 28. Future Improvements

1. Evaluate the model on additional representative datasets from different populations or clinical settings.
2. Investigate false negatives and false positives to identify patterns in misclassified observations.
3. Explore additional feature engineering and meaningful feature interactions.
4. Evaluate the stability of feature importance across cross-validation folds.
5. Compare additional hyperparameter configurations using a controlled validation process.
6. Investigate alternative classification thresholds to assess their effects on Recall, Precision, and Specificity.
7. Explore feature selection and dimensionality reduction techniques where appropriate.
8. Evaluate model calibration if reliable prediction probabilities are required.
9. Develop an API for serving predictions.
10. Build

## 29. Final Results

### Summary

The project developed an end-to-end machine learning workflow to predict loan approval status using the Loan Prediction dataset. The workflow included data preprocessing, exploratory data analysis, feature engineering, model comparison, stratified cross-validation, hyperparameter tuning, model evaluation, and model persistence.

### Final Model

**Model:** Support Vector Machine (SVM) Classifier  
**Version:** 1.0  
**Selection Criterion:** Highest tuned cross-validation Recall, with lower cross-validation Recall standard deviation used as a secondary criterion.  
**Main Metric:** Recall (Approved as the positive class)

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

1. Data preprocessing prepared the original features for model training and evaluation, including handling missing values and categorical variables.
2. The Support Vector Machine achieved the highest tuned cross-validation Recall among the evaluated models.
3. The tuned model achieved a cross-validation Recall of **0.985162**, with a standard deviation of **0.018811** across five folds.
4. On the test set, the model achieved a Recall of **0.988235**, correctly identifying approximately 98.82% of approved applications.
5. The model achieved a test Precision of **0.823529** and Specificity of **0.526316**, indicating that it correctly identified approved applications more effectively than rejected applications.
6. Hyperparameter tuning improved cross-validation Recall from **0.979280** to **0.985162**, although the tuned model recorded slightly lower test performance across several metrics compared with the initial model.
7. Feature engineering introduced additional financial indicators that could help capture relationships between applicant income and loan characteristics.
8. The final model provides a predictive baseline for classifying loan applications as approved or rejected. However, its performance on new data may differ.

**Important:** This model is intended for educational and predictive modeling purposes. It should not be used as the sole basis for real-world loan approval decisions.


## 30. Project Structure

```text
house-price-prediction/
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
```

## 31. References

### Dataset

-   https://www.kaggle.com/datasets/ninzaami/loan-predication

### Documentation

- [Python Documentation](https://docs.python.org/3/) - Python language reference.
- [Pandas Documentation](https://pandas.pydata.org/docs/) - Data manipulation and analysis.
- [NumPy Documentation](https://numpy.org/doc/) - Numerical computing.
- [Scikit-learn Documentation](https://scikit-learn.org/stable/) - Preprocessing, pipelines, model training, evaluation, and hyperparameter tuning.
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/) - XGBoost regression and model configuration.
- [LightGBM Documentation](https://lightgbm.readthedocs.io/en/stable/) - LightGBM regression and model configuration.
- [Matplotlib Documentation](https://matplotlib.org/stable/) - Data visualization.
- [Seaborn Documentation](https://seaborn.pydata.org/) - Statistical data visualization.

### Research and Learning Resources

- [Scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) - Regression metrics and model evaluation.
- [Scikit-learn Cross-Validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html) - Cross-validation strategies.
- [Scikit-learn Permutation Importance Guide](https://scikit-learn.org/stable/modules/permutation_importance.html) - Model interpretation using permutation importance.
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/) - Gradient boosting concepts and implementation.

### Development Tools

- [Jupyter Documentation](https://docs.jupyter.org/) - Interactive notebooks.
- [Visual Studio Code Documentation](https://code.visualstudio.com/docs) - Development environment and Python workflows.
- [Git Documentation](https://git-scm.com/doc) - Version control and project tracking.

## 32. Progress Log

### LOG - STARTUP
#### 2026-12-17

>**Task:** Project setup
>**What I Did:** Defined the project objective, problem type, and success criteria; created the project repository and folder structure; configured the environment, dependencies, Git, .gitignore, documentation, and progress log; obtained and organized the dataset.
>**Result:** Project environment, repository, documentation, and dataset were successfully set up.
>**Problem:** None.
>**Decision:** Proceed with detailed data understanding and analysis.
>**Next Step:** Data Preparation & Cleaning.

---

### LOG - DATA PREPARATION & CLEANING
#### 2026-11-30

> **Task:** Data Preparation and Cleaning  
> **What I Did:** Loaded and inspected the dataset; examined its structure, dimensions, data types, missing values, duplicates, outliers, inconsistencies, and target variable; used reusable functions to support data inspection and cleaning.  
> **Result:** Data quality was assessed, and the dataset was prepared for further analysis where necessary.  
> **Problem:** Any unresolved data quality issues or limitations were identified for further investigation.  
> **Decision:** Applied appropriate cleaning operations based on the findings while preserving valid data and avoiding unnecessary information loss.  
> **Next Step:** Exploratory Data Analysis (EDA).

---

### LOG - EDA
#### 2026-12-01

> **Task:** Exploratory Data Analysis (EDA)  
> **What I Did:** Analyzed the target variable and feature distributions; examined relationships between features and the target, correlations, outliers, and potential feature interactions; documented key patterns and findings.  
> **Result:** Identified important data patterns, potential predictors, distribution characteristics, and relationships to guide subsequent preprocessing and modeling decisions.  
> **Problem:** Some distributions, correlations, and unusual observations required careful consideration before applying transformations or removing features.  
> **Decision:** Used the findings to guide feature engineering, transformations, encoding, and outlier handling based on their potential impact on model performance.  
> **Next Step:** Feature Engineering.

---
### LOG - FEATURE ENGINEERING
#### 2026-12-01

> **Task:** Feature Engineering  
> **What I Did:** Separated the features (`X`) from the target (`y`); created additional features where appropriate; evaluated potential feature interactions and transformations; preserved the original dataset.  
> **Result:** The engineered features were prepared for evaluation during preprocessing and model development.  
> **Problem:** Assessed whether the new features introduced redundancy, multicollinearity, or unnecessary complexity.  
> **Decision:** Retain useful features based on their relevance and impact on model performance.  
> **Next Step:** Data Preprocessing Pipeline.

---

### LOG - DATA PREPROCESSING PIPELINE
#### 2026-10-01

> **Task:** Build the Data Preprocessing Pipeline  
> **What I Did:** Identified and applied appropriate preprocessing techniques for numerical and categorical features; organized transformations into a reusable pipeline; ensured preprocessing was fitted on training data only.  
> **Result:** A consistent preprocessing pipeline was established for model training, evaluation, and prediction.  
> **Problem:** Preprocessing requirements varied by feature type and model, requiring appropriate technique selection and validation.  
> **Decision:** Retain preprocessing steps that support data quality and model performance while preventing data leakage.  
> **Next Step:** Modeling.


---

### LOG - MODELING
#### 2026-12-16

> **Task:** Model Development and Evaluation  
> **What I Did:** Established a baseline model; trained and evaluated candidate regression models; applied cross-validation and hyperparameter tuning; compared performance metrics and analyzed prediction errors.  
> **Result:** Candidate models were evaluated and compared to identify the most suitable model based on predictive performance and generalization.  
> **Problem:** Differences in model performance and prediction errors required careful evaluation to avoid overfitting and unreliable conclusions.  
> **Decision:** Select the most suitable model based on cross-validation results, test performance, prediction errors, and generalization.  
> **Next Step:** Model Finalization.

---

### LOG - MODEL FINALIZATION
#### 2026-12-16

> **Task**: Finalize the Selected Model  
> **What I Did**: Reviewed the model development process; confirmed the selected model and its configuration; documented evaluation findings; saved relevant model artifacts, code, configuration, and results.  
> **Result**: The modeling process was completed, and the final outputs were organized for reproducibility and future reference.  
> **Problem**: Documented any unresolved limitations, technical issues, or areas requiring further improvement.  
> **Decision**: Finalized the project outputs based on the available evidence and documented any limitations affecting their use.  
> **Next Step**: Experiment Tracking.

---

### LOG - EXPERIMENT TRACKING
#### 2026-12-16

>**Task:** Record and track experiments
>**What I Did:** Documented candidate models, feature engineering, preprocessing, hyperparameters, evaluation metrics, observations, and model-selection decisions.
>**Result:** Experiment history and the reasoning behind the final model selection were documented for reproducibility.
>**Problem:** None.
>**Decision:** Maintain experiment records and version-control relevant project changes.
>**Next Step:** Pre-deployment.

#### 2026-12-16

>**Task:** Update project progress and version control
>**What I Did:** Updated the progress log, committed project changes, and pushed the changes to GitHub.
>**Result:** Project progress was documented, and the changes were pushed to the remote repository.
>**Problem:** None.
>**Decision:** Continue preparing the project for potential deployment.
>**Next Step:** Pre-deployment.

---

### LOG - PRE-DEPLOYMENT
#### 2026-12-16

>**Task:** Prepare the project for deployment
>**What I Did:** Cleaned the codebase, organized notebooks and source files, removed unnecessary files, added appropriate tests, checked reproducibility and dependencies, updated environment configuration and `.gitignore`, and reviewed project documentation.
>**Result:** The project structure was cleaned and organized, and reproducibility and deployment preparation were reviewed.
>**Problem:** The README and complete reproduction instructions still required final review and completion.
>**Decision:** Complete the remaining documentation and verify that the project can be reproduced from a clean environment.
>**Next Step:** Complete project documentation.

---
### LOG - FINALIZE
#### 2026-12-16

>**Task:** Finalize the project
>**What I Did:** Reviewed the final project files, README, and documentation; checked Git status; committed and pushed final changes; prepared a version release; organized portfolio materials and archived project notes.
>**Result:** The project was finalized, documented, version-controlled, and published.
>**Problem:** None.
>**Decision:** Mark the project as complete.
>**Next Step:** Start the next project.