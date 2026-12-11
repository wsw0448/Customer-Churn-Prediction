# Customer Churn Prediction

## Overview

This project focuses on predicting customer churn using machine learning classification models.

Customer churn refers to customers who stop using a company's products or services. The goal of this project is to identify customers who are likely to churn based on their demographic information, subscription details, payment behavior, and service usage patterns.

The project explores data preprocessing, feature engineering, model training, hyperparameter tuning, and model evaluation to develop a reliable churn prediction model.

## Dataset

The dataset contains customer information and behavioral data.

The target variable is `Churn`:
- `0`: Customer did not churn.
- `1`: Customer churned.

The dataset includes features such as:

- Customer demographics: Age, Gender
- Subscription information: Tenure, Subscription Type, Contract Length
- Customer activity: Usage Frequency, Last Interaction
- Payment information: Payment Delay, Total Spend
- Customer support: Support Calls

Additional date-related features include `Last Due Date` and `Last Payment Date`.

`CustomerID` is retained for identifying customers in the final submission but is excluded from model training.

`Customer Status` is excluded from the feature set to prevent potential data leakage.

## Project Workflow

### 1. Data Loading and Exploration

- Load training and test datasets using Pandas.
- Examine dataset dimensions and feature information.
- Explore numerical and categorical variables.
- Inspect missing values and data distributions.

### 2. Data Preprocessing

Several preprocessing steps are applied to prepare the dataset for machine learning.

- Convert `"none"` values in `Support Calls` to `0`.
- Convert `Support Calls` into a numerical feature.
- Calculate payment delay using `Last Payment Date` and `Last Due Date` to fill missing `Payment Delay` values.
- Handle missing numerical values using median imputation.
- Handle missing categorical values using most frequent value imputation.
- Apply One-Hot Encoding to categorical features.
- Remove `CustomerID` and `Customer Status` from model features.

### 3. Model Training

A Decision Tree Classifier is used to predict customer churn.

The model is trained using a preprocessing pipeline that combines numerical and categorical transformations.

### 4. Hyperparameter Tuning

`ParameterGrid` is used to evaluate different combinations of Decision Tree hyperparameters.

The following parameters are explored:

| Hyperparameter | Values |
|---|---|
| `max_depth` | 5, 7, 10, 15, 20, None |
| `min_samples_split` | 2, 5, 10, 15, 20 |
| `min_samples_leaf` | 1, 3, 5, 7, 9, 11, 13 |

A total of 210 parameter combinations are evaluated using validation ROC AUC.

### 5. Model Evaluation

The model is evaluated using the ROC AUC (Area Under the Receiver Operating Characteristic Curve) metric.

ROC AUC measures the model's ability to distinguish between customers who churn and customers who do not.

A higher ROC AUC score indicates better classification performance.

### 6. Prediction and Submission

After selecting the hyperparameters, the final model is trained using the entire training dataset.

The model generates churn probabilities for every customer in the test dataset.

The predictions are saved as a CSV file:

`decision_tree_submission.csv`

The submission file contains:
- `CustomerID`: Customer identifier.
- `Churn`: Predicted probability of customer churn.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- JupyterLab

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── notebooks/
│   └── decision_tree.ipynb
│
├── submissions/
│   └── decision_tree_submission.csv
│
├── README.md
└── requirements.txt
```

## How to Run

1. Clone the repository:

```bash
git clone <repository-url>
cd Customer-Churn-Prediction
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Place the dataset files in the `data/` directory.

4. Open the Jupyter Notebook:

```bash
jupyter lab
```

5. Open and execute `decision_tree.ipynb` to reproduce the preprocessing, model training, evaluation, and prediction steps.

## Future Improvements

- Experiment with additional classification algorithms such as K-Nearest Neighbors and Random Forest.
- Explore more feature engineering techniques.
- Compare model performance using additional evaluation metrics.
- Improve generalization through cross-validation and hyperparameter optimization.
- Investigate feature importance to better understand customer churn behavior.
