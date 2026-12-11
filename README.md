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
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   │
│   └── processed/
│       ├── clean_train.csv
│       ├── clean_test.csv
│       └── decision_tree_submission.csv
│
├── notebooks/
│   ├── decision_tree.ipynb
│   └── knn.ipynb
│
├── src/
|      ├── __init__.py
│   ├── data/
|   |   ├── __init__.py
│   │   ├── load_data.py
│   │   └── preprocess.py
│   │
│   └── models/
|       ├── __init__.py
│       ├── train_decision_tree.py
│       └── evaluate_model.py
│
├── main.py
├── requirements.txt
└── README.md
```

## How to Run the Project

This project can be executed in two ways: using Ubuntu Terminal or JupyterLab.

### 1. Running with Ubuntu

**Step 1: Clone the repository**

```bash
git clone https://github.com/USERNAME/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

Replace `USERNAME` with your GitHub username.

**Step 2: Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the project**

```bash
python -u main.py
```

The script automatically performs the following steps:

1. Loads the training and testing datasets.
2. Preprocesses the data.
3. Saves the processed datasets.
4. Prepares features for model training.
5. Splits the training data into training and validation sets.
6. Trains and evaluates a baseline Decision Tree model.
7. Performs hyperparameter tuning.
8. Trains the final Decision Tree model.
9. Generates predictions for the test dataset.
10. Saves the final submission file.

The output files are saved in:

```text
data/processed/
├── cleaned_train.csv
├── cleaned_test.csv
└── decision_tree_submission.csv
```

### 2. Running with JupyterLab

JupyterLab allows you to execute the notebooks interactively and explore the data analysis and modeling process step by step.

**Step 1: Clone the repository**

```bash
git clone https://github.com/USERNAME/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

**Step 2: Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Start JupyterLab**

```bash
jupyter lab
```

JupyterLab will open in your web browser.

**Step 5: Open a notebook**

Navigate to the `notebooks/` directory and open the notebook you want to run:

- `decision_tree.ipynb` – Decision Tree model development and evaluation.
- `knn.ipynb` – K-Nearest Neighbors model development and evaluation.

Run the notebook cells sequentially from top to bottom.

**Note:** Make sure the required datasets are available in the `data/raw/` directory before running the notebooks.

### Requirements

- Python 3.10 or later
- Ubuntu or another compatible operating system
- Required Python packages listed in `requirements.txt`
- Training and testing datasets (`train.csv` and `test.csv`)


## Future Improvements

- Experiment with additional classification algorithms such as K-Nearest Neighbors and Random Forest.
- Explore more feature engineering techniques.
- Compare model performance using additional evaluation metrics.
- Improve generalization through cross-validation and hyperparameter optimization.
- Investigate feature importance to better understand customer churn behavior.
