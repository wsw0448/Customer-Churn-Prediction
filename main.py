from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.models.train_decision_tree import (
    tune_decision_tree,
    train_final_model
)
from src.models.evaluate_model import evaluate_model

from sklearn.model_selection import train_test_split

import pandas as pd


def main():
    # 1. Load datasets
    train, test = load_data(
        "data/raw/train.csv",
        "data/raw/test.csv"
    )

    # 2. Preprocess datasets
    train = preprocess_data(train)
    test = preprocess_data(test)

    # 3. Separate features and target
    drop_cols = ["CustomerID", "Churn", "Customer Status"]

    X = train.drop(columns=drop_cols, errors="ignore")
    y = train["Churn"]

    X_test = test.drop(
        columns=["CustomerID", "Customer Status"],
        errors="ignore"
    )

    X_test = X_test[X.columns]

    # 4. Split data for evaluation
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Tune hyperparameters
    results_df = tune_decision_tree(X, y)

    # 6. Evaluate a model using the selected parameters
    model = train_final_model(X_train, y_train)
    evaluate_model(model, X_valid, y_valid)

    # 7. Train final model using all training data
    final_model = train_final_model(X, y)

    # 8. Predict test data
    predictions = final_model.predict_proba(X_test)[:, 1]

    # 9. Create submission
    submission = pd.DataFrame({
        "CustomerID": test["CustomerID"],
        "Churn": predictions
    })

    submission.to_csv(
        "data/processed/decision_tree_submission.csv",
        index=False
    )

    print("Submission saved successfully!")


if __name__ == "__main__":
    main()
