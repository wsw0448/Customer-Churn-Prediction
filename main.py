import os
import pandas as pd

from sklearn.model_selection import train_test_split

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data

from src.models.train_decision_tree import (
    train_baseline_model,
    tune_decision_tree,
    train_final_model
)

from src.models.evaluate_model import evaluate_model


def main():

    # 1. Load datasets
    train, test = load_data(
        "data/raw/train.csv",
        "data/raw/test.csv"
    )

    # 2. Preprocess datasets
    train_clean = preprocess_data(train)
    test_clean = preprocess_data(test)

    # 3. Save cleaned datasets
    os.makedirs("data/processed", exist_ok=True)

    train_clean.to_csv(
        "data/processed/cleaned_train.csv",
        index=False
    )

    test_clean.to_csv(
        "data/processed/cleaned_test.csv",
        index=False
    )

    # 4. Separate features and target
    X = train_clean.drop(
        columns=["Churn", "CustomerID", "Customer Status"],
        errors="ignore"
    )

    y = train_clean["Churn"]

    X_test = test_clean.drop(
        columns=["CustomerID", "Customer Status"],
        errors="ignore"
    )

    X_test = X_test[X.columns]

    # 5. Split training and validation data
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 6. Train baseline model
    baseline_model = train_baseline_model(X_train, y_train)

    # 7. Evaluate baseline model
    evaluate_model(
        baseline_model,
        X_valid,
        y_valid
    )

    # 8. Tune hyperparameters
    results_df = tune_decision_tree(X, y)

    # 9. Train final model using all training data
    final_model = train_final_model(X, y)

    # 10. Generate test predictions
    test_predictions = final_model.predict_proba(X_test)[:, 1]

    # 11. Create submission
    submission = pd.DataFrame({
        "CustomerID": test["CustomerID"],
        "Churn": test_predictions
    })

    submission.to_csv(
        "data/processed/decision_tree_submission.csv",
        index=False
    )

    print("\nSubmission saved successfully!")
    print("Submission shape:", submission.shape)
    print(submission.head())

    print("\nPrediction statistics:")
    print(submission["Churn"].describe())


if __name__ == "__main__":
    main()
