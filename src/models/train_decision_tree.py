import pandas as pd

from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def create_preprocessor(X):
    """
    Create preprocessing pipelines for numerical
    and categorical features.
    """

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return preprocessor


def train_baseline_model(X_train, y_train):
    """
    Train the baseline Decision Tree model.
    Matches the initial model in the notebook.
    """

    preprocessor = create_preprocessor(X_train)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model


def tune_decision_tree(X, y):
    """
    Search for the best Decision Tree hyperparameters
    using validation ROC-AUC.
    """

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = create_preprocessor(X)

    param_grid = {
        "max_depth": [5, 7, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10, 15, 20],
        "min_samples_leaf": [1, 3, 5, 7, 9, 11, 13]
    }

    results = []

    from sklearn.metrics import roc_auc_score

    for params in ParameterGrid(param_grid):

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                random_state=42,
                **params
            ))
        ])

        model.fit(X_train, y_train)

        predictions = model.predict_proba(X_valid)[:, 1]

        score = roc_auc_score(y_valid, predictions)

        results.append({
            **params,
            "ROC_AUC": score
        })

    results_df = (
        pd.DataFrame(results)
        .sort_values(
            by="ROC_AUC",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print("Top 10 hyperparameter combinations:")
    print(results_df.head(10))

    return results_df



def train_final_model(X, y, results_df):
    """
    Train the final Decision Tree model using the
    hyperparameters with the highest validation ROC-AUC.

    Parameters
    ----------
    X : pandas.DataFrame
        Full training feature dataset.

    y : pandas.Series
        Training target variable.

    results_df : pandas.DataFrame
        Hyperparameter tuning results containing
        max_depth, min_samples_split, min_samples_leaf,
        and ROC_AUC.

    Returns
    -------
    model : sklearn.pipeline.Pipeline
        Final trained Decision Tree pipeline.
    """

    # Select the hyperparameter combination with the highest ROC-AUC
    best_params = results_df.loc[
        results_df["ROC_AUC"].idxmax()
    ]

    max_depth = best_params["max_depth"]
    min_samples_split = int(best_params["min_samples_split"])
    min_samples_leaf = int(best_params["min_samples_leaf"])

    # Convert NaN back to None (unlimited depth)
    if pd.isna(max_depth):
        max_depth = None
    else:
        max_depth = int(max_depth)

    print("\nBest hyperparameters selected:")
    print(f"ROC-AUC: {best_params['ROC_AUC']:.5f}")
    print(f"max_depth: {max_depth}")
    print(f"min_samples_split: {min_samples_split}")
    print(f"min_samples_leaf: {min_samples_leaf}")

    # Create preprocessing pipeline
    preprocessor = create_preprocessor(X)

    # Build final model using the best hyperparameters
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        ))
    ])

    # Train using the entire training dataset
    model.fit(X, y)

    return model


    return model
