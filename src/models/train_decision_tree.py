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


def train_final_model(X, y):
    """
    Train the final Decision Tree model
    using the selected hyperparameters.
    """

    preprocessor = create_preprocessor(X)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=13,
            random_state=42
        ))
    ])

    model.fit(X, y)

    return model
