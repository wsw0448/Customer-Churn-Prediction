from sklearn.metrics import roc_auc_score


def evaluate_model(model, X_valid, y_valid):
    """
    Evaluate the Decision Tree model using ROC-AUC.
    """

    y_pred_proba = model.predict_proba(X_valid)[:, 1]

    score = roc_auc_score(y_valid, y_pred_proba)

    print(f"Decision Tree ROC-AUC: {score:.5f}")

    return score
