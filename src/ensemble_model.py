import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from xgboost import XGBClassifier


def train_ensemble(X_train, y_train, preprocessor):

    print("\n" + "=" * 50)
    print("TWO-MODEL ENSEMBLE EXPERIMENT")
    print("=" * 50)

    logistic_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    xgboost_model = XGBClassifier(
        n_estimators=300,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.9,
        min_child_weight=1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    ensemble = VotingClassifier(
        estimators=[
            ("logistic", logistic_model),
            ("xgboost", xgboost_model)
        ],
        voting="soft"
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", ensemble)
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision"
    }

    print("\nTraining Weighted Logistic + Tuned XGBoost...")

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    results = {
        "Model": "Logistic + XGBoost Ensemble",
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "ROC-AUC": scores["test_roc_auc"].mean(),
        "PR-AUC": scores["test_pr_auc"].mean()
    }

    results_df = pd.DataFrame([results])

    print("\n" + "=" * 50)
    print("ENSEMBLE RESULTS")
    print("=" * 50)

    print(
        results_df
        .round(4)
        .to_string(index=False)
    )

    return results_df, pipeline