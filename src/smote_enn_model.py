import pandas as pd

from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate


def train_smote_enn_svm(X_train, y_train, preprocessor):

    print("\n" + "=" * 50)
    print("SMOTE-ENN + RBF-SVM EXPERIMENT")
    print("=" * 50)

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision"
    }

    # Pipeline:
    # preprocessing -> SMOTE-ENN -> RBF-SVM
    pipeline = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),

        (
            "smote_enn",
            SMOTEENN(
                random_state=42
            )
        ),

        (
            "model",
            SVC(
                kernel="rbf",
                random_state=42
            )
        )
    ])

    print("\nTraining SMOTE-ENN + RBF-SVM...")

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    results = {
        "Model": "SMOTE-ENN + RBF-SVM",

        "Accuracy":
            scores["test_accuracy"].mean(),

        "Precision":
            scores["test_precision"].mean(),

        "Recall":
            scores["test_recall"].mean(),

        "F1":
            scores["test_f1"].mean(),

        "ROC-AUC":
            scores["test_roc_auc"].mean(),

        "PR-AUC":
            scores["test_pr_auc"].mean()
    }

    results_df = pd.DataFrame([results])

    print("\n" + "=" * 50)
    print("SMOTE-ENN RESULTS")
    print("=" * 50)

    print(
        results_df
        .round(4)
        .to_string(index=False)
    )

    return results_df