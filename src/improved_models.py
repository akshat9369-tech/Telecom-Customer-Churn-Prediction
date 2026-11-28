import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def train_weighted_models(X_train, y_train, preprocessor):

    print("\n" + "=" * 50)
    print("CLASS WEIGHT MODEL EXPERIMENT")
    print("=" * 50)

    # Models with class weights
    # class_weight="balanced" gives more importance
    # to the minority class (Churn = 1)

    models = {

        "Weighted Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Weighted Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42
        ),

        "Weighted RBF-SVM": SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=42
        )
    }

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Metrics used for evaluation
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision"
    }

    results = []

    # Train and evaluate each model
    for name, model in models.items():

        print(f"\nTraining: {name}")

        # Preprocessing and model are kept
        # together to prevent data leakage
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        # Perform 5-fold cross-validation
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        # Store average results from 5 folds
        results.append({

            "Model": name,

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
        })

    # Convert results into dataframe
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 50)
    print("CLASS WEIGHT RESULTS")
    print("=" * 50)

    print(
        results_df
        .round(4)
        .to_string(index=False)
    )

    return results_df