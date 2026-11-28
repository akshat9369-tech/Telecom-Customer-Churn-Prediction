from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


def tune_xgboost(X_train, y_train, preprocessor):

    print("\n" + "=" * 50)
    print("XGBOOST HYPERPARAMETER TUNING")
    print("=" * 50)

    model = XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    parameters = {
        "model__n_estimators": [
            100, 200, 300, 400
        ],

        "model__max_depth": [
            2, 3, 4, 5, 6
        ],

        "model__learning_rate": [
            0.01, 0.03, 0.05, 0.1
        ],

        "model__subsample": [
            0.7, 0.8, 0.9, 1.0
        ],

        "model__colsample_bytree": [
            0.7, 0.8, 0.9, 1.0
        ],

        "model__min_child_weight": [
            1, 3, 5
        ]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    print("\nSearching for best parameters...")

    search.fit(
        X_train,
        y_train
    )

    print("\nBest Parameters:")

    for parameter, value in search.best_params_.items():
        print(parameter, "=", value)

    print(
        "\nBest Cross-Validation PR-AUC:",
        round(search.best_score_, 4)
    )

    return search.best_estimator_, search.best_params_