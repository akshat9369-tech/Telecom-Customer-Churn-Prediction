import pandas as pd

from src.feature_engineering import create_features
from src.preprocessing import prepare_data
from src.baseline_models import train_baseline_models
from src.improved_models import train_weighted_models
from src.smote_enn_model import train_smote_enn_svm
from src.xgboost_model import train_xgboost
from src.model_tuning import tune_xgboost
from src.ensemble_model import train_ensemble
from src.threshold_tuning import tune_threshold
from src.final_evaluation import evaluate_final_model
from src.explainability import explain_model


print("=" * 60)
print("TELECOM CUSTOMER CHURN PREDICTION")
print("=" * 60)


print("\nSTEP 1: LOADING DATASET")

df = pd.read_csv(
    "data/telco_churn_project_clean.csv"
)

print("Dataset loaded successfully.")
print("Dataset Shape:", df.shape)


print("\n" + "=" * 60)
print("STEP 2: DATA INSPECTION")
print("=" * 60)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")

print(
    (
        df["Churn"]
        .value_counts(normalize=True)
        * 100
    ).round(2)
)


print("\n" + "=" * 60)
print("STEP 3: DATA CLEANING")
print("=" * 60)

median_total_charges = df["TotalCharges"].median()

df["TotalCharges"] = (
    df["TotalCharges"]
    .fillna(median_total_charges)
)

print(
    "\nMedian used for TotalCharges:",
    round(median_total_charges, 2)
)

print(
    "Total Missing Values After Cleaning:",
    df.isnull().sum().sum()
)


print("\n" + "=" * 60)
print("STEP 4: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

churn_rate = df["Churn"].mean() * 100

print(
    f"Overall Churn Rate: "
    f"{churn_rate:.2f}%"
)


print("\n" + "=" * 60)
print("STEP 5: PREPARING BASELINE DATA")
print("=" * 60)

(
    X_train_base,
    X_test_base,
    y_train_base,
    y_test_base,
    preprocessor_base
) = prepare_data(df)


print("\n" + "=" * 60)
print("STEP 6: BASELINE MODEL EXPERIMENT")
print("=" * 60)

baseline_results = train_baseline_models(
    X_train_base,
    y_train_base,
    preprocessor_base
)


print("\n" + "=" * 60)
print("STEP 7: FEATURE ENGINEERING")
print("=" * 60)

df_improved = create_features(df)

print(
    "Original number of features:",
    df.shape[1] - 1
)

print(
    "Features after engineering:",
    df_improved.shape[1] - 1
)

new_features = [
    column
    for column in df_improved.columns
    if column not in df.columns
]

print("\nNew Features:")
print(new_features)


print("\n" + "=" * 60)
print("STEP 8: PREPARING IMPROVED DATA")
print("=" * 60)

(
    X_train_imp,
    X_test_imp,
    y_train_imp,
    y_test_imp,
    preprocessor_imp
) = prepare_data(df_improved)


print("\n" + "=" * 60)
print("STEP 9: CLASS WEIGHT EXPERIMENT")
print("=" * 60)

weighted_results = train_weighted_models(
    X_train_imp,
    y_train_imp,
    preprocessor_imp
)


print("\n" + "=" * 60)
print("STEP 10: SMOTE-ENN + RBF-SVM")
print("=" * 60)

smote_enn_results = train_smote_enn_svm(
    X_train_imp,
    y_train_imp,
    preprocessor_imp
)


print("\n" + "=" * 60)
print("STEP 11: XGBOOST EXPERIMENT")
print("=" * 60)

xgboost_results = train_xgboost(
    X_train_imp,
    y_train_imp,
    preprocessor_imp
)


print("\n" + "=" * 60)
print("STEP 12: XGBOOST HYPERPARAMETER TUNING")
print("=" * 60)

(
    best_xgboost_model,
    best_xgboost_params
) = tune_xgboost(
    X_train_imp,
    y_train_imp,
    preprocessor_imp
)


print("\n" + "=" * 60)
print("BEST XGBOOST PARAMETERS")
print("=" * 60)

for parameter, value in best_xgboost_params.items():
    print(
        parameter,
        "=",
        value
    )


print("\n" + "=" * 60)
print("STEP 13: TWO-MODEL ENSEMBLE")
print("=" * 60)

(
    ensemble_results,
    ensemble_pipeline
) = train_ensemble(
    X_train_imp,
    y_train_imp,
    preprocessor_imp
)


print("\n" + "=" * 60)
print("ENSEMBLE RESULTS")
print("=" * 60)

print(
    ensemble_results
    .round(4)
    .to_string(index=False)
)


print("\n" + "=" * 60)
print("STEP 14: THRESHOLD TUNING")
print("=" * 60)

(
    best_threshold,
    threshold_results
) = tune_threshold(
    ensemble_pipeline,
    X_train_imp,
    y_train_imp
)


print("\n" + "=" * 60)
print("BEST THRESHOLD")
print("=" * 60)

print(
    "Selected Threshold:",
    round(
        best_threshold,
        2
    )
)


all_results = pd.concat(
    [
        baseline_results,
        weighted_results,
        smote_enn_results,
        xgboost_results,
        ensemble_results
    ],
    ignore_index=True
)


print("\n" + "=" * 60)
print("FINAL CROSS-VALIDATION COMPARISON")
print("=" * 60)

print(
    all_results
    .round(4)
    .to_string(index=False)
)


print("\n" + "=" * 60)
print("BEST MODELS")
print("=" * 60)

best_accuracy = all_results.loc[
    all_results["Accuracy"].idxmax()
]

best_precision = all_results.loc[
    all_results["Precision"].idxmax()
]

best_recall = all_results.loc[
    all_results["Recall"].idxmax()
]

best_f1 = all_results.loc[
    all_results["F1"].idxmax()
]

best_roc = all_results.loc[
    all_results["ROC-AUC"].idxmax()
]

best_pr = all_results.loc[
    all_results["PR-AUC"].idxmax()
]


print(
    "\nBest Accuracy:",
    best_accuracy["Model"],
    round(
        best_accuracy["Accuracy"],
        4
    )
)

print(
    "Best Precision:",
    best_precision["Model"],
    round(
        best_precision["Precision"],
        4
    )
)

print(
    "Best Recall:",
    best_recall["Model"],
    round(
        best_recall["Recall"],
        4
    )
)

print(
    "Best F1:",
    best_f1["Model"],
    round(
        best_f1["F1"],
        4
    )
)

print(
    "Best ROC-AUC:",
    best_roc["Model"],
    round(
        best_roc["ROC-AUC"],
        4
    )
)

print(
    "Best PR-AUC:",
    best_pr["Model"],
    round(
        best_pr["PR-AUC"],
        4
    )
)


print("\n" + "=" * 60)
print("FINAL MODEL SELECTED")
print("=" * 60)

print(
    "Model: Weighted Logistic Regression "
    "+ Tuned XGBoost Soft Voting Ensemble"
)

print(
    "Decision Threshold:",
    round(
        best_threshold,
        2
    )
)


print("\n" + "=" * 60)
print("STEP 15: FINAL TEST EVALUATION")
print("=" * 60)

final_results = evaluate_final_model(
    ensemble_pipeline,
    X_train_imp,
    y_train_imp,
    X_test_imp,
    y_test_imp,
    best_threshold
)


print("\n" + "=" * 60)
print("FINAL TEST METRICS")
print("=" * 60)

print(
    "Accuracy:",
    round(
        final_results["Accuracy"],
        4
    )
)

print(
    "Precision:",
    round(
        final_results["Precision"],
        4
    )
)

print(
    "Recall:",
    round(
        final_results["Recall"],
        4
    )
)

print(
    "F1:",
    round(
        final_results["F1"],
        4
    )
)

print(
    "ROC-AUC:",
    round(
        final_results["ROC-AUC"],
        4
    )
)

print(
    "PR-AUC:",
    round(
        final_results["PR-AUC"],
        4
    )
)


print("\n" + "=" * 60)
print("STEP 16: SHAP EXPLAINABILITY")
print("=" * 60)

feature_importance = explain_model(
    ensemble_pipeline,
    X_train_imp,
    X_test_imp
)


print("\n" + "=" * 60)
print("PROJECT STATUS")
print("=" * 60)

print("Dataset Inspection: Completed")
print("Data Cleaning: Completed")
print("EDA: Completed")
print("Train-Test Split: Completed")
print("Baseline Models: Completed")
print("5-Fold Cross-Validation: Completed")
print("Feature Engineering: Completed")
print("Class Weight Experiment: Completed")
print("SMOTE-ENN + RBF-SVM: Completed")
print("XGBoost: Completed")
print("XGBoost Tuning: Completed")
print("Two-Model Ensemble: Completed")
print("Threshold Tuning: Completed")
print("Final Test Evaluation: Completed")
print("Final Model Saving: Completed")
print("SHAP Explainability: Completed")


print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE")
print("=" * 60)

print(
    "Accuracy:",
    round(
        final_results["Accuracy"] * 100,
        2
    ),
    "%"
)

print(
    "Precision:",
    round(
        final_results["Precision"] * 100,
        2
    ),
    "%"
)

print(
    "Recall:",
    round(
        final_results["Recall"] * 100,
        2
    ),
    "%"
)

print(
    "F1 Score:",
    round(
        final_results["F1"] * 100,
        2
    ),
    "%"
)

print(
    "ROC-AUC:",
    round(
        final_results["ROC-AUC"] * 100,
        2
    ),
    "%"
)

print(
    "PR-AUC:",
    round(
        final_results["PR-AUC"] * 100,
        2
    ),
    "%"
)


print("\n" + "=" * 60)
print("SAVED MODEL")
print("=" * 60)

print(
    "models/final_churn_model.pkl"
)

print(
    "models/final_threshold.pkl"
)


print("\n" + "=" * 60)
print("SAVED GRAPHS")
print("=" * 60)

print(
    "outputs/graphs/confusion_matrix.png"
)

print(
    "outputs/graphs/roc_curve.png"
)

print(
    "outputs/graphs/precision_recall_curve.png"
)

print(
    "outputs/graphs/shap_summary.png"
)

print(
    "outputs/graphs/shap_bar.png"
)

print(
    "outputs/graphs/shap_waterfall.png"
)


print("\n" + "=" * 60)
print("NEXT DEVELOPMENT STAGE")
print("=" * 60)

print(
    "Agentic AI Retention Recommendation System"
)