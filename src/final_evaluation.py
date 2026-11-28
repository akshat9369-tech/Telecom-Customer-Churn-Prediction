import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


def evaluate_final_model(
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold
):

    print("\n" + "=" * 50)
    print("FINAL TEST SET EVALUATION")
    print("=" * 50)

    pipeline.fit(
        X_train,
        y_train
    )

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    print("\nFINAL TEST RESULTS")

    print(
        "Accuracy:",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall:",
        round(recall, 4)
    )

    print(
        "F1:",
        round(f1, 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc, 4)
    )

    print(
        "PR-AUC:",
        round(pr_auc, 4)
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "No Churn",
                "Churn"
            ]
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print("\nConfusion Matrix:")
    print(cm)

    os.makedirs(
        "outputs/graphs",
        exist_ok=True
    )

    os.makedirs(
        "models",
        exist_ok=True
    )

    plt.figure(
        figsize=(6, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Churn",
            "Churn"
        ],
        yticklabels=[
            "No Churn",
            "Churn"
        ]
    )

    plt.title(
        "Final Model Confusion Matrix"
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/confusion_matrix.png"
    )

    plt.close()

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ROC Curve"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/roc_curve.png"
    )

    plt.close()

    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    plt.figure(
        figsize=(6, 5)
    )

    plt.plot(
        recall_curve,
        precision_curve,
        label=f"PR-AUC = {pr_auc:.3f}"
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "Precision-Recall Curve"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/precision_recall_curve.png"
    )

    plt.close()

    joblib.dump(
        pipeline,
        "models/final_churn_model.pkl"
    )

    joblib.dump(
        threshold,
        "models/final_threshold.pkl"
    )

    print(
        "\nFinal model saved successfully."
    )

    print(
        "Decision Threshold:",
        threshold
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }