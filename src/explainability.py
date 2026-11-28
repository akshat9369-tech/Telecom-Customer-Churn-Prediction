import os
import shap
import matplotlib.pyplot as plt


def explain_model(
    ensemble_pipeline,
    X_train,
    X_test
):

    print("\n" + "=" * 50)
    print("SHAP EXPLAINABILITY")
    print("=" * 50)

    os.makedirs(
        "outputs/graphs",
        exist_ok=True
    )

    preprocessor = ensemble_pipeline.named_steps[
        "preprocessor"
    ]

    voting_model = ensemble_pipeline.named_steps[
        "model"
    ]

    X_train_processed = preprocessor.transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    feature_names = preprocessor.get_feature_names_out()

    xgboost_model = voting_model.named_estimators_[
        "xgboost"
    ]

    explainer = shap.TreeExplainer(
        xgboost_model
    )

    sample_size = min(
        500,
        X_test_processed.shape[0]
    )

    X_sample = X_test_processed[
        :sample_size
    ]

    shap_values = explainer(
        X_sample
    )

    shap_values.feature_names = feature_names

    print(
        "\nSHAP values calculated successfully."
    )

    shap.summary_plot(
        shap_values.values,
        X_sample,
        feature_names=feature_names,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/shap_summary.png",
        bbox_inches="tight"
    )

    plt.close()

    shap.summary_plot(
        shap_values.values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/shap_bar.png",
        bbox_inches="tight"
    )

    plt.close()

    customer_number = 0

    shap.plots.waterfall(
        shap_values[customer_number],
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/graphs/shap_waterfall.png",
        bbox_inches="tight"
    )

    plt.close()

    importance = abs(
        shap_values.values
    ).mean(axis=0)

    feature_importance = list(
        zip(
            feature_names,
            importance
        )
    )

    feature_importance.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\nTOP 15 IMPORTANT FEATURES")
    print("=" * 50)

    for feature, value in feature_importance[:15]:

        clean_feature = (
            feature
            .replace("numeric__", "")
            .replace("categorical__", "")
        )

        print(
            clean_feature,
            ":",
            round(float(value), 4)
        )

    print(
        "\nSHAP graphs saved successfully."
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

    return feature_importance