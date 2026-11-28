import streamlit as st
import pandas as pd
import joblib
import os

from src.feature_engineering import create_features
from agents.risk_agent import RiskAgent
from agents.retention_agent import RetentionAgent
from agents.decision_agent import DecisionAgent


st.set_page_config(
    page_title="Telecom Churn AI",
    page_icon="📡",
    layout="wide"
)


@st.cache_resource
def load_model():
    model = joblib.load(
        "models/final_churn_model.pkl"
    )

    threshold = joblib.load(
        "models/final_threshold.pkl"
    )

    return model, float(threshold)


model, threshold = load_model()


st.sidebar.title("📡 Telecom Churn AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Agentic AI Demo"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Final Model")

st.sidebar.write(
    "Weighted Logistic Regression + Tuned XGBoost"
)

st.sidebar.write(
    "Soft Voting Ensemble"
)

st.sidebar.write(
    f"**Decision Threshold:** {threshold:.2f}"
)


if page == "Project Overview":

    st.title(
        "📡 Telecom Customer Churn Prediction"
    )

    st.subheader(
        "Explainable Ensemble Learning and Agentic AI "
        "for Customer Retention"
    )

    st.write(
        """
        This project predicts telecom customers who are
        likely to churn and converts the prediction into
        actionable customer-retention recommendations.
        """
    )

    st.divider()


    st.header("1. Problem Statement")

    st.write(
        """
        Customer churn is an important problem in the
        telecommunication industry.

        The objective of this project is to identify customers
        who are likely to leave the telecom company using their
        demographic, service, contract, tenure and billing
        information.

        The system also explains important churn factors and
        provides retention recommendations for high-risk customers.
        """
    )

    st.divider()


    st.header("2. Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Customers",
            "7,043"
        )

    with col2:
        st.metric(
            "Original Features",
            "19"
        )

    with col3:
        st.metric(
            "Churn Rate",
            "26.54%"
        )

    st.write(
        """
        The dataset contains customer demographics,
        telecom services, internet services, contract
        information, payment methods, tenure and
        billing information.
        """
    )

    st.divider()


    st.header("3. Research Paper Base")

    st.info(
        'Research Paper: "Churn prediction in '
        'telecommunication industry using kernel '
        'Support Vector Machines"'
    )

    st.write(
        """
        The research paper was used as the methodological
        inspiration for this project.

        Important techniques considered from the paper:

        • RBF Kernel Support Vector Machine

        • Class imbalance handling

        • SMOTE-ENN

        • Feature selection and preprocessing

        • Hyperparameter optimization
        """
    )

    st.warning(
        """
        The research paper uses a different telecom dataset.
        Therefore, the project does not claim to directly beat
        the published paper results.

        Instead, SMOTE-ENN + RBF-SVM was implemented as a
        paper-inspired baseline on our dataset and compared
        with our proposed approach.
        """
    )

    st.divider()


    st.header("4. Paper-Inspired Baseline")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Baseline RBF-SVM Recall",
            "49.77%"
        )

    with col2:
        st.metric(
            "SMOTE-ENN + RBF-SVM Recall",
            "82.94%"
        )

    with col3:
        st.metric(
            "SMOTE-ENN F1",
            "61.00%"
        )

    st.write(
        """
        SMOTE-ENN significantly increased the ability of
        RBF-SVM to identify actual churn customers.

        However, the high recall came with lower precision
        and accuracy.

        This motivated us to search for a model with a
        better overall balance.
        """
    )

    st.divider()


    st.header("5. Improvements Made")

    left, right = st.columns(2)

    with left:

        st.subheader("Feature Engineering")

        st.write(
            """
            • Tenure Group

            • Monthly Charge Group

            • Total Services Count

            • Average Monthly Charge
            """
        )

        st.subheader("Class Imbalance Handling")

        st.write(
            """
            • Class Weighting

            • SMOTE-ENN

            • Stratified Train-Test Split

            • 5-Fold Stratified Cross-Validation
            """
        )

    with right:

        st.subheader("Advanced Modelling")

        st.write(
            """
            • XGBoost

            • RandomizedSearchCV

            • Hyperparameter Tuning

            • Threshold Optimization
            """
        )

        st.subheader("Hybrid Ensemble")

        st.write(
            """
            Weighted Logistic Regression

            +

            Tuned XGBoost

            →

            Soft Voting Ensemble
            """
        )

    st.divider()


    st.header("6. Complete ML Pipeline")

    st.code(
        """
Telecom Customer Dataset
        ↓
Data Inspection
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
80/20 Stratified Train-Test Split
        ↓
Preprocessing Pipeline
        ↓
Baseline Models
        ├── Logistic Regression
        ├── Decision Tree
        ├── Random Forest
        └── RBF-SVM
        ↓
Feature Engineering
        ↓
Class Weight Experiment
        ↓
SMOTE-ENN + RBF-SVM
        ↓
XGBoost
        ↓
Hyperparameter Tuning
        ↓
Weighted Logistic Regression
        +
Tuned XGBoost
        ↓
Soft Voting Ensemble
        ↓
Recall-Oriented Threshold = 0.40
        ↓
Final Prediction
        ↓
SHAP Explainability
        ↓
Agentic AI
        ↓
Retention Recommendation
        """,
        language=None
    )

    st.divider()


    st.header("7. Model Comparison")

    results = pd.DataFrame(
        {
            "Model": [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "RBF-SVM",
                "Weighted Logistic",
                "Weighted Random Forest",
                "Weighted RBF-SVM",
                "SMOTE-ENN + RBF-SVM",
                "XGBoost",
                "Proposed Ensemble"
            ],

            "Accuracy": [
                0.8019,
                0.7302,
                0.7843,
                0.8035,
                0.7494,
                0.7785,
                0.7473,
                0.7189,
                0.8016,
                0.7909
            ],

            "Precision": [
                0.6526,
                0.4920,
                0.6220,
                0.6772,
                0.5181,
                0.5727,
                0.5158,
                0.4826,
                0.6595,
                0.5907
            ],

            "Recall": [
                0.5425,
                0.5057,
                0.4789,
                0.4977,
                0.8013,
                0.6495,
                0.7779,
                0.8294,
                0.5231,
                0.6890
            ],

            "F1": [
                0.5918,
                0.4986,
                0.5410,
                0.5735,
                0.6291,
                0.6085,
                0.6200,
                0.6100,
                0.5831,
                0.6360
            ],

            "ROC-AUC": [
                0.8460,
                0.6583,
                0.8182,
                0.7998,
                0.8459,
                0.8267,
                0.8283,
                0.8298,
                0.8465,
                0.8499
            ],

            "PR-AUC": [
                0.6613,
                0.3803,
                0.6102,
                0.6373,
                0.6592,
                0.6107,
                0.6106,
                0.6127,
                0.6650,
                0.6707
            ]
        }
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        """
        The proposed ensemble achieved the best
        cross-validation F1-score, ROC-AUC and PR-AUC
        among the models tested.
        """
    )

    st.divider()


    st.header(
        "8. Research Baseline vs Proposed Ensemble"
    )

    comparison = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "PR-AUC"
            ],

            "SMOTE-ENN + RBF-SVM": [
                0.7189,
                0.4826,
                0.8294,
                0.6100,
                0.8298,
                0.6127
            ],

            "Proposed Ensemble": [
                0.7909,
                0.5907,
                0.6890,
                0.6360,
                0.8499,
                0.6707
            ]
        }
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        """
        SMOTE-ENN + RBF-SVM achieved the highest recall.

        The proposed ensemble achieved a better overall
        balance with higher accuracy, precision, F1-score,
        ROC-AUC and PR-AUC during cross-validation.
        """
    )

    st.divider()


    st.header(
        "9. Recall-Oriented Threshold Optimization"
    )

    st.write(
        """
        The original decision threshold was 0.48.

        Since recall is particularly important in churn
        prediction, the threshold was reduced to 0.40
        to identify more actual churn customers.
        """
    )

    old1, old2, old3 = st.columns(3)

    with old1:
        st.metric(
            "Recall at 0.48",
            "71.39%"
        )

    with old2:
        st.metric(
            "Recall at 0.40",
            "78.88%",
            "+7.49 percentage points"
        )

    with old3:
        st.metric(
            "Current Threshold",
            f"{threshold:.2f}"
        )

    st.success(
        """
        Lowering the threshold increased unseen-test recall
        from 71.39% to 78.88%.
        """
    )

    st.divider()


    st.header(
        "10. Final Test Results — Threshold 0.40"
    )

    st.caption(
        """
        Performance on 1,409 unseen test customers using
        the recall-oriented decision threshold.
        """
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Accuracy",
            "75.23%"
        )

        st.metric(
            "Precision",
            "52.21%"
        )

    with metric2:

        st.metric(
            "Recall",
            "78.88%"
        )

        st.metric(
            "F1 Score",
            "62.83%"
        )

    with metric3:

        st.metric(
            "ROC-AUC",
            "84.67%"
        )

        st.metric(
            "PR-AUC",
            "65.73%"
        )

    st.success(
        """
        Final Recall = 78.88%

        The model identifies approximately 79 out of every
        100 customers who actually churn.
        """
    )

    st.info(
        """
        Trade-off:

        Increasing recall reduced precision from 55.28%
        to 52.21% and accuracy from 77.08% to 75.23%.

        However, F1-score slightly improved from
        62.31% to 62.83%.
        """
    )

    st.subheader(
        "Final Confusion Matrix"
    )

    st.code(
        """
                 Predicted
                 Stay   Churn

Actual Stay      765     270
Actual Churn      79     295
        """,
        language=None
    )

    st.write(
        """
        Out of 374 actual churn customers:

        • 295 were correctly detected.

        • 79 were missed.

        This produces a recall of 78.88%.
        """
    )

    if os.path.exists(
        "outputs/graphs/confusion_matrix.png"
    ):

        st.image(
            "outputs/graphs/confusion_matrix.png",
            width=600
        )

    st.divider()


    st.header(
        "11. Explainable AI — SHAP"
    )

    st.write(
        """
        SHAP was used to understand which customer
        characteristics have the strongest influence on
        the XGBoost component of the final ensemble.
        """
    )

    shap_features = pd.DataFrame(
        {
            "Feature": [
                "Month-to-month Contract",
                "Tenure",
                "Fiber Optic Internet",
                "No Online Security",
                "No Tech Support",
                "Two Year Contract",
                "Electronic Check",
                "Monthly Charges",
                "Paperless Billing",
                "Total Charges"
            ],

            "SHAP Importance": [
                0.5249,
                0.4433,
                0.2852,
                0.2222,
                0.1803,
                0.1674,
                0.1620,
                0.1304,
                0.1250,
                0.1198
            ]
        }
    )

    st.dataframe(
        shap_features,
        use_container_width=True,
        hide_index=True
    )

    if os.path.exists(
        "outputs/graphs/shap_bar.png"
    ):

        st.image(
            "outputs/graphs/shap_bar.png",
            caption="SHAP Global Feature Importance"
        )

    if os.path.exists(
        "outputs/graphs/shap_summary.png"
    ):

        st.image(
            "outputs/graphs/shap_summary.png",
            caption="SHAP Summary Plot"
        )

    st.info(
        """
        Important model factors include contract type,
        tenure, fiber optic internet, online security,
        technical support, payment method and charges.
        """
    )

    st.divider()


    st.header(
        "12. Final Proposed System"
    )

    st.success(
        """
        Weighted Logistic Regression
        +
        Tuned XGBoost
        +
        Soft Voting Ensemble
        +
        Recall-Oriented Threshold = 0.40
        +
        SHAP Explainability
        +
        Agentic AI Retention System
        """
    )

    st.write(
        """
        The final system does more than classify customers.

        It:

        • Predicts churn probability

        • Prioritizes recall to identify more churn customers

        • Explains important churn factors

        • Determines customer risk level

        • Generates retention recommendations

        • Produces a final business decision
        """
    )

    st.info(
        """
        Select "Agentic AI Demo" from the sidebar
        to test the system with a customer.
        """
    )


elif page == "Agentic AI Demo":

    st.title(
        "🤖 Agentic AI Customer Retention System"
    )

    st.write(
        """
        Enter customer information to predict churn,
        analyze risk and generate retention recommendations.
        """
    )

    st.info(
        f"Current Recall-Oriented Decision Threshold: "
        f"{threshold:.2f}"
    )

    st.divider()


    st.subheader(
        "Customer Information"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female"
            ]
        )

        senior_text = st.selectbox(
            "Senior Citizen",
            [
                "No",
                "Yes"
            ]
        )

        SeniorCitizen = (
            1
            if senior_text == "Yes"
            else 0
        )

        Partner = st.selectbox(
            "Partner",
            [
                "Yes",
                "No"
            ]
        )

        Dependents = st.selectbox(
            "Dependents",
            [
                "Yes",
                "No"
            ]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )


    with col2:

        PhoneService = st.selectbox(
            "Phone Service",
            [
                "Yes",
                "No"
            ]
        )

        if PhoneService == "Yes":

            MultipleLines = st.selectbox(
                "Multiple Lines",
                [
                    "Yes",
                    "No"
                ]
            )

        else:

            MultipleLines = (
                "No phone service"
            )


        InternetService = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )


        if InternetService == "No":

            OnlineSecurity = (
                "No internet service"
            )

            OnlineBackup = (
                "No internet service"
            )

            DeviceProtection = (
                "No internet service"
            )

        else:

            OnlineSecurity = st.selectbox(
                "Online Security",
                [
                    "Yes",
                    "No"
                ]
            )

            OnlineBackup = st.selectbox(
                "Online Backup",
                [
                    "Yes",
                    "No"
                ]
            )

            DeviceProtection = st.selectbox(
                "Device Protection",
                [
                    "Yes",
                    "No"
                ]
            )


    with col3:

        if InternetService == "No":

            TechSupport = (
                "No internet service"
            )

            StreamingTV = (
                "No internet service"
            )

            StreamingMovies = (
                "No internet service"
            )

        else:

            TechSupport = st.selectbox(
                "Tech Support",
                [
                    "Yes",
                    "No"
                ]
            )

            StreamingTV = st.selectbox(
                "Streaming TV",
                [
                    "Yes",
                    "No"
                ]
            )

            StreamingMovies = st.selectbox(
                "Streaming Movies",
                [
                    "Yes",
                    "No"
                ]
            )


        Contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        PaperlessBilling = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )


    col4, col5, col6 = st.columns(3)


    with col4:

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )


    with col5:

        MonthlyCharges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )


    with col6:

        TotalCharges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=500.0,
            step=10.0
        )


    st.divider()


    analyze = st.button(
        "🔍 Analyze Customer",
        type="primary",
        use_container_width=True
    )


    if analyze:

        customer = {

            "gender":
                gender,

            "SeniorCitizen":
                SeniorCitizen,

            "Partner":
                Partner,

            "Dependents":
                Dependents,

            "tenure":
                tenure,

            "PhoneService":
                PhoneService,

            "MultipleLines":
                MultipleLines,

            "InternetService":
                InternetService,

            "OnlineSecurity":
                OnlineSecurity,

            "OnlineBackup":
                OnlineBackup,

            "DeviceProtection":
                DeviceProtection,

            "TechSupport":
                TechSupport,

            "StreamingTV":
                StreamingTV,

            "StreamingMovies":
                StreamingMovies,

            "Contract":
                Contract,

            "PaperlessBilling":
                PaperlessBilling,

            "PaymentMethod":
                PaymentMethod,

            "MonthlyCharges":
                MonthlyCharges,

            "TotalCharges":
                TotalCharges
        }


        customer_df = pd.DataFrame(
            [customer]
        )


        customer_processed = create_features(
            customer_df
        )


        probability = model.predict_proba(
            customer_processed
        )[0][1]


        prediction = int(
            probability >= threshold
        )


        risk_agent = RiskAgent()

        retention_agent = RetentionAgent()

        decision_agent = DecisionAgent()


        risk_result = risk_agent.analyze(
            probability,
            threshold
        )


        retention_result = retention_agent.recommend(
            customer
        )


        decision_result = decision_agent.decide(
            risk_result,
            retention_result
        )


        st.divider()


        st.header(
            "Prediction Result"
        )


        result1, result2, result3 = st.columns(3)


        with result1:

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )


        with result2:

            st.metric(
                "Risk Level",
                risk_result[
                    "risk_level"
                ]
            )


        with result3:

            st.metric(
                "Priority",
                risk_result[
                    "priority"
                ]
            )


        if prediction == 1:

            st.error(
                "⚠️ CUSTOMER LIKELY TO CHURN"
            )

        else:

            st.success(
                "✅ CUSTOMER LIKELY TO STAY"
            )


        left, right = st.columns(2)


        with left:

            st.subheader(
                "⚠️ Identified Risk Factors"
            )

            for reason in retention_result[
                "reasons"
            ]:

                st.write(
                    "•",
                    reason
                )


        with right:

            st.subheader(
                "💡 Retention Recommendations"
            )

            for action in retention_result[
                "actions"
            ]:

                st.write(
                    "•",
                    action
                )


        st.divider()


        st.subheader(
            "🤖 Agentic AI Decision"
        )


        st.info(
            decision_result[
                "decision"
            ]
        )


        st.write(
            "**Action Priority:**",
            decision_result[
                "priority"
            ]
        )


        st.divider()


        st.subheader(
            "Decision Flow"
        )


        st.code(
            f"""
Customer Information
        ↓
Weighted Logistic Regression
        +
Tuned XGBoost
        ↓
Soft Voting Ensemble
        ↓
Churn Probability = {probability * 100:.2f}%
        ↓
Recall-Oriented Threshold = {threshold:.2f}
        ↓
Prediction = {"CHURN" if prediction == 1 else "NO CHURN"}
        ↓
Risk Agent
        ↓
Risk Level = {risk_result["risk_level"]}
        ↓
Retention Agent
        ↓
Retention Recommendations
        ↓
Decision Agent
        ↓
{decision_result["decision"]}
            """,
            language=None
        )


    st.divider()


    st.caption(
        "Final Model: Weighted Logistic Regression "
        "+ Tuned XGBoost Soft Voting Ensemble | "
        f"Recall-Oriented Decision Threshold: "
        f"{threshold:.2f}"
    )