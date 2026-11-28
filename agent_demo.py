import joblib
import pandas as pd

from agents.risk_agent import RiskAgent
from agents.retention_agent import RetentionAgent
from agents.decision_agent import DecisionAgent
from src.feature_engineering import create_features


print("=" * 65)
print("AGENTIC AI TELECOM CUSTOMER CHURN SYSTEM")
print("=" * 65)


model = joblib.load(
    "models/final_churn_model.pkl"
)

threshold = joblib.load(
    "models/final_threshold.pkl"
)

print("\nFinal trained model loaded successfully.")
print("Decision Threshold:", round(float(threshold), 2))


def get_choice(message, options):

    while True:

        print("\n" + message)

        for number, option in enumerate(options, start=1):
            print(f"{number}. {option}")

        try:
            choice = int(input("Enter choice: "))

            if 1 <= choice <= len(options):
                return options[choice - 1]

        except ValueError:
            pass

        print("Invalid choice. Please try again.")


def get_number(message, minimum=0):

    while True:

        try:
            value = float(input(message))

            if value >= minimum:
                return value

        except ValueError:
            pass

        print("Please enter a valid number.")


print("\n" + "=" * 65)
print("ENTER CUSTOMER INFORMATION")
print("=" * 65)


gender = get_choice(
    "Gender",
    ["Male", "Female"]
)


senior = get_choice(
    "Senior Citizen",
    ["No", "Yes"]
)

SeniorCitizen = 1 if senior == "Yes" else 0


Partner = get_choice(
    "Does the customer have a partner?",
    ["Yes", "No"]
)


Dependents = get_choice(
    "Does the customer have dependents?",
    ["Yes", "No"]
)


tenure = int(
    get_number(
        "\nEnter tenure in months (0-72): "
    )
)

tenure = min(tenure, 72)


PhoneService = get_choice(
    "Phone Service",
    ["Yes", "No"]
)


if PhoneService == "Yes":

    MultipleLines = get_choice(
        "Multiple Lines",
        ["Yes", "No"]
    )

else:

    MultipleLines = "No phone service"


InternetService = get_choice(
    "Internet Service",
    [
        "DSL",
        "Fiber optic",
        "No"
    ]
)


if InternetService == "No":

    OnlineSecurity = "No internet service"
    OnlineBackup = "No internet service"
    DeviceProtection = "No internet service"
    TechSupport = "No internet service"
    StreamingTV = "No internet service"
    StreamingMovies = "No internet service"

else:

    OnlineSecurity = get_choice(
        "Online Security",
        ["Yes", "No"]
    )

    OnlineBackup = get_choice(
        "Online Backup",
        ["Yes", "No"]
    )

    DeviceProtection = get_choice(
        "Device Protection",
        ["Yes", "No"]
    )

    TechSupport = get_choice(
        "Tech Support",
        ["Yes", "No"]
    )

    StreamingTV = get_choice(
        "Streaming TV",
        ["Yes", "No"]
    )

    StreamingMovies = get_choice(
        "Streaming Movies",
        ["Yes", "No"]
    )


Contract = get_choice(
    "Contract Type",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)


PaperlessBilling = get_choice(
    "Paperless Billing",
    ["Yes", "No"]
)


PaymentMethod = get_choice(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)


MonthlyCharges = get_number(
    "\nEnter Monthly Charges: "
)


TotalCharges = get_number(
    "Enter Total Charges: "
)


customer = {

    "gender": gender,

    "SeniorCitizen": SeniorCitizen,

    "Partner": Partner,

    "Dependents": Dependents,

    "tenure": tenure,

    "PhoneService": PhoneService,

    "MultipleLines": MultipleLines,

    "InternetService": InternetService,

    "OnlineSecurity": OnlineSecurity,

    "OnlineBackup": OnlineBackup,

    "DeviceProtection": DeviceProtection,

    "TechSupport": TechSupport,

    "StreamingTV": StreamingTV,

    "StreamingMovies": StreamingMovies,

    "Contract": Contract,

    "PaperlessBilling": PaperlessBilling,

    "PaymentMethod": PaymentMethod,

    "MonthlyCharges": MonthlyCharges,

    "TotalCharges": TotalCharges
}


customer_df = pd.DataFrame(
    [customer]
)


customer_df = create_features(
    customer_df
)


probability = model.predict_proba(
    customer_df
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


print("\n" + "=" * 65)
print("CUSTOMER CHURN ANALYSIS")
print("=" * 65)


print(
    "\nChurn Probability:",
    round(probability * 100, 2),
    "%"
)


print(
    "ML Prediction:",
    "CHURN"
    if prediction == 1
    else "NO CHURN"
)


print(
    "Risk Level:",
    risk_result["risk_level"]
)


print(
    "Priority:",
    risk_result["priority"]
)


print("\n" + "=" * 65)
print("IDENTIFIED RISK FACTORS")
print("=" * 65)


for number, reason in enumerate(
    retention_result["reasons"],
    start=1
):

    print(
        f"{number}. {reason}"
    )


print("\n" + "=" * 65)
print("RETENTION RECOMMENDATIONS")
print("=" * 65)


for number, action in enumerate(
    retention_result["actions"],
    start=1
):

    print(
        f"{number}. {action}"
    )


print("\n" + "=" * 65)
print("FINAL AGENT DECISION")
print("=" * 65)


print(
    "\nDecision:",
    decision_result["decision"]
)


print(
    "Priority:",
    decision_result["priority"]
)


print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)


print(
    "\nChurn Risk:",
    round(probability * 100, 2),
    "%"
)


print(
    "Prediction:",
    "CHURN"
    if prediction == 1
    else "NO CHURN"
)


print(
    "Risk Level:",
    risk_result["risk_level"]
)


print(
    "Recommended Decision:",
    decision_result["decision"]
)


print("\nAgentic AI analysis completed.")
