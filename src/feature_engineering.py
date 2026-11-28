import pandas as pd


def create_features(df):

    # Make a copy so the original dataframe is not changed
    df = df.copy()

    print("\nCreating new features...")

    # ==========================================
    # 1. TENURE GROUP
    # ==========================================

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-60 Months",
            "61-72 Months"
        ]
    )

    # ==========================================
    # 2. MONTHLY CHARGE GROUP
    # ==========================================

    df["MonthlyChargeGroup"] = pd.cut(
        df["MonthlyCharges"],
        bins=[0, 35, 70, 100, float("inf")],
        labels=[
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )

    # ==========================================
    # 3. TOTAL SERVICES USED
    # ==========================================

    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = 0

    for column in service_columns:
        df["TotalServices"] += (
            df[column] == "Yes"
        ).astype(int)

    # ==========================================
    # 4. AVERAGE MONTHLY CHARGE
    # ==========================================

    # Replace tenure 0 with 1 temporarily
    # to avoid division by zero
    safe_tenure = df["tenure"].replace(0, 1)

    df["AvgMonthlyCharge"] = (
        df["TotalCharges"] / safe_tenure
    )

    print("Feature engineering completed.")

    return df
