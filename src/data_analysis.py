import matplotlib.pyplot as plt
import seaborn as sns


def perform_eda(df):

    print("\n" + "=" * 40)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 40)

    # Overall churn rate
    churn_rate = df["Churn"].mean() * 100
    print(f"\nOverall Churn Rate: {churn_rate:.2f}%")

    # -----------------------------------
    # 1. Churn Distribution
    # -----------------------------------

    plt.figure(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="Churn"
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 2. Churn by Contract Type
    # -----------------------------------

    plt.figure(figsize=(7, 4))

    sns.countplot(
        data=df,
        x="Contract",
        hue="Churn"
    )

    plt.title("Churn by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 3. Churn by Internet Service
    # -----------------------------------

    plt.figure(figsize=(7, 4))

    sns.countplot(
        data=df,
        x="InternetService",
        hue="Churn"
    )

    plt.title("Churn by Internet Service")
    plt.xlabel("Internet Service")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 4. Churn by Payment Method
    # -----------------------------------

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x="PaymentMethod",
        hue="Churn"
    )

    plt.title("Churn by Payment Method")
    plt.xlabel("Payment Method")
    plt.ylabel("Number of Customers")

    plt.xticks(rotation=20)

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 5. Tenure vs Churn
    # -----------------------------------

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        kde=True
    )

    plt.title("Tenure Distribution by Churn")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 6. Monthly Charges vs Churn
    # -----------------------------------

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges"
    )

    plt.title("Monthly Charges vs Churn")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Monthly Charges")

    plt.tight_layout()
    plt.show()


    # -----------------------------------
    # 7. Correlation Heatmap
    # -----------------------------------

    numeric_data = df.select_dtypes(include=["int64", "float64"])

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.show()