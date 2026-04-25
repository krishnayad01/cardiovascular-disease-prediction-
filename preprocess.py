import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess():

    print("Loading dataset...")

    # Load dataset
    df = pd.read_csv("cardio_train.csv", sep=";")

    # Remove id column
    if "id" in df.columns:
        df = df.drop("id", axis=1)

    # Convert age from days to years
    df["age_years"] = df["age"] / 365
    df.drop("age", axis=1, inplace=True)

    # Remove unrealistic blood pressure values
    df = df[(df["ap_hi"] > 50) & (df["ap_hi"] < 250)]
    df = df[(df["ap_lo"] > 30) & (df["ap_lo"] < 200)]
    df = df[df["ap_hi"] > df["ap_lo"]]

    # -----------------------------
    # Feature Engineering
    # -----------------------------

    # BMI
    df["BMI"] = df["weight"] / ((df["height"] / 100) ** 2)

    # Blood pressure difference
    df["bp_diff"] = df["ap_hi"] - df["ap_lo"]

    # Blood pressure ratio
    df["bp_ratio"] = df["ap_hi"] / df["ap_lo"]

    # -----------------------------
    # Feature Interaction
    # -----------------------------

    # Age and blood pressure interaction
    df["age_bp"] = df["age_years"] * df["ap_hi"]

    # Cholesterol and glucose interaction
    df["chol_gluc"] = df["cholesterol"] * df["gluc"]

    # -----------------------------
    # BMI category
    # -----------------------------
    df["BMI_category"] = pd.cut(
        df["BMI"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0, 1, 2, 3]
    ).astype(float)

    # Blood pressure category
    df["bp_category"] = pd.cut(
        df["ap_hi"],
        bins=[0, 120, 140, 300],
        labels=[0, 1, 2]
    ).astype(float)

    # -----------------------------
    # Lifestyle risk score
    # -----------------------------
    df["lifestyle_risk"] = (
        df["smoke"] +
        df["alco"] +
        (1 - df["active"])
    )

    # Remove extreme BMI values
    df = df[(df["BMI"] > 10) & (df["BMI"] < 60)]

    # Remove extreme blood pressure difference
    df = df[(df["bp_diff"] > 10) & (df["bp_diff"] < 150)]

    # Remove NaN values
    df = df.dropna()

    # -----------------------------
    # Selected Features
    # -----------------------------
    selected_features = [
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "active",
        "age_years",
        "BMI",
        "BMI_category",
        "bp_diff",
        "bp_ratio",
        "bp_category",
        "lifestyle_risk",
        "age_bp",
        "chol_gluc"
    ]

    X = df[selected_features]
    y = df["cardio"]

    # Ensure numeric values
    X = X.astype(float)

    print("\nSelected Features:")
    print(X.columns)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test