import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_churn_dataset(input_path="Churn_Modelling.csv",
                          output_path="churn_preprocessed.csv"):
    df = pd.read_csv(input_path)

    # Drop ID-like columns (non-informative)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

    # Separate target
    y = df["Exited"]
    X = df.drop(columns=["Exited"])

    # Identify categorical and numeric columns
    categorical_cols = ["Geography", "Gender"]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    # One-hot encode categorical columns
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = encoder.fit_transform(X[categorical_cols])
    X_cat = pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(categorical_cols))

    # Standardize numeric columns
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[numeric_cols])
    X_num = pd.DataFrame(X_num, columns=numeric_cols)

    # Combine processed features
    X_processed = pd.concat([X_num, X_cat], axis=1)
    X_processed["Exited"] = y

    # Save to CSV
    X_processed.to_csv(output_path, index=False)
    print(f"Preprocessed dataset saved to {output_path}")


if __name__ == "__main__":
    prepare_churn_dataset()
