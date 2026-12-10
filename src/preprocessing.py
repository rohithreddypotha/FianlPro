import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# ==============================
# PATHS
# ==============================

RAW_DATA_PATH = "data/raw/"
PROCESSED_DATA_PATH = "data/processed/"

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

# ==============================
# STEP 1: LOAD & MERGE PARQUET FILES
# ==============================

def load_and_merge_parquet_files():
    print("Loading parquet files...")

    files = [f for f in os.listdir(RAW_DATA_PATH) if f.endswith(".parquet")]

    if not files:
        raise FileNotFoundError("No parquet files found in data/raw/")

    df_list = []

    for file in files:
        print(f"Reading {file}...")
        df = pd.read_parquet(os.path.join(RAW_DATA_PATH, file))
        df_list.append(df)

    merged_df = pd.concat(df_list, ignore_index=True)

    print("Merging completed.")
    print("Total rows:", merged_df.shape[0])
    print("Total columns:", merged_df.shape[1])

    merged_df.to_csv(os.path.join(PROCESSED_DATA_PATH, "01_merged_dataset.csv"), index=False)

    return merged_df


# ==============================
# STEP 2: CLEAN DATA
# ==============================

def clean_data(df):
    print("Cleaning dataset...")

    # Remove duplicates
    df = df.drop_duplicates()

    # Drop rows with missing values
    df = df.dropna()

    print("After cleaning shape:", df.shape)

    df.to_csv(os.path.join(PROCESSED_DATA_PATH, "02_cleaned_dataset.csv"), index=False)

    return df


# ==============================
# STEP 3: PREPARE FEATURES
# ==============================

def prepare_features(df):
    print("Preparing features...")

    # Assume label column is named 'Label'
    if "Label" not in df.columns:
        raise ValueError("Label column not found. Please check column name.")

    X = df.drop("Label", axis=1)
    y = df["Label"]

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    joblib.dump(label_encoder, os.path.join(PROCESSED_DATA_PATH, "label_encoder.pkl"))

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, os.path.join(PROCESSED_DATA_PATH, "scaler.pkl"))

    return X_scaled, y_encoded


# ==============================
# STEP 4: TRAIN-TEST SPLIT
# ==============================

def split_and_save(X, y):
    print("Splitting data into train and test...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    np.save(os.path.join(PROCESSED_DATA_PATH, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, "X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DATA_PATH, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, "y_test.npy"), y_test)

    print("Train-Test split saved.")


# ==============================
# MAIN FUNCTION
# ==============================

def main():
    df = load_and_merge_parquet_files()
    df = clean_data(df)
    X, y = prepare_features(df)
    split_and_save(X, y)

    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
