
import pandas as pd
from pathlib import Path

from src.preprocessing import preprocess_text


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATASET = BASE_DIR / "dataset" / "student_feedback.csv"
PROCESSED_DATASET = BASE_DIR / "dataset" / "processed_feedback.csv"

REQUIRED_COLUMNS = ["feedback", "sentiment", "category"]

ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}


def load_dataset():
    if not RAW_DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATASET}"
        )

    return pd.read_csv(RAW_DATASET)


def validate_dataset(df):
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:
        df[column] = df[column].fillna("").astype(str).str.strip()

    df["sentiment"] = df["sentiment"].str.lower()
    df["category"] = df["category"].str.lower()

    df = df[
        (df["feedback"] != "") &
        (df["category"] != "")
    ]

    invalid_labels = set(df["sentiment"].unique()) - ALLOWED_SENTIMENTS

    if invalid_labels:
        raise ValueError(
            f"Invalid sentiment labels: {invalid_labels}"
        )

    df = df.drop_duplicates(subset=["feedback"])

    return df.reset_index(drop=True)


def process_dataset(df):
    df = df.copy()

    df["cleaned_feedback"] = df["feedback"].apply(
        preprocess_text
    )

    df = df[df["cleaned_feedback"] != ""]

    return df.reset_index(drop=True)


def display_statistics(df):
    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())

    print("\nCategory Distribution:")
    print(df["category"].value_counts())

    print("\nProcessed Feedback Samples:")
    print(
        df[["feedback", "cleaned_feedback", "sentiment"]].head()
    )


def main():
    print("Loading student feedback dataset...")

    df = load_dataset()
    print(f"Original records: {len(df)}")

    print("\nValidating dataset...")

    df = validate_dataset(df)
    print(f"Records after validation: {len(df)}")

    print("\nApplying NLP preprocessing...")

    processed_df = process_dataset(df)
    print(f"Final processed records: {len(processed_df)}")

    PROCESSED_DATASET.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    processed_df.to_csv(
        PROCESSED_DATASET,
        index=False,
        encoding="utf-8"
    )

    print("\nProcessed dataset saved successfully!")
    print(f"Saved at: {PROCESSED_DATASET}")

    display_statistics(processed_df)


if __name__ == "__main__":
    main()
