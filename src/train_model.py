
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "processed_feedback.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"


def load_data():
    print("Loading processed dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run python -m src.prepare_data first."
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = ["cleaned_feedback", "sentiment"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError("Required dataset columns are missing.")

    df = df.dropna(subset=required_columns)
    df = df[df["cleaned_feedback"].str.strip() != ""]

    X = df["cleaned_feedback"]
    y = df["sentiment"]

    print(f"Total training records available: {len(df)}")

    return X, y


def build_model():
    print("\nBuilding TF-IDF + Logistic Regression model...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    return model


def train_model():
    X, y = load_data()

    if y.nunique() < 2:
        raise ValueError("At least two sentiment classes are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    model = build_model()

    print("\nTraining model...")
    model.fit(X_train, y_train)

    print("Training completed!")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel Evaluation")
    print("-------------------------")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")
    print(f"Model location: {MODEL_PATH}")

    return model


if __name__ == "__main__":
    train_model()
