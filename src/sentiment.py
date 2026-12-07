
import joblib
from pathlib import Path

from src.preprocessing import preprocess_text


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train_model first."
        )

    return joblib.load(MODEL_PATH)


def analyze_sentiment(feedback):
    model = load_model()

    cleaned_feedback = preprocess_text(feedback)

    if not cleaned_feedback.strip():
        raise ValueError("Please enter meaningful feedback.")

    prediction = model.predict([cleaned_feedback])[0]

    probabilities = model.predict_proba([cleaned_feedback])[0]

    confidence = float(max(probabilities)) * 100

    return {
        "feedback": feedback,
        "cleaned_feedback": cleaned_feedback,
        "sentiment": prediction,
        "confidence": round(confidence, 2)
    }


if __name__ == "__main__":

    test_feedback = [
        "The teachers are excellent and the classes are very useful.",
        "The laboratory equipment is poor and the facilities are bad.",
        "The college has classes from Monday to Friday."
    ]

    for feedback in test_feedback:

        result = analyze_sentiment(feedback)

        print("\nFeedback:", result["feedback"])
        print("Cleaned:", result["cleaned_feedback"])
        print("Sentiment:", result["sentiment"])
        print("Confidence:", result["confidence"], "%")
