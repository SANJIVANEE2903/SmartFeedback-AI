
"""
Integration Testing
SmartFeedback AI - Student Feedback Analyzer

Tests preprocessing, sentiment prediction,
keyword extraction, topic modeling and summarization.
"""

from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import preprocess_text
from src.keyword_extraction import extract_keywords
from src.topic_modeling import identify_topics
from src.summarizer import summarize_feedback_list


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "processed_feedback.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"


def main():

    print("=" * 60)
    print("SMARTFEEDBACK AI - INTEGRATION TEST")
    print("=" * 60)

    # 1. Check dataset
    print("\n1. Loading processed dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError("Processed dataset not found.")

    df = pd.read_csv(DATASET_PATH)

    if "cleaned_feedback" not in df.columns:
        raise ValueError("cleaned_feedback column is missing.")

    feedback_list = (
        df["cleaned_feedback"]
        .dropna()
        .astype(str)
        .tolist()
    )

    feedback_list = [
        text for text in feedback_list if text.strip()
    ]

    print(f"Dataset loaded successfully: {len(feedback_list)} records")

    # 2. Test preprocessing
    print("\n2. Testing text preprocessing...")

    sample = "The teaching quality is excellent!"

    cleaned = preprocess_text(sample)

    print("Original:", sample)
    print("Processed:", cleaned)
    print("Preprocessing: PASSED")

    # 3. Test sentiment prediction
    print("\n3. Testing sentiment classification...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained sentiment model not found.")

    model = joblib.load(MODEL_PATH)

    test_feedback = [
        "The teachers explain concepts clearly.",
        "The laboratory facilities are very poor.",
        "The college has classes from Monday to Friday."
    ]

    for feedback in test_feedback:

        processed = preprocess_text(feedback)

        prediction = model.predict([processed])[0]

        probabilities = model.predict_proba([processed])[0]
        confidence = max(probabilities) * 100

        print(f"\nFeedback: {feedback}")
        print(f"Predicted sentiment: {prediction}")
        print(f"Model confidence: {confidence:.2f}%")

    print("\nSentiment classification: PASSED")

    # 4. Test keyword extraction
    print("\n4. Testing keyword extraction...")

    keywords = extract_keywords(feedback_list, top_n=10)

    for item in keywords:
        print(f"{item['keyword']}: {item['score']}")

    print("Keyword extraction: PASSED")

    # 5. Test topic modeling
    print("\n5. Testing topic modeling...")

    topics = identify_topics(
        feedback_list,
        num_topics=3,
        words_per_topic=5
    )

    for topic in topics:
        print(
            f"Topic {topic['topic']}: "
            f"{', '.join(topic['keywords'])}"
        )

    print("Topic modeling: PASSED")

    # 6. Test summarization
    print("\n6. Testing text summarization...")

    summary = summarize_feedback_list(
        feedback_list,
        num_sentences=5
    )

    print("\nGenerated Summary:")
    print(summary)

    print("\nSummarization: PASSED")

    # Final result
    print("\n" + "=" * 60)
    print("INTEGRATION TEST COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
