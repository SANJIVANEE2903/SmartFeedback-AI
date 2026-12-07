
"""
Topic Modeling Module
SmartFeedback AI - Student Feedback Analyzer

Uses Latent Dirichlet Allocation (LDA) to discover
common topics in student feedback.
"""

from pathlib import Path

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "processed_feedback.csv"


def load_feedback():
    """Load cleaned feedback from the processed dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if "cleaned_feedback" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'cleaned_feedback' column."
        )

    feedback_list = (
        df["cleaned_feedback"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    return [text for text in feedback_list if text]


def identify_topics(feedback_list, num_topics=3, words_per_topic=5):
    """
    Identify common topics using LDA.

    Args:
        feedback_list: List of cleaned feedback strings.
        num_topics: Number of topics to discover.
        words_per_topic: Number of keywords per topic.

    Returns:
        List of dictionaries containing topic numbers and keywords.
    """

    feedback_list = [
        str(text).strip()
        for text in feedback_list
        if text is not None and str(text).strip()
    ]

    if not feedback_list:
        return []

    vectorizer = CountVectorizer(
        max_features=1000,
        min_df=1,
        max_df=1.0
    )

    try:
        document_matrix = vectorizer.fit_transform(feedback_list)
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()

    if len(feature_names) == 0:
        return []

    actual_topics = min(num_topics, len(feedback_list), len(feature_names))

    lda_model = LatentDirichletAllocation(
        n_components=actual_topics,
        random_state=42,
        max_iter=20,
        learning_method="batch"
    )

    lda_model.fit(document_matrix)

    topics = []

    for topic_index, topic_weights in enumerate(lda_model.components_):

        top_word_indices = topic_weights.argsort()[-words_per_topic:][::-1]

        top_words = [
            feature_names[index]
            for index in top_word_indices
        ]

        topics.append({
            "topic": topic_index + 1,
            "keywords": top_words
        })

    return topics


def display_topics(topics):
    """Display discovered topics in a readable format."""

    print("\nDiscovered Student Feedback Topics")
    print("=" * 45)

    if not topics:
        print("No topics could be identified.")
        return

    for topic in topics:
        print(f"\nTopic {topic['topic']}:")
        print(", ".join(topic["keywords"]))

    print("\n" + "=" * 45)


def main():
    print("Loading processed student feedback...")

    feedback_list = load_feedback()

    print(f"Total feedback records: {len(feedback_list)}")

    print("\nApplying LDA topic modeling...")

    topics = identify_topics(
        feedback_list,
        num_topics=3,
        words_per_topic=5
    )

    display_topics(topics)


if __name__ == "__main__":
    main()
