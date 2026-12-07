
"""
Text Summarization Module
SmartFeedback AI - Student Feedback Analyzer

Uses TF-IDF sentence and document ranking
to generate extractive summaries.
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text):
    """Split text into individual sentences."""

    if not isinstance(text, str) or not text.strip():
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def rank_texts(text_list, num_items=3):
    """Rank text items using TF-IDF and similarity."""

    if not text_list or num_items <= 0:
        return []

    valid_texts = [
        str(text).strip()
        for text in text_list
        if text is not None and str(text).strip()
    ]

    if not valid_texts:
        return []

    if len(valid_texts) <= num_items:
        return valid_texts

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(valid_texts)

    except ValueError:
        return valid_texts[:num_items]

    # Calculate TF-IDF importance.
    importance_scores = matrix.sum(axis=1).A1

    # Calculate similarity between text items.
    similarity_matrix = cosine_similarity(matrix)
    similarity_scores = similarity_matrix.sum(axis=1)

    # Combine both scores.
    final_scores = importance_scores + (0.1 * similarity_scores)

    # Select the highest-ranked items.
    ranked_indices = final_scores.argsort()[::-1][:num_items]

    # Restore original order.
    selected_indices = sorted(ranked_indices)

    return [valid_texts[index] for index in selected_indices]


def summarize_text(text, num_sentences=3):
    """Generate an extractive summary from normal text."""

    if not isinstance(text, str) or not text.strip():
        return ""

    sentences = split_sentences(text)

    if not sentences:
        return ""

    selected_sentences = rank_texts(
        sentences,
        num_items=num_sentences
    )

    return " ".join(selected_sentences)


def summarize_feedback_list(feedback_list, num_sentences=3):
    """
    Generate an overall summary from multiple feedback records.

    Each feedback record is treated as an individual document.
    This also supports preprocessed text without punctuation.
    """

    if not feedback_list or num_sentences <= 0:
        return ""

    valid_feedback = [
        str(feedback).strip()
        for feedback in feedback_list
        if feedback is not None and str(feedback).strip()
    ]

    if not valid_feedback:
        return ""

    selected_feedback = rank_texts(
        valid_feedback,
        num_items=num_sentences
    )

    return "\n".join(selected_feedback)


if __name__ == "__main__":

    sample_feedback = [
        "The teachers explain concepts clearly.",
        "Laboratory equipment is outdated and needs improvement.",
        "Placement training sessions are very useful.",
        "The library should provide more technical books.",
        "The teaching quality is excellent.",
        "The college should improve classroom facilities."
    ]

    print("SmartFeedback AI - Text Summarization")
    print("=" * 50)

    summary = summarize_feedback_list(
        sample_feedback,
        num_sentences=3
    )

    print("\nOriginal Feedback Records:")

    for index, feedback in enumerate(sample_feedback, start=1):
        print(f"{index}. {feedback}")

    print("\nGenerated Summary:")

    for sentence in summary.splitlines():
        print("- " + sentence)

    print("\nSummarization completed successfully!")
