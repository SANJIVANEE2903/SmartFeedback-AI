
import re
import html

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

IMPORTANT_WORDS = {"not", "no", "nor", "never", "very", "too"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - IMPORTANT_WORDS


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = html.unescape(text).lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    contractions = {
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not"
    }

    for contraction, replacement in contractions.items():
        text = text.replace(contraction, replacement)

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_text(text):
    return re.findall(r"[a-z]+", text)


def remove_stopwords(tokens):
    return [word for word in tokens if word not in STOP_WORDS]


def apply_stemming(tokens):
    return [stemmer.stem(word) for word in tokens]


def preprocess_text(text):
    normalized = normalize_text(text)
    tokens = tokenize_text(normalized)
    filtered_tokens = remove_stopwords(tokens)
    stemmed_tokens = apply_stemming(filtered_tokens)

    return " ".join(stemmed_tokens)


def preprocess_feedback_list(feedback_list):
    return [preprocess_text(feedback) for feedback in feedback_list]


if __name__ == "__main__":
    sample = (
        "The teaching quality is excellent, "
        "but the laboratory facilities are not good!"
    )

    print("Original Feedback:")
    print(sample)

    print("\nProcessed Feedback:")
    print(preprocess_text(sample))
