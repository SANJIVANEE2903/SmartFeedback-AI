
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Preserve important negation words.
IMPORTANT_WORDS = {"not", "no", "nor", "never", "very", "too"}

STOP_WORDS = list(set(ENGLISH_STOP_WORDS) - IMPORTANT_WORDS)


def extract_keywords(feedback_list, top_n=10):

    if not feedback_list:
        return []

    feedback_list = [
        str(text).strip()
        for text in feedback_list
        if text and str(text).strip()
    ]

    if not feedback_list:
        return []

    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        max_features=1000
    )

    try:
        matrix = vectorizer.fit_transform(feedback_list)
    except ValueError:
        return []

    scores = matrix.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()

    ranked_keywords = sorted(
        zip(words, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {
            "keyword": word,
            "score": round(float(score), 4)
        }
        for word, score in ranked_keywords[:top_n]
    ]


if __name__ == "__main__":

    feedback = [
        "Teachers explain concepts clearly and provide good guidance.",
        "Laboratory equipment is outdated and needs improvement.",
        "The placement training sessions are very useful.",
        "The teaching quality is excellent."
    ]

    keywords = extract_keywords(feedback, top_n=10)

    print("\nExtracted Keywords:")

    for item in keywords:
        print(item["keyword"], ":", item["score"])
