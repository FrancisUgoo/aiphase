import re


STOP_WORDS = {
    "a", "an", "the",
    "is", "are", "was", "were",
    "be", "been", "being",
    "what", "when", "where",
    "who", "which", "how",
    "do", "does", "did",
    "should", "would", "could",
    "can", "will",
    "to", "of", "in", "on",
    "at", "for", "from",
    "and", "or", "with",
    "it", "its", "this", "that",
    "they", "their", "them",
    "we", "our", "you", "your",
    "i", "my", "me"
}


def extract_search_terms(question, max_terms=50):

    tokens = re.findall(
        r"\b\w+\b",
        question.lower()
    )

    terms = [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]

    # Preserve the original order while removing duplicates
    unique_terms = list(dict.fromkeys(terms))

    return unique_terms[:max_terms]