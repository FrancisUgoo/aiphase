import re
import unicodedata


STOP_WORDS = {
    "a", "an", "the",
    "is", "are", "was", "were",
    "be", "been", "being",
    "what", "when", "where", "who",
    "which", "how",
    "do", "does", "did",
    "should", "would", "could",
    "can", "will",
    "to", "of", "in", "on", "at",
    "for", "from", "and", "or", "with",
    "it", "its", "this", "that",
    "they", "their", "them",
    "we", "our", "you", "your",
    "i", "my", "me"
}


CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "ain't": "not",
    "let's": "let us"
}


TOKEN_PATTERN = re.compile(
    r"\w+(?:[-./]\w+)*"
)


def normalize_query(question: str) -> str:

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    # 1. Normalize Unicode characters.

    text = unicodedata.normalize(
        "NFKC",
        question
    ).lower()

    # 2. Standardize apostrophes and hyphens.

    text = text.translate(str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-"
    }))

    # 3. Expand irregular contractions.

    for contraction, replacement in CONTRACTIONS.items():

        text = re.sub(
            rf"\b{re.escape(contraction)}\b",
            replacement,
            text
        )

    # 4. Expand regular negative contractions.

    text = re.sub(
        r"\b(\w+)n't\b",
        r"\1 not",
        text
    )

    # 5. Expand common contraction suffixes.

    suffixes = {
        "'re": " are",
        "'ve": " have",
        "'ll": " will",
        "'m": " am"
    }

    for suffix, replacement in suffixes.items():

        text = re.sub(
            rf"{re.escape(suffix)}\b",
            replacement,
            text
        )

    # 6. Remove possessive suffixes.

    text = re.sub(
        r"(?<=\w)'s\b",
        "",
        text
    )

    text = re.sub(
        r"(?<=\w)'(?!\w)",
        "",
        text
    )

    # 7. Normalize whitespace.

    return " ".join(text.split())


def extract_search_terms(
    question: str,
    max_terms: int = 20
) -> list[str]:

    if (
        not isinstance(max_terms, int)
        or isinstance(max_terms, bool)
        or max_terms < 1
    ):
        raise ValueError(
            "max_terms must be a positive integer."
        )

    normalized = normalize_query(question)

    tokens = TOKEN_PATTERN.findall(normalized)

    terms = [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]

    unique_terms = list(
        dict.fromkeys(terms)
    )

    return unique_terms[:max_terms]