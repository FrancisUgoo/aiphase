import math


def cosine_similarity(
    vector_a: list,
    vector_b: list
) -> float:

    if not vector_a or not vector_b:
        raise ValueError("Vectors cannot be empty.")

    if len(vector_a) != len(vector_b):
        raise ValueError("Vector dimensions must match.")

    if not all(
        math.isfinite(value)
        for vector in (vector_a, vector_b)
        for value in vector
    ):
        raise ValueError("Vectors must contain finite values.")

    dot_product = math.fsum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(
        math.fsum(a * a for a in vector_a)
    )

    norm_b = math.sqrt(
        math.fsum(b * b for b in vector_b)
    )

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors are not supported.")

    similarity = dot_product / (norm_a * norm_b)

    return max(-1.0, min(1.0, similarity))