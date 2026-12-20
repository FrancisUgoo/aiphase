import math

from similarity_utils import cosine_similarity


test_cases = [
    ([1, 0], [1, 0], 1.0),
    ([1, 0], [0, 1], 0.0),
    ([1, 0], [-1, 0], -1.0),
    ([1, 1], [1, 0], 1 / math.sqrt(2)),
    ([1, 2, 3], [2, 4, 6], 1.0)
]


for vector_a, vector_b, expected in test_cases:

    result = cosine_similarity(
        vector_a,
        vector_b
    )

    assert math.isclose(
        result,
        expected,
        abs_tol=1e-9
    )

    print(
        f"{vector_a} and {vector_b}: "
        f"{result:.6f} - PASSED"
    )


print("\nAll similarity tests passed.")