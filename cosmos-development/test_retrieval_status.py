from retrieval_config import RetrievalConfig
from retrieval_status import evaluate_vector_results


config = RetrievalConfig()


def make_results(
    qualifying_count,
    total_count=61
):

    return [

        {
            "id": f"chunk-{index + 1}",

            "similarity": (
                0.60
                if index < qualifying_count
                else 0.20
            )
        }

        for index in range(total_count)
    ]


def check_case( #all starts here
    name,
    results,
    expected_retained,
    expected_overflow,
    expected_exhausted,
    expected_limit
):

    result = evaluate_vector_results(
        results,
        config
    )

    status = result["retrieval_status"]

    assert len(
        result["retained_results"]
    ) == expected_retained

    assert (
        status["observed_overflow_count"]
        == expected_overflow
    )

    assert (
        status["overflow_detected"]
        == (expected_overflow > 0)
    )

    assert (
        status["exhausted"]
        == expected_exhausted
    )

    assert (
        status["limit_reached"]
        == expected_limit
    )

    assert (
        status["database_wide_completeness_verified"]
        is False
    )

    print(f"{name} - PASSED")


check_case(
    "No qualifying candidates",
    make_results(0),
    0, 0, True, False
)

check_case(
    "Two qualifying candidates",
    make_results(2),
    2, 0, True, False
)

check_case(
    "Nineteen qualifying candidates",
    make_results(19),
    19, 0, True, False
)

check_case(
    "Fifty-nine qualifying candidates",
    make_results(59),
    59, 0, True, False
)

check_case(
    "Exactly sixty qualifying candidates",
    make_results(60),
    60, 0, True, True
)

check_case(
    "Sixty-one qualifying candidates",
    make_results(61),
    60, 1, False, True
)

check_case(
    "Fewer available database results",
    make_results(6, total_count=6),
    6, 0, True, False
)

check_case(
    "Empty database results",
    [],
    0, 0, True, False
)

check_case(
    "Inclusive similarity threshold",
    [
        {"id": "chunk-1", "similarity": 0.350001},
        {"id": "chunk-2", "similarity": 0.35},
        {"id": "chunk-3", "similarity": 0.349999}
    ],
    2, 0, True, False
)


# Verify configuration defaults.

assert config.vector_top_k == 61

assert config.max_vector_candidates == 60

assert config.full_text_top_k == 5

assert config.min_vector_similarity == 0.35

print("Default configuration - PASSED")


# Verify invalid configurations are rejected.

invalid_configurations = [

    {"max_vector_candidates": 0},

    {"vector_lookahead": 0},

    {"max_vector_candidates": 100},

    {"min_vector_similarity": 1.5},

    {"min_vector_similarity": float("nan")},

    {"full_text_top_k": True}
]

for invalid_config in invalid_configurations:

    try:

        RetrievalConfig(**invalid_config)

    except ValueError:

        print("Invalid configuration rejected - PASSED")

    else:

        raise AssertionError(
            "Invalid configuration was accepted."
        )


print("\nAll retrieval status tests passed.")