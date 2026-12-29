from retrieval_service import RetrievalService
from retrieval_config import RetrievalConfig


class FakeAI:

    def __init__(self):

        self.embedding_calls = 0

    def embed(self, question):

        self.embedding_calls += 1

        return {

            "embedding": [1.0, 0.0],

            "model": "test-model",

            "dimensions": 2
        }


def make_chunk(index, similarity=None):

    chunk = {

        "id": f"chunk-{index}",

        "notebook_id": "test-notebook",

        "section_id": "test-section",

        "page_id": f"page-{index}",

        "notebook_title": "Test Notebook",

        "section_title": "Test Section",

        "page_title": f"Test Page {index}",

        "text": f"Test evidence {index}",

        "context": "",

        "source_url": None
    }

    if similarity is not None:

        chunk["similarity"] = similarity

    return chunk


def make_bm25_chunk(
    index,
    embedding=None,
    model="test-model"
):

    chunk = make_chunk(index)

    if embedding is not None:

        chunk.update({

            "embedding": embedding,

            "embedding_model": model,

            "embedding_dimensions": len(embedding)
        })

    return chunk


def make_service(
    vector_results,
    full_text_results
):

    service = RetrievalService.__new__(
        RetrievalService
    )

    service.ai = FakeAI()

    service.vector_calls = []

    service.full_text_calls = []

    def vector_search(
        question,
        top_k=3,
        *,
        embedding_result=None
    ):

        service.vector_calls.append(top_k)

        assert embedding_result is not None

        return [
            dict(chunk)
            for chunk in vector_results[:top_k]
        ]

    def full_text_search(
        question,
        top_k=3,
        *,
        include_embedding=False
    ):

        service.full_text_calls.append(top_k)

        assert include_embedding is True

        return [
            dict(chunk)
            for chunk in full_text_results[:top_k]
        ]

    service.vector_search = vector_search

    service.full_text_search = full_text_search

    return service

#next() → Returns the first matching candidate. If no matching candidate exists, next() raises a StopIteration exception
def get_candidate(result, index):

    return next(

        chunk

        for chunk in result["candidates"]

        if chunk["id"] == f"chunk-{index}"
    )


def run_search(service, config=None):

    if config is None:

        config = RetrievalConfig()

    result = service.candidate_union_search(
        "Test retrieval",
        config=config
    )

    # Common integration invariants.

    assert service.ai.embedding_calls == 1

    assert service.vector_calls == [
        config.vector_top_k
    ]

    assert service.full_text_calls == [
        config.full_text_top_k
    ]

    candidates = result["candidates"]

    candidate_ids = [
        chunk["id"]
        for chunk in candidates
    ]
    #use set() to check for duplicates
    assert len(candidate_ids) == len(set(candidate_ids))

    assert len(candidates) <= (
        config.max_vector_candidates
        + config.full_text_top_k
    )

    assert result["statistics"]["unique_candidates"] == (
        len(candidates)
    )

    assert result["retrieval_status"][
        "database_wide_completeness_verified"
    ] is False

    for candidate in candidates:

        assert "embedding" not in candidate

        assert "embedding_model" not in candidate

        assert "embedding_dimensions" not in candidate

        assert "similarity" not in candidate

        similarity = candidate["vector_similarity"]

        distance = candidate["cosine_distance"]

        if similarity is not None:

            assert -1.0 <= similarity <= 1.0

            assert abs(
                similarity + distance - 1.0
            ) < 1e-9

        else:

            assert distance is None

        if candidate["retained_by_vector"]:

            assert similarity >= (
                config.min_vector_similarity
            )

    return result


# -----------------------------------------
# Test 1: Ordinary overlapping retrieval.
# -----------------------------------------

service = make_service(

    [
        make_chunk(1, 0.80),
        make_chunk(2, 0.60),
        make_chunk(3, 0.40)
    ],

    [
        make_bm25_chunk(2),
        make_bm25_chunk(1)
    ]
)

result = run_search(service)

assert len(result["candidates"]) == 3

assert result["statistics"]["duplicates_removed"] == 2

candidate = get_candidate(result, 1)

assert candidate["vector_rank"] == 1

assert candidate["full_text_rank"] == 2

assert candidate["vector_similarity"] == 0.80

assert candidate["retained_by_vector"] is True

assert candidate["retrieved_by"] == [
    "vector",
    "full_text"
]

print("Ordinary overlapping retrieval - PASSED")


# -----------------------------------------
# Test 2: Inclusive threshold.
# -----------------------------------------

service = make_service(

    [
        make_chunk(1, 0.80),
        make_chunk(2, 0.35),
        make_chunk(3, 0.349999)
    ],

    []
)

result = run_search(service)

assert len(result["candidates"]) == 2

assert get_candidate(result, 2)[
    "vector_similarity"
] == 0.35

print("Inclusive similarity threshold - PASSED")


# -----------------------------------------
# Test 3: Below-threshold BM25 recovery.
# -----------------------------------------

service = make_service(

    [
        make_chunk(1, 0.70),
        make_chunk(2, 0.20)
    ],

    [
        make_bm25_chunk(2)
    ]
)

result = run_search(service)

candidate = get_candidate(result, 2)

assert candidate["vector_rank"] == 2

assert candidate["full_text_rank"] == 1

assert candidate["vector_similarity"] == 0.20

assert candidate["retained_by_vector"] is False

assert candidate["retrieved_by"] == [
    "vector",
    "full_text"
]

assert result["retrieval_status"][
    "below_threshold_recovered_by_full_text"
] == 1

print("Below-threshold BM25 recovery - PASSED")


# -----------------------------------------
# Test 4: BM25-only local cosine similarity.
# -----------------------------------------

service = make_service(

    [
        make_chunk(1, 0.80)
    ],

    [
        make_bm25_chunk(
            2,
            embedding=[0.6, 0.8]
        )
    ]
)

result = run_search(service)

candidate = get_candidate(result, 2)

assert candidate["vector_rank"] is None

assert candidate["full_text_rank"] == 1

assert abs(
    candidate["vector_similarity"] - 0.60
) < 1e-9

assert candidate["retrieved_by"] == [
    "full_text"
]

print("BM25-only cosine similarity - PASSED")


# -----------------------------------------
# Test 5: Missing BM25 embedding.
# -----------------------------------------

service = make_service(

    [],

    [
        make_bm25_chunk(1)
    ]
)

result = run_search(service)

candidate = get_candidate(result, 1)

assert candidate["vector_similarity"] is None

assert candidate["cosine_distance"] is None

assert len(result["candidates"]) == 1

print("Missing BM25 embedding preserved - PASSED")


# -----------------------------------------
# Test 6: Incompatible embedding model.
# -----------------------------------------

service = make_service(

    [],

    [
        make_bm25_chunk(
            1,
            embedding=[1.0, 0.0],
            model="old-model"
        )
    ]
)

result = run_search(service)

assert get_candidate(result, 1)[
    "vector_similarity"
] is None

print("Incompatible BM25 embedding preserved - PASSED")


# -----------------------------------------
# Test 7: Invalid zero embedding.
# -----------------------------------------

service = make_service(

    [],

    [
        make_bm25_chunk(
            1,
            embedding=[0.0, 0.0]
        )
    ]
)

result = run_search(service)

assert get_candidate(result, 1)[
    "vector_similarity"
] is None

print("Invalid BM25 embedding preserved - PASSED")


# -----------------------------------------
# Test 8: Unrecovered vector overflow.
# -----------------------------------------

vector_results = [

    make_chunk(index, 0.60)

    for index in range(1, 62)
]

service = make_service(
    vector_results,
    []
)

result = run_search(service)

status = result["retrieval_status"]

assert len(result["candidates"]) == 60

assert status["overflow_detected"] is True

assert status["exhausted"] is False

assert status["limit_reached"] is True

assert status[
    "unrecovered_observed_overflow"
] == 1

assert status[
    "all_observed_qualifying_vectors_in_union"
] is False

print("Unrecovered vector overflow - PASSED")


# -----------------------------------------
# Test 9: BM25 recovers candidate 61.
# -----------------------------------------

service = make_service(

    vector_results,

    [
        make_bm25_chunk(61),
        make_bm25_chunk(1)
    ]
)

result = run_search(service)

status = result["retrieval_status"]

assert len(result["candidates"]) == 61

assert status["overflow_detected"] is True

assert status["exhausted"] is False

assert status["limit_reached"] is True

assert status[
    "overflow_recovered_by_full_text"
] == 1

assert status[
    "unrecovered_observed_overflow"
] == 0

assert status[
    "all_observed_qualifying_vectors_in_union"
] is True

candidate = get_candidate(result, 61)

assert candidate["vector_rank"] == 61

assert candidate["full_text_rank"] == 1

assert candidate["retained_by_vector"] is False

print("BM25 overflow recovery - PASSED")


# -----------------------------------------
# Test 10: Maximum Candidate Union size.
# -----------------------------------------

service = make_service(

    vector_results,

    [
        make_bm25_chunk(index)
        for index in range(62, 67)
    ]
)

result = run_search(service)

assert len(result["candidates"]) == 65

assert result["statistics"][
    "retained_vector_results"
] == 60

assert result["statistics"][
    "full_text_results"
] == 5

print("Maximum Candidate Union size - PASSED")


# -----------------------------------------
# Test 11: Empty retrieval.
# -----------------------------------------

service = make_service(
    [],
    []
)

result = run_search(service)

assert result["candidates"] == []

assert result["statistics"][
    "unique_candidates"
] == 0

print("Empty retrieval - PASSED")


# -----------------------------------------
# Test 12: Custom retrieval configuration.
# -----------------------------------------

config = RetrievalConfig(

    max_vector_candidates=2,

    vector_lookahead=1,

    min_vector_similarity=0.50,

    full_text_top_k=1
)

service = make_service(

    [
        make_chunk(1, 0.90),
        make_chunk(2, 0.80),
        make_chunk(3, 0.70)
    ],

    [
        make_bm25_chunk(4),
        make_bm25_chunk(5)
    ]
)

result = run_search(
    service,
    config
)

assert len(result["candidates"]) == 3

assert result["retrieval_status"][
    "overflow_detected"
] is True

assert service.vector_calls == [3]

assert service.full_text_calls == [1]

print("Custom retrieval configuration - PASSED")


print(
    "\nAll 12 Candidate Union integration tests passed."
)