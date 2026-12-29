import json

from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService
from retrieval_config import RetrievalConfig


question = input(
    "\nEnter your question: "
).strip()

config = RetrievalConfig()

ai = AIClient()

with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    result = retrieval.candidate_union_search(
        question,
        config=config
    )

    candidates = result["candidates"]

    status = result["retrieval_status"]

    statistics = result["statistics"]

    print("\nRETRIEVAL CONFIGURATION")
    print("=" * 60)

    print(
        "Vector query top-K:",
        config.vector_top_k
    )

    print(
        "Maximum retained vector candidates:",
        config.max_vector_candidates
    )

    print(
        "Minimum cosine similarity:",
        config.min_vector_similarity
    )

    print(
        "Full-text top-K:",
        config.full_text_top_k
    )

    print("\nRETRIEVAL STATUS")
    print("=" * 60)

    print(
        json.dumps(status, indent=4)
    )

    print("\nSTATISTICS")
    print("=" * 60)

    print(
        json.dumps(statistics, indent=4)
    )

    print("\nFINAL CANDIDATES")
    print("=" * 60)

    for position, candidate in enumerate(
        candidates,
        start=1
    ):

        print(f"\nCandidate {position}")

        print(
            "ID:",
            candidate["id"]
        )

        print(
            "Page:",
            candidate["page_title"]
        )

        print(
            "Vector rank:",
            candidate["vector_rank"]
        )

        print(
            "Full-text rank:",
            candidate["full_text_rank"]
        )

        similarity = candidate["vector_similarity"]

        distance = candidate["cosine_distance"]

        print(

            "Cosine similarity:",

            f"{similarity:.6f}"
            if similarity is not None
            else "Unavailable"
        )

        print(

            "Cosine distance:",

            f"{distance:.6f}"
            if distance is not None
            else "Unavailable"
        )

        print(
            "Retrieved by:",
            candidate["retrieved_by"]
        )

        print(
            "Retained by vector:",
            candidate["retained_by_vector"]
        )

        print(
            "Text:",
            candidate["text"]
        )

    # -----------------------------------------
    # Integration validation.
    # -----------------------------------------

    candidate_ids = [

        candidate["id"]

        for candidate in candidates
    ]

    assert len(candidate_ids) == len(
        set(candidate_ids)
    )

    assert len(candidates) <= (

        config.max_vector_candidates

        + config.full_text_top_k
    )

    assert statistics[
        "unique_candidates"
    ] == len(candidates)

    assert statistics[
        "retained_vector_results"
    ] <= config.max_vector_candidates

    assert statistics[
        "vector_results"
    ] <= config.vector_top_k

    assert statistics[
        "full_text_results"
    ] <= config.full_text_top_k

    assert status[
        "database_wide_completeness_verified"
    ] is False

    for candidate in candidates:

        assert "embedding" not in candidate

        assert "embedding_model" not in candidate

        assert "embedding_dimensions" not in candidate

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

        else:

            assert "full_text" in (
                candidate["retrieved_by"]
            )

    print(
        "\nAll live Candidate Union checks passed."
    )
