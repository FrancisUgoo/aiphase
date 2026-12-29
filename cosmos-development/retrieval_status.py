import math

from retrieval_config import RetrievalConfig


def evaluate_vector_results(
    vector_results: list,
    config: RetrievalConfig
) -> dict:

    if len(vector_results) > config.vector_top_k:
        raise ValueError(
            "More vector results returned than requested."
        )

    qualifying_results = []

    for rank, chunk in enumerate(
        vector_results,
        start=1
    ):

        similarity = chunk["similarity"]

        if (
            not isinstance(similarity, (int, float))
            or isinstance(similarity, bool)
            or not math.isfinite(similarity)
            or not -1.0 <= similarity <= 1.0
        ):
            raise ValueError(
                "Invalid vector similarity."
            )

        if similarity >= config.min_vector_similarity:

            candidate = dict(chunk)
            candidate["vector_rank"] = rank

            qualifying_results.append(candidate)

    retained_results = qualifying_results[
        :config.max_vector_candidates
    ]

    observed_count = len(qualifying_results)

    retained_count = len(retained_results)

    overflow_count = observed_count - retained_count

    overflow_detected = overflow_count > 0

    #ie the ones that meets the similarity score we want is less than the all the vector results returned. So, not all vector result meets the similarity score
    threshold_crossed = (
        observed_count < len(vector_results)
    )

    #the number of the actual vector result returned is actually smaller than the max number set
    available_results_exhausted = (
        len(vector_results) < config.vector_top_k
    )

    search_boundary_reached = (
        threshold_crossed
        or available_results_exhausted
    )

    exhausted = (
        search_boundary_reached
        and not overflow_detected
    )

    if overflow_detected:

        stop_reason = "maximum_candidates_reached"

    elif available_results_exhausted:

        stop_reason = "available_results_exhausted"

    elif threshold_crossed:

        stop_reason = "similarity_threshold_crossed"

    else:

        stop_reason = "query_limit_reached"

    retrieval_status = {

        "exhausted": exhausted,

        "search_boundary_reached":
            search_boundary_reached,

        "limit_reached": (
            retained_count
            >= config.max_vector_candidates
        ),

        "overflow_detected": overflow_detected,

        "stop_reason": stop_reason,

        "requested_top_k": config.vector_top_k,

        "maximum_retained_candidates":
            config.max_vector_candidates,

        "minimum_similarity":
            config.min_vector_similarity,

        "vector_results_returned":
            len(vector_results),

        "qualifying_candidates_observed":
            observed_count,

        "retained_vector_candidates":
            retained_count,

        "observed_overflow_count":
            overflow_count,

        "below_threshold_count": (
            len(vector_results) - observed_count
        ),

        "additional_qualifying_candidates_possible": (
            True
            if not search_boundary_reached
            else None
        ),

        "database_wide_completeness_verified": False
    }

    return {

        "retained_results": retained_results,

        "retrieval_status": retrieval_status
    }
