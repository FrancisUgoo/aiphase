def prepare_evidence(candidates: list) -> list:

    evidence = []

    for index, candidate in enumerate(
        candidates,
        start=1
    ):

        evidence.append({
            "source_id": f"S{index}",
            "chunk_id": candidate["id"],
            "page_id": candidate["page_id"],
            "notebook_id": candidate["notebook_id"],
            "section_id": candidate["section_id"],
            "notebook_title": candidate["notebook_title"],
            "section_title": candidate["section_title"],
            "page_title": candidate["page_title"],
            "text": candidate["text"],
            "context": candidate.get("context", ""),
            "source_url": candidate.get("source_url"),
            "vector_rank": candidate.get("vector_rank"),
            "full_text_rank": candidate.get("full_text_rank"),
            "vector_similarity": candidate.get(
                "vector_similarity"
            ),
            "retrieved_by": candidate.get(
                "retrieved_by",
                []
            )
        })

    return evidence



#what about source_url for pictures, to let users view picture link
def prepare_model_evidence(evidence: list) -> list:

    return [
        {
            "source_id": item["source_id"],
            "page_title": item["page_title"],
            "section_title": item["section_title"],
            "text": item["text"],
            "context": item["context"],
            "vector_rank": item["vector_rank"],
            "full_text_rank": item["full_text_rank"],
            "vector_similarity": item["vector_similarity"],
            "retrieved_by": item["retrieved_by"]
        }
        for item in evidence
    ]