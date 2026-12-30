from copy import deepcopy


def prepare_evidence(candidates: list) -> list:
    """
    Prepare complete application evidence from retrieved chunks.

    Preserve source identity, extended metadata, retrieval
    provenance, similarity scores and original source references.
    """

    evidence = []

    for index, candidate in enumerate(candidates, start=1):

        #deepcopy() creates a completely independent copy of an object, so changes to the copy don't affect the original object.
        provenance = deepcopy(
            candidate.get("provenance")
        )

        authorship = deepcopy(
            candidate.get("authorship")
        )

        temporal = deepcopy(
            candidate.get("temporal")
        )

        evidence.append({

            # Temporary identifier used by the LLM.
            "source_id": f"S{index}",

            # Internal application identity.
            "chunk_id": candidate["id"],
            "page_id": candidate["page_id"],
            "notebook_id": candidate["notebook_id"],
            "section_id": candidate["section_id"],

            # Human-readable source information.
            "notebook_title": candidate["notebook_title"],
            "section_title": candidate["section_title"],
            "page_title": candidate["page_title"],

            # Evidence content.
            "text": candidate["text"],
            "context": candidate.get("context", ""),

            # Existing source information.
            "source_type": candidate.get("source_type"),
            "source_connection_id": candidate.get(
                "source_connection_id"
            ),
            "original_source_id": candidate.get("source_id"),
            "content_type": candidate.get("content_type"),

            "source_url": candidate.get("source_url"),

            # Extended evidence metadata.
            "provenance": provenance,
            "authorship": authorship,
            "temporal": temporal,

            # Retrieval information.
            "vector_rank": candidate.get("vector_rank"),
            "full_text_rank": candidate.get("full_text_rank"),

            "vector_similarity": candidate.get(
                "vector_similarity"
            ),

            "retrieved_by": list(
                candidate.get("retrieved_by", [])
            )
        })

    return evidence


def prepare_model_evidence(evidence: list) -> list:
    """
    Prepare a reduced, human-readable evidence representation
    for the generation model.

    Excludes internal database identifiers and raw embeddings.

    Application evidence retains complete provenance and
    resolves source_id references to original source locations.
    """

    model_evidence = []

    for item in evidence:

        provenance = item.get("provenance") or {}

        temporal = item.get("temporal") or {}

        authorship = item.get("authorship") or {}

        source_locator = provenance.get(
            "source_locator"
        ) or {}

        model_evidence.append({

            # Citation identifier.
            "source_id": item["source_id"],

            # Human-readable source identity.
            "notebook_title": item["notebook_title"],
            "section_title": item["section_title"],
            "page_title": item["page_title"],

            # Evidence content.
            "text": item["text"],
            "context": item["context"],

            # Content classification.
            "source_type": (
                provenance.get("source_type")
                or item.get("source_type")
            ),

            "source_item_type": provenance.get(
                "source_item_type"
            ),

            "extraction_method": provenance.get(
                "extraction_method"
            ),

            "content_type": item.get("content_type"),

            # Human-readable location.
            "source_location": {
                "notebook": item["notebook_title"],
                "section": item["section_title"],
                "page": item["page_title"],
                "chunk_index": source_locator.get(
                    "chunk_index"
                )
            },

            # Authorship.
            "authorship": {
                "author_name": authorship.get("author_name"),
                "author_type": authorship.get("author_type")
            },

            # Temporal evidence.
            "temporal": {
                "source_created_at": temporal.get(
                    "source_created_at"
                ),

                "source_modified_at": temporal.get(
                    "source_modified_at"
                ),

                "recorded_at": temporal.get("recorded_at"),

                "effective_from": temporal.get(
                    "effective_from"
                ),

                "effective_to": temporal.get(
                    "effective_to"
                ),

                "supersedes": temporal.get(
                    "supersedes", []
                ),

                "superseded_by": temporal.get(
                    "superseded_by", []
                )
            },

            # Retrieval metadata.
            "vector_rank": item["vector_rank"],
            "full_text_rank": item["full_text_rank"],
            "vector_similarity": item["vector_similarity"],
            "retrieved_by": item["retrieved_by"]
        })

    return model_evidence