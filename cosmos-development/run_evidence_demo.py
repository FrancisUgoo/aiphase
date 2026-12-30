import json

from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService

from evidence_utils import (
    prepare_evidence,
    prepare_model_evidence
)


ai = AIClient()


with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    question = input(
        "\nEnter your question: "
    ).strip()

    result = retrieval.candidate_union_search(
        question
    )

    evidence = prepare_evidence(
        result["candidates"]
    )

    model_evidence = prepare_model_evidence(
        evidence
    )

    print("\nAPPLICATION EVIDENCE:")

    print(
        json.dumps(
            evidence,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nMODEL EVIDENCE:")

    print(
        json.dumps(
            model_evidence,
            indent=4,
            ensure_ascii=False
        )
    )

    assert len(evidence) == len(
        result["candidates"]
    )

    assert len(model_evidence) == len(evidence)

    source_ids = [
        item["source_id"]
        for item in evidence
    ]

    assert len(source_ids) == len(set(source_ids))

    excluded_fields = {
        "embedding",
        "chunk_id",
        "page_id",
        "notebook_id",
        "section_id",
        "source_url"
    }

    for item in model_evidence:

        assert not (
            excluded_fields & item.keys()
        )

    print("\nAll evidence preparation checks passed.")