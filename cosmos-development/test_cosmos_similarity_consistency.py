from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService
from similarity_utils import cosine_similarity


QUESTION = (
    "Who is permitted to view a patient's "
    "clinical information?"
)

TOLERANCE = 1e-5

ai = AIClient()

embedding_result = ai.embed(QUESTION)

query_embedding = embedding_result["embedding"]

with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    results = retrieval.vector_search(

        QUESTION,

        top_k=6,

        embedding_result=embedding_result
    )

    assert results, "No vector results returned."

    container = db.get_container(
        "chunks_v1"
    )

    print("\nCOSINE SIMILARITY VERIFICATION")
    print("=" * 60)

    previous_similarity = None

    for rank, candidate in enumerate(
        results,
        start=1
    ):

        stored_chunk = container.read_item(

            item=candidate["id"],

            partition_key=retrieval.workspace_id
        )

        assert stored_chunk["embedding_model"] == (
            embedding_result["model"]
        )

        assert stored_chunk["embedding_dimensions"] == (
            embedding_result["dimensions"]
        )

        stored_embedding = stored_chunk["embedding"]

        cosmos_score = candidate["similarity"]

        local_similarity = cosine_similarity(

            query_embedding,

            stored_embedding
        )

        difference = abs(
            cosmos_score - local_similarity
        )

        print(f"\nRank: {rank}")

        print(
            "Page:",
            candidate["page_title"]
        )

        print(
            f"Cosmos DB score: {cosmos_score:.9f}"
        )

        print(
            f"Local similarity: {local_similarity:.9f}"
        )

        print(
            f"Absolute difference: {difference:.9f}"
        )

        assert difference <= TOLERANCE, (

            "Cosmos DB score differs from "
            "independently calculated cosine similarity."
        )

        if previous_similarity is not None:

            assert cosmos_score <= (
                previous_similarity + TOLERANCE
            ), "Unexpected vector ranking order."

        previous_similarity = cosmos_score

        print("Consistency check - PASSED")

    print(
        "\nAll cosine similarity consistency checks passed."
    )