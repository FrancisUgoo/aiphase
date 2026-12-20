from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService


ai = AIClient()

with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    question = input(
        "\nEnter your question: "
    ).strip()

    vector_top_k = int(
        input("Vector top-K [3]: ").strip() or "3"
    )

    full_text_top_k = int(
        input("Full-text top-K [3]: ").strip() or "3"
    )

    result = retrieval.candidate_union_search(
        question,
        vector_top_k=vector_top_k,
        full_text_top_k=full_text_top_k
    )

    print(f"\nQuestion: {result['question']}")

    print("\nRetrieval statistics:")

    for key, value in result["statistics"].items():

        print(f"{key}: {value}")

    print("=" * 60)

    for position, chunk in enumerate(
        result["candidates"],
        start=1
    ):

        similarity = chunk["vector_similarity"]

        similarity_display = (
            f"{similarity:.6f}"
            if similarity is not None
            else "Unavailable"
        )

        print(f"\nCandidate: {position}")
        print(f"Chunk ID: {chunk['id']}")
        print(f"Page: {chunk['page_title']}")
        print(f"Vector rank: {chunk['vector_rank']}")
        print(f"Full-text rank: {chunk['full_text_rank']}")
        print(f"Cosine similarity: {similarity_display}")
        print(f"Retrieved by: {chunk['retrieved_by']}")
        print(f"Text: {chunk['text']}")

        print("-" * 60)