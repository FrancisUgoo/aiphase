from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService


ai = AIClient()


with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    question = input("\nEnter your question: ").strip()

    results = retrieval.vector_search(
        question,
        top_k=3
    )

    print("\nQuestion:", question)

    print("Results found:", len(results))

    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        similarity = result["similarity"]

        distance = 1 - similarity

        print(f"\nRank: {rank}")

        print("Page:", result["page_title"])

        print("Cosine distance:", round(distance, 6))

        print("Cosine similarity:", round(similarity, 6))

        print("Text:", result["text"])

        print("-" * 60)