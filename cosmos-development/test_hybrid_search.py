from cosmos_db import CosmosDB
from ai_client import AIClient
from retrieval_service import RetrievalService
from query_utils import extract_search_terms


ai = AIClient()

with CosmosDB() as db:

    retrieval = RetrievalService(db, ai)

    question = input(
        "\nEnter your question: "
    ).strip()

    vector_weight = float(
        input("Vector weight [1.0]: ").strip()
        or "1.0"
    )

    full_text_weight = float(
        input("Full-text weight [1.0]: ").strip()
        or "1.0"
    )

    search_terms = extract_search_terms(question)

    results = retrieval.hybrid_search(
        question,
        top_k=3,
        vector_weight=vector_weight,
        full_text_weight=full_text_weight
    )

    print("\nQuestion:", question)

    print("Search terms:", search_terms)

    print("Vector weight:", vector_weight)

    print("Full-text weight:", full_text_weight)

    print("Results found:", len(results))

    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print("Page:", result["page_title"])

        print("Text:", result["text"])

        print("-" * 60)