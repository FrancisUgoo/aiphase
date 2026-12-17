from cosmos_db import CosmosDB
from retrieval_service import RetrievalService
from query_utils import extract_search_terms


with CosmosDB() as db:

    retrieval = RetrievalService(db, ai=None)

    question = input("\nEnter your question: ").strip()

    search_terms = extract_search_terms(question)

    results = retrieval.full_text_search(
        question,
        top_k=3
    )

    print("\nQuestion:", question)

    print("Search terms:", search_terms)

    print("Results found:", len(results))

    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print("Page:", result["page_title"])

        print("Text:", result["text"])

        print("-" * 60)