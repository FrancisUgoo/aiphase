import math

from cosmos_repository import CosmosRepository
from query_utils import extract_search_terms

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from similarity_utils import cosine_similarity


class RetrievalService:

    def __init__(self, db, ai):

        self.repository = CosmosRepository(
            db,
            "chunks_v1"
        )

        self.ai = ai

        # Development-only scope ************************** add dynamic variables
        self.workspace_id = "hospital-demo-workspace"
        self.tenant_id = "development-test-tenant"


    def vector_search(self, question, top_k=3, *, embedding_result=None):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not 1 <= top_k <= 100:
            raise ValueError("Invalid top_k value.")

        if embedding_result is None:
            embedding_result = self.ai.embed(question)

        query_embedding = embedding_result["embedding"]

        query = """
            SELECT TOP @top_k
                c.id,
                c.notebook_id,
                c.section_id,
                c.page_id,
                c.notebook_title,
                c.section_title,
                c.page_title,
                c.text,
                c.context,
                c.source_url,
                VectorDistance(
                    c.embedding,
                    @query_embedding
                ) AS similarity

            FROM c

            WHERE c.workspace_id = @workspace_id
                AND c.tenant_id = @tenant_id
                AND c.is_active = true
                AND c.embedding_model = @model
                AND c.embedding_dimensions = @dimensions

            ORDER BY VectorDistance(
                c.embedding,
                @query_embedding
            )
        """

        parameters = [
            {
                "name": "@top_k",
                "value": top_k
            },
            {
                "name": "@workspace_id",
                "value": self.workspace_id
            },
            {
                "name": "@tenant_id",
                "value": self.tenant_id
            },
            {
                "name": "@query_embedding",
                "value": query_embedding
            },
            {
                "name": "@model",
                "value": embedding_result["model"]
            },
            {
                "name": "@dimensions",
                "value": embedding_result["dimensions"]
            }
        ]

        return self.repository.query(
            query=query,
            parameters=parameters,
            partition_key=self.workspace_id
        )


    def full_text_search(self, question, top_k=3, *, include_embedding=False):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not 1 <= top_k <= 100:
            raise ValueError("Invalid top_k value.")

        search_terms = extract_search_terms(question, len(question.split()))

        if not search_terms:
            return []

        term_placeholders = ", ".join(
            f"@term{i}"
            for i in range(len(search_terms))
        )

        embedding_projection = (
            ", c.embedding, c.embedding_model, "
            "c.embedding_dimensions"
            if include_embedding
            else ""
        )

        query = f"""
            SELECT TOP @top_k
                c.id,
                c.notebook_id,
                c.section_id,
                c.page_id,
                c.notebook_title,
                c.section_title,
                c.page_title,
                c.text,
                c.context,
                c.source_url
                {embedding_projection}

            FROM c

            WHERE c.workspace_id = @workspace_id
                AND c.tenant_id = @tenant_id
                AND c.is_active = true
                AND FullTextContainsAny(
                    c.text,
                    {term_placeholders}
                )

            ORDER BY RANK FullTextScore(
                c.text,
                {term_placeholders}
            )
        """

        parameters = [
            {
                "name": "@top_k",
                "value": top_k
            },
            {
                "name": "@workspace_id",
                "value": self.workspace_id
            },
            {
                "name": "@tenant_id",
                "value": self.tenant_id
            }
        ]

        for i, term in enumerate(search_terms):

            parameters.append({
                "name": f"@term{i}",
                "value": term
            })

        return self.repository.ranked_query(
            query=query,
            parameters=parameters
        )



    def hybrid_search(
        self,
        question,
        top_k=3,
        vector_weight=1.0,
        full_text_weight=1.0
    ):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not 1 <= top_k <= 100:
            raise ValueError("Invalid top_k value.")

        weights = [vector_weight, full_text_weight]

        if not all(
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight > 0
            for weight in weights
        ):
            raise ValueError(
                "Weights must be positive finite numbers."
            )

        search_terms = extract_search_terms(question)

        if not search_terms:
            return self.vector_search(
                question,
                top_k=top_k
            )

        embedding_result = self.ai.embed(question)

        query_embedding = embedding_result["embedding"]

        term_placeholders = ", ".join(
            f"@term{i}"
            for i in range(len(search_terms))
        )

        query = f"""
            SELECT TOP @top_k
                c.id,
                c.notebook_id,
                c.section_id,
                c.page_id,
                c.notebook_title,
                c.section_title,
                c.page_title,
                c.text,
                c.context,
                c.source_url

            FROM c

            WHERE c.workspace_id = @workspace_id
                AND c.tenant_id = @tenant_id
                AND c.is_active = true
                AND c.embedding_model = @model
                AND c.embedding_dimensions = @dimensions

            ORDER BY RANK RRF(
                VectorDistance(
                    c.embedding,
                    @query_embedding
                ),
                FullTextScore(
                    c.text,
                    {term_placeholders}
                ),
                [{float(vector_weight)}, {float(full_text_weight)}]
            )
        """

        parameters = [
            {
                "name": "@top_k",
                "value": top_k
            },
            {
                "name": "@workspace_id",
                "value": self.workspace_id
            },
            {
                "name": "@tenant_id",
                "value": self.tenant_id
            },
            {
                "name": "@query_embedding",
                "value": query_embedding
            },
            {
                "name": "@model",
                "value": embedding_result["model"]
            },
            {
                "name": "@dimensions",
                "value": embedding_result["dimensions"]
            }
        ]

        for i, term in enumerate(search_terms):

            parameters.append({
                "name": f"@term{i}",
                "value": term
            })

        return self.repository.ranked_query(
            query=query,
            parameters=parameters
        )




    def candidate_union_search(
        self,
        question,
        vector_top_k=3,
        full_text_top_k=3
    ):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        for top_k in (vector_top_k, full_text_top_k):

            if (
                not isinstance(top_k, int)
                or isinstance(top_k, bool)
                or not 1 <= top_k <= 100
            ):
                raise ValueError("Invalid top_k value.")

        started_at = perf_counter()

        # 1. Execute retrieval concurrently.

        def semantic_retrieval():

            embedding_result = self.ai.embed(question)

            results = self.vector_search(
                question,
                top_k=vector_top_k,
                embedding_result=embedding_result
            )

            return embedding_result, results

        with ThreadPoolExecutor(max_workers=2) as executor:

            vector_future = executor.submit(
                semantic_retrieval
            )

            full_text_future = executor.submit(
                self.full_text_search,
                question,
                top_k=full_text_top_k,
                include_embedding=True
            )

            embedding_result, vector_results = (
                vector_future.result()
            )

            full_text_results = full_text_future.result()

        query_embedding = embedding_result["embedding"]

        # 2. Preserve all vector candidates.

        candidates = {}

        for rank, chunk in enumerate(
            vector_results,
            start=1
        ):

            candidate = dict(chunk)

            candidate["vector_rank"] = rank
            candidate["full_text_rank"] = None

            candidate["vector_similarity"] = (
                candidate.pop("similarity")
            )

            candidate["retrieved_by"] = ["vector"]

            candidates[chunk["id"]] = candidate

        # 3. Merge full-text candidates.

        for rank, chunk in enumerate(
            full_text_results,
            start=1
        ):

            chunk_id = chunk["id"]

            if chunk_id in candidates:

                candidates[chunk_id]["full_text_rank"] = rank

                candidates[chunk_id]["retrieved_by"].append(
                    "full_text"
                )

            else:

                candidate = dict(chunk)

                stored_embedding = candidate.pop(
                    "embedding",
                    None
                )

                stored_model = candidate.pop(
                    "embedding_model",
                    None
                )

                stored_dimensions = candidate.pop(
                    "embedding_dimensions",
                    None
                )

                similarity = None

                if (
                    stored_embedding is not None
                    and stored_model == embedding_result["model"]
                    and stored_dimensions
                        == embedding_result["dimensions"]
                ):

                    similarity = cosine_similarity(
                        query_embedding,
                        stored_embedding
                    )

                candidate["vector_rank"] = None
                candidate["full_text_rank"] = rank
                candidate["vector_similarity"] = similarity
                candidate["retrieved_by"] = ["full_text"]

                candidates[chunk_id] = candidate

        # 4. Prepare final candidates and statistics.

        final_candidates = list(candidates.values())

        elapsed_ms = (
            perf_counter() - started_at
        ) * 1000

        return {
            "question": question,
            "candidates": final_candidates,
            "statistics": {
                "vector_results": len(vector_results),
                "full_text_results": len(full_text_results),
                "duplicates_removed": (
                    len(vector_results)
                    + len(full_text_results)
                    - len(final_candidates)
                ),
                "unique_candidates": len(final_candidates),
                "elapsed_ms": round(elapsed_ms, 2)
            }
        }