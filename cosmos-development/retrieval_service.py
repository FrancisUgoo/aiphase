import math

from cosmos_repository import CosmosRepository
from query_utils import extract_search_terms

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from similarity_utils import cosine_similarity

from retrieval_config import RetrievalConfig
from retrieval_status import evaluate_vector_results


class RetrievalService:

    def __init__(self, db, ai):

        self.repository = CosmosRepository(
            db,
            "chunks_v1"
        )

        self.ai = ai

        # Development-only scope ************************** add dynamic variables **************************************************************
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

                -- Existing source information.
                c.source_type,
                c.source_connection_id,
                c.source_url,
                c.source_id,
                c.content_type,

                -- Extended evidence metadata.
                c.provenance,
                c.authorship,
                c.temporal,

                -- Vector similarity.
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

                -- Existing source information.
                c.source_type,
                c.source_connection_id,
                c.source_url,
                c.source_id,
                c.content_type,

                -- Extended evidence metadata.
                c.provenance,
                c.authorship,
                c.temporal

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

                c.source_type,
                c.source_connection_id,
                c.source_url,
                c.source_id,
                c.content_type,

                c.provenance,
                c.authorship,
                c.temporal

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
        *,
        config=None
    ):

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        if config is None:
            config = RetrievalConfig()

        if not isinstance(config, RetrievalConfig):
            raise TypeError(
                "Invalid retrieval configuration."
            )

        started_at = perf_counter()

        # -----------------------------------------
        # 1. Generate the question embedding once.
        # -----------------------------------------

        def semantic_retrieval():

            embedding_result = self.ai.embed(question)

            results = self.vector_search(
                question,
                top_k=config.vector_top_k,
                embedding_result=embedding_result
            )

            return embedding_result, results

        # -----------------------------------------
        # 2. Execute both retrieval branches
        # concurrently.
        # -----------------------------------------

        with ThreadPoolExecutor(max_workers=2) as executor:

            vector_future = executor.submit(
                semantic_retrieval
            )

            full_text_future = executor.submit(
                self.full_text_search,
                question,
                top_k=config.full_text_top_k,
                include_embedding=True
            )

            embedding_result, vector_results = (
                vector_future.result()
            )

            full_text_results = (
                full_text_future.result()
            )

        query_embedding = embedding_result["embedding"]

        # ----------------------------------------_
        # 3. Evaluate the observed vector results.
        # ----------------------------------------_

        vector_evaluation = evaluate_vector_results(
            vector_results,
            config
        )

        retained_vector_results = ( #1 to 60 only, after sililarity checked
            vector_evaluation["retained_results"]
        )

        retrieval_status = dict( #dictory of stats of returned data
            vector_evaluation["retrieval_status"]
        )

        # -----------------------------------------
        # 4. Preserve the original vector ranks
        # and similarity values.
        # -----------------------------------------

        observed_vectors = {}
        #vector_results is every thing returned intially 1- 61 before evaluate_vector_results() was run
        for rank, chunk in enumerate(
            vector_results,
            start=1
        ):

            similarity = chunk["similarity"]

            observed_vectors[chunk["id"]] = {

                "vector_rank": rank,

                "vector_similarity": similarity,

                "cosine_distance": 1.0 - similarity
            }

        retained_vector_ids = {

            chunk["id"]

            for chunk in retained_vector_results
        }

        #vector_results is every thing returned intially 1- 61, so the ones >= similarity
        qualifying_vector_ids = {

            chunk["id"]

            for chunk in vector_results

            if chunk["similarity"]
            >= config.min_vector_similarity
        }

        #vector_results is every thing returned intially 1- 61, so the ones below similarity
        below_threshold_ids = {

            chunk["id"]

            for chunk in vector_results

            if chunk["similarity"]
            < config.min_vector_similarity
        }

        #so, its everything in original vector results >= similarity - only 1-60 that >= similarity
        #qualifying_vector_ids is vector_results before cutting/limiting to the max candidates and also >= similarity
        #retained_vector_ids is the results after cutting/limiting to the max candidates and also >= similarity
        overflow_ids = (
            qualifying_vector_ids
            - retained_vector_ids
        )

        candidates = {}

        # -----------------------------------------
        # 5. Add retained vector candidates.
        # -----------------------------------------

        for chunk in retained_vector_results:

            chunk_id = chunk["id"]

            candidate = dict(chunk)

            candidate.pop("similarity", None)

            candidate.pop("embedding", None)

            candidate.pop("embedding_model", None)

            candidate.pop("embedding_dimensions", None)

            candidate.update(
                observed_vectors[chunk_id]
            )

            candidate["full_text_rank"] = None

            candidate["retrieved_by"] = ["vector"]

            candidate["retained_by_vector"] = True

            candidates[chunk_id] = candidate

        # -----------------------------------------
        # 6. Merge independently retrieved
        # BM25 candidates..
        # -----------------------------------------

        duplicates_removed = 0

        lexical_preserved_count = 0

        for rank, chunk in enumerate(
            full_text_results,
            start=1
        ):

            chunk_id = chunk["id"]

            # Candidate already retained by vector
            # retrieval.

            if chunk_id in candidates:

                candidate = candidates[chunk_id]

                # Preserve extended metadata from either
                # retrieval branch without overwriting
                # existing populated values.

                metadata_fields = (
                    "source_type",
                    "source_connection_id",
                    "source_url",
                    "source_id",
                    "content_type",
                    "provenance",
                    "authorship",
                    "temporal"
                )

                for field in metadata_fields:

                    if candidate.get(field) is None:

                        candidate[field] = chunk.get(field)

                if candidate["full_text_rank"] is None:

                    candidate["full_text_rank"] = rank

                    candidate["retrieved_by"].append(
                        "full_text"
                    )

                duplicates_removed += 1

                continue
            #if not in retained vector list then add a new candidate    
            candidate = dict(chunk)

            candidate.pop("similarity", None)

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

            observed_vector = observed_vectors.get(
                chunk_id
            )

            # -------------------------------------
            # 6A. Observed by vector retrieval intially, and for instance was not included in candidates due to < similarity or its the 61th result  
            # So although it was discovered/observed in our intial search was not retained in candidate but was now found in fulltext, 
            # so found in both searches vector and full_text.
            # -------------------------------------

            if observed_vector is not None:

                candidate.update(
                    observed_vector
                )

                candidate["retrieved_by"] = [
                    "vector",
                    "full_text"
                ]

            # -------------------------------------
            # 6B. Retrieved exclusively by BM25.
            # -------------------------------------

            else:

                similarity = None

                if (
                    stored_embedding is not None
                    and stored_model == embedding_result["model"]
                    and stored_dimensions == embedding_result["dimensions"]
                ):

                    try:

                        similarity = cosine_similarity(
                            query_embedding,
                            stored_embedding
                        )

                    except (ValueError, TypeError, OverflowError):

                        # Invalid or unavailable embedding
                        # must not discard lexical evidence.

                        similarity = None

                candidate["vector_rank"] = None

                candidate["vector_similarity"] = similarity

                candidate["cosine_distance"] = (
                    1.0 - similarity
                    if similarity is not None
                    else None
                )

                candidate["retrieved_by"] = [
                    "full_text"
                ]

            candidate["full_text_rank"] = rank

            candidate["retained_by_vector"] = False

            candidates[chunk_id] = candidate

            lexical_preserved_count += 1

        # -----------------------------------------
        # 7. Evaluate BM25 recovery.
        # -----------------------------------------

        full_text_ids = {

            chunk["id"]

            for chunk in full_text_results
        }

        recovered_overflow_ids = (
            overflow_ids & full_text_ids
        )

        unrecovered_overflow_ids = (
            overflow_ids - full_text_ids
        )

        recovered_below_threshold_ids = (
            below_threshold_ids & full_text_ids
        )

        # Preserve the original vector retrieval
        # status. BM25 recovery does not prove
        # database-wide completeness.

        retrieval_status.update({

            "overflow_recovered_by_full_text":
                len(recovered_overflow_ids),

            "unrecovered_observed_overflow":
                len(unrecovered_overflow_ids),

            "below_threshold_recovered_by_full_text":
                len(recovered_below_threshold_ids),

            "all_observed_qualifying_vectors_in_union": (
                qualifying_vector_ids.issubset(
                    candidates.keys()
                )
            )
        })

        # -----------------------------------------
        # 8. Prepare the final retrieval result.
        # -----------------------------------------

        final_candidates = list(
            candidates.values()
        )

        elapsed_ms = (
            perf_counter() - started_at
        ) * 1000

        return {

            "question": question,

            "candidates": final_candidates,

            "retrieval_status": retrieval_status,

            "statistics": {

                "vector_results":
                    len(vector_results),

                "qualifying_vector_results":
                    len(qualifying_vector_ids),

                "retained_vector_results":
                    len(retained_vector_ids),

                "below_threshold_vector_results":
                    len(below_threshold_ids),

                "full_text_results":
                    len(full_text_results),

                "duplicates_removed":
                    duplicates_removed,

                "lexical_preserved_count":
                    lexical_preserved_count,

                "unique_candidates":
                    len(final_candidates),

                "elapsed_ms":
                    round(elapsed_ms, 2)
            }
        }





















