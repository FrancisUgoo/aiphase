from pathlib import Path


SOURCE = Path("retrieval_service.py").read_text()


METADATA_FIELDS = (
    "source_type",
    "source_connection_id",
    "source_url",
    "source_id",
    "content_type",
    "provenance",
    "authorship",
    "temporal"
)


def method_source(name, next_method):

    start = SOURCE.index(f"    def {name}(")

    end = SOURCE.index(
        f"    def {next_method}(",
        start
    )

    return SOURCE[start:end]


def test_vector_search_projects_all_metadata():

    source = method_source(
        "vector_search",
        "full_text_search"
    )

    for field in METADATA_FIELDS:

        assert f"c.{field}" in source


def test_full_text_search_projects_all_metadata():

    source = method_source(
        "full_text_search",
        "hybrid_search"
    )

    for field in METADATA_FIELDS:

        assert f"c.{field}" in source


def test_hybrid_search_projects_all_metadata():

    source = method_source(
        "hybrid_search",
        "candidate_union_search"
    )

    for field in METADATA_FIELDS:

        assert f"c.{field}" in source


def test_vector_and_full_text_metadata_are_consistent():

    vector_source = method_source(
        "vector_search",
        "full_text_search"
    )

    full_text_source = method_source(
        "full_text_search",
        "hybrid_search"
    )

    for field in METADATA_FIELDS:

        assert f"c.{field}" in vector_source
        assert f"c.{field}" in full_text_source


def test_candidate_union_preserves_metadata_from_both_branches():

    source = method_source(
        "candidate_union_search",
        "nonexistent_method"
    ) if "    def nonexistent_method(" in SOURCE else (
        SOURCE[SOURCE.index("    def candidate_union_search("):]
    )

    assert "if candidate.get(field) is None" in source

    for field in METADATA_FIELDS:

        assert f'"{field}"' in source


def test_raw_embeddings_are_removed_from_final_candidates():

    source = SOURCE[
        SOURCE.index("    def candidate_union_search("):
    ]

    assert 'candidate.pop("embedding", None)' in source


def test_similarity_and_rank_metadata_are_preserved():

    source = SOURCE[
        SOURCE.index("    def candidate_union_search("):
    ]

    assert '"vector_rank"' in source
    assert '"vector_similarity"' in source
    assert '"full_text_rank"' in source
    assert '"retrieved_by"' in source


def test_workspace_and_tenant_isolation_preserved():

    for name, next_method in (
        ("vector_search", "full_text_search"),
        ("full_text_search", "hybrid_search"),
        ("hybrid_search", "candidate_union_search")
    ):

        source = method_source(name, next_method)

        assert "c.workspace_id = @workspace_id" in source
        assert "c.tenant_id = @tenant_id" in source
        assert "c.is_active = true" in source