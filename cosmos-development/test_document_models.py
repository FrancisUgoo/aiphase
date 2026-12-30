import json
import pytest

from document_models import (
    create_chunk,
    deterministic_id
)


@pytest.fixture
def sample_documents():

    notebook = {
        "id": "notebook-001",
        "tenant_id": "tenant-001",
        "workspace_id": "workspace-001",
        "source_type": "onenote",
        "source_connection_id": "connection-001",
        "title": "Hospital SOPs"
    }

    section = {
        "id": "section-001",
        "title": "Hospital Policies"
    }

    page = {
        "id": "page-001",
        "title": "Medical Equipment Maintenance",
        "content_version": 1,
        "source_modified_at": "2026-12-20T10:00:00Z",
        "source_created_at": "2026-06-10T10:00:00Z",
        "source": {
            "web_url": "https://example.com/page-001"
        }
    }

    embedding_result = {
        "embedding": [0.1, 0.2, 0.3],
        "model": "test-model",
        "dimensions": 3
    }

    return (
        notebook,
        section,
        page,
        embedding_result
    )


def build_chunk(sample_documents, **overrides):

    notebook, section, page, embedding = sample_documents

    arguments = {
        "notebook": notebook,
        "section": section,
        "page": page,
        "chunk_index": 0,
        "text": "Medical equipment requires maintenance.",
        "embedding_result": embedding
    }

    arguments.update(overrides)

    return create_chunk(**arguments)


def test_chunk_contains_extended_metadata(sample_documents):

    chunk = build_chunk(sample_documents)

    assert "provenance" in chunk
    assert "authorship" in chunk
    assert "temporal" in chunk


def test_default_provenance(sample_documents):

    chunk = build_chunk(sample_documents)

    provenance = chunk["provenance"]

    assert provenance["source_type"] == "onenote"

    assert provenance["source_connection_id"] == (
        "connection-001"
    )

    assert provenance["source_item_id"] == "page-001"

    assert provenance["source_item_type"] == "page_text"

    assert provenance["extraction_method"] == "native_text"


def test_default_authorship(sample_documents):

    chunk = build_chunk(sample_documents)

    assert chunk["authorship"] == {
        "author_id": None,
        "author_name": None,
        "author_type": None
    }


def test_temporal_metadata_uses_page_timestamps(
    sample_documents
):

    chunk = build_chunk(sample_documents)

    temporal = chunk["temporal"]

    assert temporal["source_created_at"] == (
        "2026-06-10T10:00:00+00:00"
    )

    assert temporal["source_modified_at"] == (
        "2026-12-20T10:00:00+00:00"
    )


def test_recorded_at_matches_ingestion_timestamp(
    sample_documents
):

    chunk = build_chunk(sample_documents)

    assert chunk["temporal"]["recorded_at"] == (
        chunk["last_ingested_at"]
    )


def test_deterministic_chunk_id_preserved(
    sample_documents
):

    notebook, section, page, embedding = sample_documents

    chunk = build_chunk(sample_documents)

    expected_id = deterministic_id(
        notebook["tenant_id"],
        notebook["workspace_id"],
        notebook["source_type"],
        "chunk",
        "page-001:text:page-text:0"
    )

    assert chunk["id"] == expected_id


def test_same_input_produces_same_chunk_id(
    sample_documents
):

    first = build_chunk(sample_documents)
    second = build_chunk(sample_documents)

    assert first["id"] == second["id"]


def test_embedding_fields_preserved(sample_documents):

    chunk = build_chunk(sample_documents)

    assert chunk["embedding"] == [0.1, 0.2, 0.3]
    assert chunk["embedding_model"] == "test-model"
    assert chunk["embedding_dimensions"] == 3


def test_existing_top_level_source_fields_preserved(
    sample_documents
):

    chunk = build_chunk(sample_documents)

    assert chunk["source_type"] == "onenote"

    assert chunk["source_connection_id"] == (
        "connection-001"
    )

    assert chunk["source_url"] == (
        "https://example.com/page-001"
    )

    assert chunk["source_id"] == "page-text"


def test_existing_permission_fields_preserved(
    sample_documents
):

    chunk = build_chunk(sample_documents)

    assert chunk["permission_status"] == "pending"

    assert chunk["permission_revision"] is None

    assert chunk["effective_permissions"]["allow_all"] is False


def test_custom_authorship_preserved(sample_documents):

    from evidence_metadata import create_authorship

    authorship = create_authorship(
        author_id="doctor-001",
        author_name="Dr. A",
        author_type="user"
    )

    chunk = build_chunk(
        sample_documents,
        authorship=authorship
    )

    assert chunk["authorship"]["author_id"] == "doctor-001"


def test_custom_provenance_preserved(sample_documents):

    from evidence_metadata import create_provenance

    provenance = create_provenance(
        source_type="onenote",
        source_item_id="image-001",
        source_item_type="image",
        extraction_method="ocr",
        asset_reference="blob://hospital/image-001"
    )

    chunk = build_chunk(
        sample_documents,
        content_type="image",
        source_id="image-001",
        provenance=provenance
    )

    assert chunk["provenance"]["source_item_id"] == (
        "image-001"
    )

    assert chunk["provenance"]["extraction_method"] == "ocr"


def test_custom_temporal_metadata_preserved(sample_documents):

    from evidence_metadata import create_temporal_metadata

    temporal = create_temporal_metadata(
        source_created_at="2026-06-10T10:00:00Z",
        source_modified_at="2026-12-20T10:00:00Z",
        recorded_at="2026-12-30T10:00:00Z",
        supersedes=["older-chunk"]
    )

    chunk = build_chunk(
        sample_documents,
        temporal=temporal
    )

    assert chunk["temporal"]["supersedes"] == [
        "older-chunk"
    ]


def test_invalid_custom_metadata_rejected(sample_documents):

    from evidence_metadata import create_authorship

    invalid_authorship = create_authorship(
        author_id="doctor-001"
    )

    invalid_authorship["unexpected"] = "invalid"

    import pytest

    with pytest.raises(ValueError):

        build_chunk(
            sample_documents,
            authorship=invalid_authorship
        )


def test_chunk_is_json_serializable(sample_documents):

    chunk = build_chunk(sample_documents)

    serialized = json.dumps(chunk)

    restored = json.loads(serialized)

    assert restored["provenance"] == chunk["provenance"]
    assert restored["authorship"] == chunk["authorship"]
    assert restored["temporal"] == chunk["temporal"]


def test_image_content_gets_image_provenance(sample_documents):

    chunk = build_chunk(
        sample_documents,
        content_type="image",
        source_id="image-001"
    )

    provenance = chunk["provenance"]

    assert provenance["source_item_id"] == "image-001"
    assert provenance["source_item_type"] == "image"
    assert provenance["extraction_method"] == "ocr"


def test_existing_call_signature_remains_compatible(
    sample_documents
):

    notebook, section, page, embedding = sample_documents

    chunk = create_chunk(
        notebook,
        section,
        page,
        0,
        "Medical equipment requires maintenance.",
        embedding
    )

    assert chunk["provenance"]["source_type"] == "onenote"
    assert chunk["authorship"]["author_id"] is None