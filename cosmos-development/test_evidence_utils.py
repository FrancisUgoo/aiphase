import pytest
from copy import deepcopy

from evidence_utils import (
    prepare_evidence,
    prepare_model_evidence
)


@pytest.fixture
def sample_candidates():

    return [
        {
            "id": "chunk-001",
            "page_id": "page-001",
            "notebook_id": "notebook-001",
            "section_id": "section-001",
            "notebook_title": "Hospital SOPs",
            "section_title": "Hospital Policies",
            "page_title": "Medical Equipment Maintenance",
            "text": (
                "Medical equipment must undergo "
                "preventive maintenance every six months."
            ),
            "context": "Equipment maintenance policy.",
            "source_url": "https://example.com/page-001",
            "vector_rank": 1,
            "full_text_rank": 2,
            "vector_similarity": 0.85,
            "retrieved_by": ["vector", "full_text"]
        },
        {
            "id": "chunk-002",
            "page_id": "page-002",
            "notebook_id": "notebook-001",
            "section_id": "section-001",
            "notebook_title": "Hospital SOPs",
            "section_title": "Hospital Policies",
            "page_title": "Password Management",
            "text": (
                "Employees must use strong passwords "
                "and multifactor authentication."
            ),
            "context": "",
            "source_url": None,
            "vector_rank": 2,
            "full_text_rank": None,
            "vector_similarity": 0.65,
            "retrieved_by": ["vector"]
        }
    ]


def test_prepare_evidence_returns_all_candidates(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    assert len(evidence) == 2


def test_prepare_evidence_generates_unique_source_ids(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    assert [
        item["source_id"] for item in evidence
    ] == ["S1", "S2"]


def test_prepare_evidence_preserves_chunk_identity(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["chunk_id"] == "chunk-001"
    assert evidence[1]["chunk_id"] == "chunk-002"


def test_prepare_evidence_preserves_source_information(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    first = evidence[0]

    assert first["page_id"] == "page-001"
    assert first["notebook_id"] == "notebook-001"
    assert first["section_id"] == "section-001"

    assert first["notebook_title"] == "Hospital SOPs"
    assert first["section_title"] == "Hospital Policies"
    assert first["page_title"] == (
        "Medical Equipment Maintenance"
    )


def test_prepare_evidence_preserves_retrieval_provenance(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    first = evidence[0]

    assert first["vector_rank"] == 1
    assert first["full_text_rank"] == 2

    assert first["vector_similarity"] == 0.85

    assert first["retrieved_by"] == [
        "vector",
        "full_text"
    ]


def test_prepare_evidence_preserves_missing_ranks(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    second = evidence[1]

    assert second["vector_rank"] == 2
    assert second["full_text_rank"] is None


def test_prepare_evidence_preserves_optional_source_url(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["source_url"] == (
        "https://example.com/page-001"
    )

    assert evidence[1]["source_url"] is None


def test_prepare_evidence_defaults_missing_context():

    candidate = {
        "id": "chunk-003",
        "page_id": "page-003",
        "notebook_id": "notebook-001",
        "section_id": "section-001",
        "notebook_title": "Hospital SOPs",
        "section_title": "Hospital Policies",
        "page_title": "Patient Admission",
        "text": "Emergency patients receive immediate assessment."
    }

    evidence = prepare_evidence([candidate])

    assert evidence[0]["context"] == ""
    assert evidence[0]["retrieved_by"] == []


def test_prepare_evidence_empty_input():

    assert prepare_evidence([]) == []


def test_prepare_model_evidence_preserves_answer_evidence(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    model_evidence = prepare_model_evidence(evidence)

    assert len(model_evidence) == 2

    assert model_evidence[0]["source_id"] == "S1"

    assert model_evidence[0]["text"] == (
        sample_candidates[0]["text"]
    )


def test_prepare_model_evidence_preserves_retrieval_metadata(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    model_evidence = prepare_model_evidence(evidence)

    first = model_evidence[0]

    assert first["vector_rank"] == 1
    assert first["full_text_rank"] == 2

    assert first["vector_similarity"] == 0.85

    assert first["retrieved_by"] == [
        "vector",
        "full_text"
    ]


def test_model_evidence_excludes_internal_identifiers(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    model_evidence = prepare_model_evidence(evidence)

    first = model_evidence[0]

    assert "chunk_id" not in first
    assert "page_id" not in first
    assert "notebook_id" not in first
    assert "section_id" not in first
    assert "source_url" not in first


def test_model_evidence_excludes_raw_embeddings(
    sample_candidates
):

    sample_candidates[0]["embedding"] = [0.1, 0.2, 0.3]

    evidence = prepare_evidence(sample_candidates)

    model_evidence = prepare_model_evidence(evidence)

    assert "embedding" not in model_evidence[0]


def test_prepare_model_evidence_empty_input():

    assert prepare_model_evidence([]) == []



def test_prepare_evidence_preserves_provenance(sample_candidates):

    sample_candidates[0].update({
        "source_type": "onenote",
        "source_connection_id": "connection-001",
        "source_id": "page-text",
        "content_type": "text",

        "provenance": {
            "source_type": "onenote",
            "source_connection_id": "connection-001",
            "source_item_id": "page-001",
            "source_item_type": "page_text",
            "source_url": "https://example.com/page-001",
            "source_locator": {
                "notebook_id": "notebook-001",
                "section_id": "section-001",
                "page_id": "page-001",
                "chunk_index": 0,
                "content_type": "text",
                "source_id": "page-text"
            },
            "asset_reference": None,
            "extraction_method": "native_text"
        }
    })

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["provenance"]["source_type"] == "onenote"

    assert evidence[0]["provenance"]["source_item_id"] == (
        "page-001"
    )


def test_prepare_evidence_preserves_authorship(sample_candidates):

    sample_candidates[0]["authorship"] = {
        "author_id": "doctor-001",
        "author_name": "Dr. A",
        "author_type": "user"
    }

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["authorship"]["author_name"] == "Dr. A"


def test_prepare_evidence_preserves_temporal_metadata(
    sample_candidates
):

    sample_candidates[0]["temporal"] = {
        "source_created_at": "2026-06-01T10:00:00+00:00",
        "source_modified_at": "2026-12-01T10:00:00+00:00",
        "recorded_at": "2026-12-30T10:00:00+00:00",
        "effective_from": None,
        "effective_to": None,
        "supersedes": ["older-chunk"],
        "superseded_by": []
    }

    evidence = prepare_evidence(sample_candidates)

    temporal = evidence[0]["temporal"]

    assert temporal["source_modified_at"] == (
        "2026-12-01T10:00:00+00:00"
    )

    assert temporal["supersedes"] == ["older-chunk"]


def test_prepare_evidence_preserves_image_asset_reference(
    sample_candidates
):

    sample_candidates[0]["provenance"] = {
        "source_type": "onenote",
        "source_item_id": "image-001",
        "source_item_type": "image",
        "asset_reference": "https://example.com/image-001.png",
        "extraction_method": "ocr"
    }

    evidence = prepare_evidence(sample_candidates)

    provenance = evidence[0]["provenance"]

    assert provenance["source_item_type"] == "image"

    assert provenance["asset_reference"] == (
        "https://example.com/image-001.png"
    )

    assert provenance["extraction_method"] == "ocr"


def test_prepare_evidence_does_not_mutate_candidate_metadata(
    sample_candidates
):

    sample_candidates[0]["provenance"] = {
        "source_type": "onenote",
        "source_locator": {
            "page_id": "page-001"
        }
    }

    original = deepcopy(sample_candidates[0]["provenance"])

    evidence = prepare_evidence(sample_candidates)

    evidence[0]["provenance"]["source_locator"]["page_id"] = (
        "modified-page"
    )

    assert sample_candidates[0]["provenance"] == original


def test_model_evidence_preserves_source_attribution(
    sample_candidates
):

    sample_candidates[0].update({
        "source_type": "onenote",
        "content_type": "text",

        "provenance": {
            "source_type": "onenote",
            "source_item_type": "page_text",
            "extraction_method": "native_text",
            "source_locator": {
                "chunk_index": 0
            }
        }
    })

    evidence = prepare_evidence(sample_candidates)

    model_evidence = prepare_model_evidence(evidence)

    first = model_evidence[0]

    assert first["source_type"] == "onenote"

    assert first["source_item_type"] == "page_text"

    assert first["extraction_method"] == "native_text"

    assert first["source_location"]["page"] == (
        "Medical Equipment Maintenance"
    )


def test_model_evidence_preserves_authorship(
    sample_candidates
):

    sample_candidates[0]["authorship"] = {
        "author_id": "doctor-001",
        "author_name": "Dr. A",
        "author_type": "user"
    }

    model_evidence = prepare_model_evidence(
        prepare_evidence(sample_candidates)
    )

    assert model_evidence[0]["authorship"] == {
        "author_name": "Dr. A",
        "author_type": "user"
    }


def test_model_evidence_preserves_temporal_relationships(
    sample_candidates
):

    sample_candidates[0]["temporal"] = {
        "source_created_at": None,
        "source_modified_at": "2026-12-01T10:00:00+00:00",
        "recorded_at": "2026-12-30T10:00:00+00:00",
        "effective_from": "2026-12-01T00:00:00+00:00",
        "effective_to": None,
        "supersedes": ["older-chunk"],
        "superseded_by": []
    }

    model_evidence = prepare_model_evidence(
        prepare_evidence(sample_candidates)
    )

    temporal = model_evidence[0]["temporal"]

    assert temporal["source_modified_at"] == (
        "2026-12-01T10:00:00+00:00"
    )

    assert temporal["supersedes"] == ["older-chunk"]


def test_model_evidence_identifies_ocr_content(
    sample_candidates
):

    sample_candidates[0].update({
        "content_type": "image",

        "provenance": {
            "source_type": "onenote",
            "source_item_type": "image",
            "extraction_method": "ocr"
        }
    })

    model_evidence = prepare_model_evidence(
        prepare_evidence(sample_candidates)
    )

    first = model_evidence[0]

    assert first["source_item_type"] == "image"
    assert first["extraction_method"] == "ocr"


def test_model_evidence_excludes_internal_source_identifiers(
    sample_candidates
):

    sample_candidates[0]["provenance"] = {
        "source_type": "onenote",
        "source_connection_id": "connection-001",
        "source_item_id": "page-001",
        "source_locator": {
            "notebook_id": "notebook-001",
            "section_id": "section-001",
            "page_id": "page-001",
            "chunk_index": 0
        },
        "asset_reference": "https://example.com/image.png"
    }

    model_evidence = prepare_model_evidence(
        prepare_evidence(sample_candidates)
    )

    first = model_evidence[0]

    assert "chunk_id" not in first
    assert "page_id" not in first
    assert "notebook_id" not in first
    assert "section_id" not in first

    assert "source_connection_id" not in first
    assert "source_item_id" not in first
    assert "source_locator" not in first
    assert "asset_reference" not in first
    assert "source_url" not in first


def test_prepare_evidence_handles_missing_extended_metadata(
    sample_candidates
):

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["provenance"] is None
    assert evidence[0]["authorship"] is None
    assert evidence[0]["temporal"] is None

    model_evidence = prepare_model_evidence(evidence)

    assert model_evidence[0]["authorship"] == {
        "author_name": None,
        "author_type": None
    }


def test_model_evidence_contains_no_raw_embeddings(
    sample_candidates
):

    sample_candidates[0]["embedding"] = [0.1, 0.2, 0.3]

    model_evidence = prepare_model_evidence(
        prepare_evidence(sample_candidates)
    )

    assert "embedding" not in model_evidence[0]
    
def test_temporary_and_original_source_ids_are_separate(
    sample_candidates
):

    sample_candidates[0]["source_id"] = "page-text"
    sample_candidates[1]["source_id"] = "image-001"

    evidence = prepare_evidence(sample_candidates)

    assert evidence[0]["source_id"] == "S1"
    assert evidence[1]["source_id"] == "S2"

    assert evidence[0]["original_source_id"] == "page-text"
    assert evidence[1]["original_source_id"] == "image-001"