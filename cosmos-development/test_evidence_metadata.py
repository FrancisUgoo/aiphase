import pytest

from datetime import datetime, timezone

from evidence_metadata import (
    create_provenance,
    create_authorship,
    create_temporal_metadata,
    validate_evidence_metadata
)


def valid_metadata():
    provenance = create_provenance(
        source_type="onenote",
        source_connection_id="connection-1",
        source_item_id="image-1",
        source_item_type="image",
        source_locator={
            "page_number": None,
            "element_id": "image-1"
        },
        asset_reference="blob://hospital/image-1",
        extraction_method="ocr"
    )

    authorship = create_authorship(
        author_id="doctor-1",
        author_name="Dr. A",
        author_type="user"
    )

    temporal = create_temporal_metadata(
        source_created_at="2026-06-10T10:00:00Z",
        source_modified_at="2026-06-10T10:00:00Z",
        effective_from="2026-06-10T00:00:00Z",
        supersedes=["older-chunk"]
    )

    return provenance, authorship, temporal


def test_create_provenance():

    provenance = create_provenance(
        source_type="onenote"
    )

    assert provenance["source_type"] == "onenote"
    assert provenance["source_item_type"] == "page_text"
    assert provenance["source_locator"] == {}
    assert provenance["extraction_method"] == "native_text"


def test_create_provenance_preserves_locator():

    locator = {"element_id": "image-1"}

    provenance = create_provenance(
        source_type="onenote",
        source_locator=locator
    )

    assert provenance["source_locator"] == locator
    assert provenance["source_locator"] is not locator


def test_create_authorship():

    authorship = create_authorship(
        author_id="doctor-1",
        author_name="Dr. A",
        author_type="user"
    )

    assert authorship == {
        "author_id": "doctor-1",
        "author_name": "Dr. A",
        "author_type": "user"
    }


def test_missing_authorship_is_allowed():

    authorship = create_authorship()

    assert authorship == {
        "author_id": None,
        "author_name": None,
        "author_type": None
    }


def test_recorded_at_is_generated():

    temporal = create_temporal_metadata()

    recorded_at = datetime.fromisoformat(
        temporal["recorded_at"]
    )

    assert recorded_at.tzinfo is not None


def test_timestamps_normalized_to_utc():

    temporal = create_temporal_metadata(
        source_created_at="2026-06-10T12:00:00-05:00"
    )

    assert temporal["source_created_at"].endswith("+00:00")


def test_datetime_timestamp_supported():

    temporal = create_temporal_metadata(
        source_created_at=datetime(
            2026, 6, 10, 10, 0,
            tzinfo=timezone.utc
        )
    )

    assert temporal["source_created_at"] == (
        "2026-06-10T10:00:00+00:00"
    )


def test_temporal_relationships_preserved():

    temporal = create_temporal_metadata(
        supersedes=["chunk-A"],
        superseded_by=["chunk-C"]
    )

    assert temporal["supersedes"] == ["chunk-A"]
    assert temporal["superseded_by"] == ["chunk-C"]


def test_invalid_source_type_rejected():

    with pytest.raises(ValueError):
        create_provenance(None)


def test_invalid_timestamp_rejected():

    with pytest.raises(ValueError):
        create_temporal_metadata(
            source_created_at="not-a-date"
        )


def test_naive_timestamp_rejected():

    with pytest.raises(ValueError):
        create_temporal_metadata(
            source_created_at="2026-06-10T10:00:00"
        )


def test_effective_end_before_start_rejected():

    with pytest.raises(ValueError):
        create_temporal_metadata(
            effective_from="2026-06-11T00:00:00Z",
            effective_to="2026-06-10T00:00:00Z"
        )


def test_duplicate_supersession_rejected():

    with pytest.raises(ValueError):
        create_temporal_metadata(
            supersedes=["chunk-A", "chunk-A"]
        )


def test_invalid_authorship_rejected():

    with pytest.raises(ValueError):
        create_authorship(
            author_id=""
        )


def test_invalid_source_locator_rejected():

    with pytest.raises(ValueError):
        create_provenance(
            source_type="onenote",
            source_locator="invalid"
        )


def test_complete_metadata_validation():

    provenance, authorship, temporal = valid_metadata()

    assert validate_evidence_metadata(
        provenance,
        authorship,
        temporal
    ) is True


def test_missing_metadata_field_rejected():

    provenance, authorship, temporal = valid_metadata()

    del provenance["source_type"]

    with pytest.raises(ValueError):
        validate_evidence_metadata(
            provenance,
            authorship,
            temporal
        )


def test_unexpected_metadata_field_rejected():

    provenance, authorship, temporal = valid_metadata()

    provenance["unknown_field"] = "unexpected"

    with pytest.raises(ValueError):
        validate_evidence_metadata(
            provenance,
            authorship,
            temporal
        )


def test_non_dictionary_metadata_rejected():

    _, authorship, temporal = valid_metadata()

    with pytest.raises(ValueError):
        validate_evidence_metadata(
            [],
            authorship,
            temporal
        )


def test_invalid_supersession_type_rejected():

    with pytest.raises(ValueError):
        create_temporal_metadata(
            supersedes="chunk-A"
        )