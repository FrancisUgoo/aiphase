from copy import deepcopy
from datetime import datetime, timezone


def _current_utc_timestamp():
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_timestamp(value, field_name):
    """
    Validate and normalize an optional timezone-aware timestamp.

    Missing timestamps remain None.
    """
    if value is None:
        return None

    if isinstance(value, datetime):
        parsed = value

    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO 8601 timestamp."
            ) from exc

    else:
        raise ValueError(
            f"{field_name} must be a datetime, ISO 8601 string, or None."
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"{field_name} must include timezone information."
        )

    return parsed.astimezone(timezone.utc).isoformat()


def _validate_optional_string(value, field_name):
    """Validate an optional non-empty string."""
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string or None."
            )


def _validate_string_list(value, field_name):
    """Validate a list of unique, non-empty string identifiers."""
    if not isinstance(value, list):
        raise ValueError(
            f"{field_name} must be a list."
        )

    if any(
        not isinstance(item, str) or not item.strip()
        for item in value
    ):
        raise ValueError(
            f"{field_name} must contain non-empty strings."
        )

    if len(value) != len(set(value)):
        raise ValueError(
            f"{field_name} cannot contain duplicates."
        )


def create_provenance(
    source_type,
    source_connection_id=None,
    source_item_id=None,
    source_item_type="page_text",
    source_url=None,
    source_locator=None,
    asset_reference=None,
    extraction_method="native_text"
):
    """
    Describe the original source and the location from which
    a piece of evidence was obtained.
    """

    _validate_optional_string(
        source_type,
        "source_type"
    )

    if source_type is None:
        raise ValueError("source_type is required.")

    _validate_optional_string(
        source_connection_id,
        "source_connection_id"
    )

    _validate_optional_string(
        source_item_id,
        "source_item_id"
    )

    _validate_optional_string(
        source_item_type,
        "source_item_type"
    )

    _validate_optional_string(
        source_url,
        "source_url"
    )

    _validate_optional_string(
        asset_reference,
        "asset_reference"
    )

    _validate_optional_string(
        extraction_method,
        "extraction_method"
    )

    if not isinstance(source_locator, (dict, type(None))):
        raise ValueError(
            "source_locator must be a dictionary or None."
        )

    return {
        "source_type": source_type,
        "source_connection_id": source_connection_id,
        "source_item_id": source_item_id,
        "source_item_type": source_item_type,
        "source_url": source_url,
        "source_locator": deepcopy(
            source_locator if source_locator is not None else {}
        ),
        "asset_reference": asset_reference,
        "extraction_method": extraction_method
    }


def create_authorship(
    author_id=None,
    author_name=None,
    author_type=None
):
    """
    Preserve available information about the original author.

    Missing authorship information is not inferred.
    """

    _validate_optional_string(author_id, "author_id")
    _validate_optional_string(author_name, "author_name")
    _validate_optional_string(author_type, "author_type")

    return {
        "author_id": author_id,
        "author_name": author_name,
        "author_type": author_type
    }


def create_temporal_metadata(
    source_created_at=None,
    source_modified_at=None,
    recorded_at=None,
    effective_from=None,
    effective_to=None,
    supersedes=None,
    superseded_by=None
):
    """
    Preserve source timestamps and explicit temporal relationships.

    recorded_at represents when our system recorded the evidence.
    It does not replace the original source timestamps.
    """

    if supersedes is None:
        supersedes = []

    if superseded_by is None:
        superseded_by = []

    _validate_string_list(supersedes, "supersedes")
    _validate_string_list(superseded_by, "superseded_by")

    normalized = {
        "source_created_at": _normalize_timestamp(
            source_created_at,
            "source_created_at"
        ),
        "source_modified_at": _normalize_timestamp(
            source_modified_at,
            "source_modified_at"
        ),
        "recorded_at": _normalize_timestamp(
            recorded_at if recorded_at is not None
            else _current_utc_timestamp(),
            "recorded_at"
        ),
        "effective_from": _normalize_timestamp(
            effective_from,
            "effective_from"
        ),
        "effective_to": _normalize_timestamp(
            effective_to,
            "effective_to"
        ),
        "supersedes": list(supersedes),
        "superseded_by": list(superseded_by)
    }

    if (
        normalized["effective_from"] is not None
        and normalized["effective_to"] is not None
    ):
        start = datetime.fromisoformat(
            normalized["effective_from"]
        )

        end = datetime.fromisoformat(
            normalized["effective_to"]
        )

        if end < start:
            raise ValueError(
                "effective_to cannot precede effective_from."
            )

    return normalized


def validate_evidence_metadata(
    provenance,
    authorship,
    temporal
):
    """
    Validate the complete metadata contract.

    Returns True when valid.
    Raises ValueError when invalid.
    """

    expected_provenance = {
        "source_type",
        "source_connection_id",
        "source_item_id",
        "source_item_type",
        "source_url",
        "source_locator",
        "asset_reference",
        "extraction_method"
    }

    expected_authorship = {
        "author_id",
        "author_name",
        "author_type"
    }

    expected_temporal = {
        "source_created_at",
        "source_modified_at",
        "recorded_at",
        "effective_from",
        "effective_to",
        "supersedes",
        "superseded_by"
    }

    for metadata, expected, name in (
        (provenance, expected_provenance, "provenance"),
        (authorship, expected_authorship, "authorship"),
        (temporal, expected_temporal, "temporal")
    ):
        if not isinstance(metadata, dict):
            raise ValueError(
                f"{name} must be a dictionary."
            )

        if set(metadata) != expected:
            raise ValueError(
                f"{name} contains missing or unexpected fields."
            )

    # Reuse factory validation to enforce field rules.
    create_provenance(**provenance)
    create_authorship(**authorship)

    create_temporal_metadata(
        **temporal
    )

    return True