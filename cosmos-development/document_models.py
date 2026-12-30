from datetime import datetime, timezone, timedelta

from document_utils import utc_now, new_id, deterministic_id

from evidence_metadata import (
    create_provenance,
    create_authorship,
    create_temporal_metadata,
    validate_evidence_metadata
)


def permission_policy(mode="inherit"):

    return {
        "mode": mode,
        "allow_all": False,
        "allowed_user_ids": [],
        "allowed_group_ids": [],
        "denied_user_ids": [],
        "denied_group_ids": []
    }


def base_document(document_id, tenant_id, workspace_id):

    now = utc_now()

    return {
        "id": document_id,
        "tenant_id": tenant_id,
        "workspace_id": workspace_id,
        "created_at": now,
        "updated_at": now,
        "is_active": True,
        "schema_version": 1
    }


def create_source_connection(
    tenant_id,
    workspace_id,
    connected_by,
    source_type="onenote"
):

    return {
        **base_document(new_id(), tenant_id, workspace_id),

        "source_type": source_type,
        "connected_by": connected_by,

        "authentication": {
            "provider": "entra_id",
            "mode": "delegated",
            "scopes": ["Notes.Read"],
            "credential_reference": None,
            "requires_reauthorization": True
        },

        "status": "pending",
        "last_verified_at": None,
        "last_error": None
    }


def create_notebook(
    tenant_id,
    workspace_id,
    connection_id,
    external_id,
    title,
    owner_id
):

    notebook_id = deterministic_id(
        tenant_id,
        workspace_id,
        "onenote",
        "notebook",
        f"{connection_id}:{external_id}"
    )

    permissions = permission_policy("custom")
    permissions["allowed_user_ids"] = [owner_id]

    return {
        **base_document(
            notebook_id, tenant_id, workspace_id
        ),

        "title": title,
        "source_type": "onenote",
        "source_connection_id": connection_id,
        "external_notebook_id": external_id,

        "owner_id": owner_id,
        "permissions": permissions,
        "permission_version": 1,

        "ingestion": {
            "enabled": False,
            "frequency": "daily",
            "interval_hours": 24,
            "last_checked_at": None,
            "last_successful_ingestion_at": None,
            "next_ingestion_at": None,
            "status": "pending"
        },

        "source_created_at": None,
        "source_modified_at": None
    }


def create_section(
    notebook,
    external_id,
    title,
    parent_section_id=None,
    kind="section"
):

    section_id = deterministic_id(
        notebook["tenant_id"],
        notebook["workspace_id"],
        notebook["source_type"],
        "section",
        f"{notebook['id']}:{external_id}"
    )

    return {
        **base_document(
            section_id,
            notebook["tenant_id"],
            notebook["workspace_id"]
        ),

        "notebook_id": notebook["id"],
        "parent_section_id": parent_section_id,
        "external_section_id": external_id,

        "title": title,
        "kind": kind,

        "permissions": permission_policy(),
        "permission_version": 1,

        "source_created_at": None,
        "source_modified_at": None
    }


def create_page(
    notebook,
    section,
    external_id,
    title,
    text,
    source_url=None
):

    page_id = deterministic_id(
        notebook["tenant_id"],
        notebook["workspace_id"],
        notebook["source_type"],
        "page",
        f"{notebook['id']}:{external_id}"
    )

    return {
        **base_document(
            page_id,
            notebook["tenant_id"],
            notebook["workspace_id"]
        ),

        "notebook_id": notebook["id"],
        "section_id": section["id"],

        "title": title,

        "source": {
            "external_page_id": external_id,
            "web_url": source_url,
            "content_url": None
        },

        "content": {
            "text": text,
            "html_blob_path": None,
            "content_hash": None,
            "images": []
        },

        "permissions": permission_policy(),
        "permission_version": 1,
        "content_version": 1,

        "source_created_at": None,
        "source_modified_at": None,
        "last_ingested_at": None
    }


def create_ingestion_job(
    notebook,
    triggered_by,
    trigger_type="manual"
):

    return {
        **base_document(
            new_id(),
            notebook["tenant_id"],
            notebook["workspace_id"]
        ),

        "notebook_id": notebook["id"],
        "source_connection_id":
            notebook["source_connection_id"],

        "job_type": "notebook_ingestion",
        "trigger_type": trigger_type,
        "triggered_by": triggered_by,

        "status": "pending",

        "statistics": {
            "pages_discovered": 0,
            "pages_created": 0,
            "pages_updated": 0,
            "pages_skipped": 0,
            "pages_deleted": 0,
            "images_processed": 0,
            "embeddings_generated": 0,
            "errors": 0
        },

        "retry_count": 0,
        "max_retries": 3,
        "next_retry_at": None,
        "error_details": [],

        "started_at": None,
        "completed_at": None
    }


def create_chunk(
    notebook,
    section,
    page,
    chunk_index,
    text,
    embedding_result,
    content_type="text",
    context="",
    source_id="page-text",
    provenance=None,
    authorship=None,
    temporal=None
):
    """
    Create a searchable evidence chunk with preserved provenance,
    authorship and temporal metadata.

    Existing deterministic chunk identity and embedding fields
    remain unchanged.
    """

    # -----------------------------------------
    # 1. Preserve existing deterministic ID.
    # -----------------------------------------

    chunk_id = deterministic_id(
        notebook["tenant_id"],
        notebook["workspace_id"],
        notebook["source_type"],
        "chunk",
        f"{page['id']}:{content_type}:{source_id}:{chunk_index}"
    )

    # -----------------------------------------
    # 2. Generate one ingestion timestamp.
    # -----------------------------------------

    ingested_at = utc_now()

    # -----------------------------------------
    # 3. Prepare default provenance.
    # -----------------------------------------

    if provenance is None:

        is_image_content = content_type in {
            "image",
            "ocr",
            "image_ocr"
        }

        provenance = create_provenance(
            source_type=notebook["source_type"],

            source_connection_id=notebook[
                "source_connection_id"
            ],

            source_item_id=(
                source_id
                if is_image_content and source_id != "page-text"
                else page["id"]
            ),

            source_item_type=(
                "image" if is_image_content else "page_text"
            ),

            source_url=page.get(
                "source", {}
            ).get("web_url"),

            source_locator={
                "notebook_id": notebook["id"],
                "section_id": section["id"],
                "page_id": page["id"],
                "chunk_index": chunk_index,
                "content_type": content_type,
                "source_id": source_id
            },

            asset_reference=None,

            extraction_method=(
                "ocr" if is_image_content else "native_text"
            )
        )

    # -----------------------------------------
    # 4. Prepare default authorship.
    # -----------------------------------------

    if authorship is None:

        authorship = create_authorship()

    # -----------------------------------------
    # 5. Prepare default temporal metadata.
    # -----------------------------------------

    if temporal is None:

        temporal = create_temporal_metadata(
            source_created_at=page.get(
                "source_created_at"
            ),

            source_modified_at=page.get(
                "source_modified_at"
            ),

            recorded_at=ingested_at
        )

    # -----------------------------------------
    # 6. Validate all metadata.
    # -----------------------------------------

    validate_evidence_metadata(
        provenance,
        authorship,
        temporal
    )

    # -----------------------------------------
    # 7. Create the complete chunk.
    # -----------------------------------------

    return {
        **base_document(
            chunk_id,
            notebook["tenant_id"],
            notebook["workspace_id"]
        ),

        "notebook_id": notebook["id"],
        "section_id": section["id"],
        "page_id": page["id"],

        "notebook_title": notebook["title"],
        "section_title": section["title"],
        "page_title": page["title"],

        # Existing source fields preserved.
        "source_type": notebook["source_type"],
        "source_connection_id":
            notebook["source_connection_id"],

        "source_url": page.get(
            "source", {}
        ).get("web_url"),

        "source_id": source_id,

        "chunk_index": chunk_index,
        "content_type": content_type,

        "text": text,
        "context": context,

        # Existing embedding architecture preserved.
        "embedding": embedding_result["embedding"],
        "embedding_model": embedding_result["model"],
        "embedding_dimensions":
            embedding_result["dimensions"],

        # New extended evidence metadata.
        "provenance": provenance,
        "authorship": authorship,
        "temporal": temporal,

        # Existing permission architecture preserved.
        "effective_permissions": {
            "allow_all": False,
            "allowed_user_ids": [],
            "allowed_group_ids": [],
            "denied_user_ids": [],
            "denied_group_ids": []
        },

        "permission_status": "pending",
        "permission_revision": None,

        # Existing versioning preserved.
        "content_version": page["content_version"],
        "pipeline_version": 1,

        # Existing top-level timestamps preserved.
        "source_modified_at": page.get(
            "source_modified_at"
        ),

        "last_ingested_at": ingested_at
    }


def next_ingestion_time(interval_hours):

    next_time = datetime.now(timezone.utc) + timedelta(
        hours=interval_hours
    )

    return next_time.isoformat()