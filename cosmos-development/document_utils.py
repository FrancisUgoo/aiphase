import json
from datetime import datetime, timezone
from uuid import uuid4, uuid5, NAMESPACE_URL


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid4())


def deterministic_id(
    tenant_id: str,
    workspace_id: str,
    source_type: str,
    entity_type: str,
    external_id: str
) -> str:

    identity = json.dumps(
        [
            tenant_id,
            workspace_id,
            source_type,
            entity_type,
            external_id
        ],
        separators=(",", ":")
    )

    return str(uuid5(NAMESPACE_URL, identity))