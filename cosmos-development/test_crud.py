from cosmos_db import CosmosDB
from cosmos_repository import CosmosRepository
from document_utils import utc_now, new_id


with CosmosDB() as db:

    repository = CosmosRepository(db, "notebooks")

    workspace_id = "development-test-workspace"

    notebook_id = new_id()

    document = {
        "id": notebook_id,
        "workspace_id": workspace_id,
        "tenant_id": "development-test-tenant",
        "title": "Hospital SOP Test Notebook",
        "source_type": "onenote",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "is_active": True,
        "schema_version": 1
    }


    # 1. CREATE

    created = repository.create(document)

    print("\nCREATE successful")
    print("Document ID:", created["id"])


    # 2. READ

    retrieved = repository.get(
        notebook_id,
        workspace_id
    )

    assert retrieved is not None
    assert retrieved["id"] == notebook_id

    print("\nREAD successful")
    print("Title:", retrieved["title"])


    # 3. REPLACE

    document["title"] = "Updated Hospital SOP Notebook"
    document["updated_at"] = utc_now()

    updated = repository.replace(
        notebook_id,
        document
    )

    assert updated["title"] == document["title"]

    print("\nREPLACE successful")
    print("Updated title:", updated["title"])


    # 4. UPSERT

    document["description"] = (
        "Knowledge repository for hospital procedures."
    )

    document["updated_at"] = utc_now()

    upserted = repository.upsert(document)

    assert upserted["description"] == document["description"]

    print("\nUPSERT successful")
    print("Description:", upserted["description"])


    # 5. QUERY

    results = repository.query(
        query="""
            SELECT *
            FROM c
            WHERE c.id = @id
        """,
        parameters=[
            {
                "name": "@id",
                "value": notebook_id
            }
        ],
        partition_key=workspace_id
    )

    assert len(results) == 1

    print("\nQUERY successful")
    print("Documents found:", len(results))
    print("Documents:", results)


    # Inspect before deleting

    input(
        "\nInspect the document in Azure Portal, "
        "then press Enter to delete it..."
    )


    # 6. DELETE

    repository.delete(
        notebook_id,
        workspace_id
    )

    deleted = repository.get(
        notebook_id,
        workspace_id
    )

    assert deleted is None

    print("\nDELETE successful")

    print("\nAll CRUD operations completed successfully.")