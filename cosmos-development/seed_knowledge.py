from cosmos_db import CosmosDB
from cosmos_repository import CosmosRepository
from ai_client import AIClient
from document_utils import utc_now, deterministic_id

from evidence_metadata import validate_evidence_metadata

from document_models import (
    create_source_connection,
    create_notebook,
    create_section,
    create_page,
    create_chunk,
    create_ingestion_job
)


TENANT_ID = "development-test-tenant"

WORKSPACE_ID = "hospital-demo-workspace"

OWNER_ID = "development-test-owner"


DOCUMENTS = [
    (
        "cybersecurity",
        "Cybersecurity Training",
        "All hospital employees must complete annual "
        "cybersecurity awareness training. Employees "
        "must report suspicious emails to the IT "
        "Security Office immediately."
    ),
    (
        "passwords",
        "Password Management",
        "Employees must use strong passwords and "
        "multifactor authentication. Passwords must "
        "never be shared with other employees."
    ),
    (
        "admission",
        "Patient Admission",
        "Patients must provide identification and "
        "insurance information during admission. "
        "Emergency patients receive immediate clinical "
        "assessment regardless of insurance status."
    ),
    (
        "equipment",
        "Medical Equipment Maintenance",
        "Medical equipment must undergo preventive "
        "maintenance every six months. Equipment "
        "failures must be reported to the Biomedical "
        "Engineering department."
    ),
    (
        "records",
        "Medical Records Access",
        "Only authorized healthcare professionals "
        "may access patient medical records for "
        "approved purposes. All access must be logged."
    ),
    (
        "backup",
        "Database Backup Policy",
        "Critical hospital databases must be backed "
        "up every night. Backup restoration procedures "
        "must be tested every three months."
    )
]


ai = AIClient()


with CosmosDB() as db:

    connections = CosmosRepository(db, "source_connections")
    notebooks = CosmosRepository(db, "notebooks")
    sections = CosmosRepository(db, "sections")
    pages = CosmosRepository(db, "pages")
    chunks = CosmosRepository(db, "chunks_v1")
    jobs = CosmosRepository(db, "ingestion_jobs")


    def save(repository, document, partition_key):

        existing = repository.get(
            document["id"],
            partition_key
        )

        if existing:
            document["created_at"] = existing["created_at"]

        return repository.upsert(document)


    # 1. Source connection

    connection = create_source_connection(
        TENANT_ID,
        WORKSPACE_ID,
        OWNER_ID
    )

    connection["id"] = deterministic_id(
        TENANT_ID,
        WORKSPACE_ID,
        "onenote",
        "connection",
        "synthetic-demo"
    )

    connection["status"] = "synthetic_test"

    save(connections, connection, WORKSPACE_ID)

    print("Source connection saved")


    # 2. Notebook

    notebook = create_notebook(
        TENANT_ID,
        WORKSPACE_ID,
        connection["id"],
        "demo-hospital-notebook",
        "Hospital Standard Operating Procedures",
        OWNER_ID
    )

    save(notebooks, notebook, WORKSPACE_ID)

    print("Notebook saved")


    # 3. Section

    section = create_section(
        notebook,
        "demo-policies-section",
        "Hospital Policies and Procedures"
    )

    save(sections, section, notebook["id"])

    print("Section saved")


    # 4. Ingestion job

    job = create_ingestion_job(
        notebook,
        OWNER_ID
    )

    job["status"] = "running"

    job["started_at"] = utc_now()

    job["statistics"]["pages_discovered"] = len(DOCUMENTS)

    jobs.create(job)


    # 5. Pages and searchable chunks 

    try:

        for external_id, title, text in DOCUMENTS:

            page = create_page(
                notebook,
                section,
                external_id,
                title,
                text
            )

            existing_page = pages.get(
                page["id"],
                notebook["id"]
            )

            page["last_ingested_at"] = utc_now()

            save(pages, page, notebook["id"])

            if existing_page:
                job["statistics"]["pages_updated"] += 1
            else:
                job["statistics"]["pages_created"] += 1


            embedding_result = ai.embed(text)

            job["statistics"]["embeddings_generated"] += 1


            chunk = create_chunk(
                notebook,
                section,
                page,
                chunk_index=0,
                text=text,
                embedding_result=embedding_result
            )

            # Verify extended evidence metadata before persistence.
            validate_evidence_metadata(
                chunk["provenance"],
                chunk["authorship"],
                chunk["temporal"]
            )

            save(chunks, chunk, WORKSPACE_ID)

            print(f"Page and chunk saved: {title}")


        job["status"] = "completed"

        notebook["ingestion"][
            "last_successful_ingestion_at"
        ] = utc_now()

        notebook["ingestion"]["status"] = "completed"

        notebook["updated_at"] = utc_now()

        save(notebooks, notebook, WORKSPACE_ID)


    except Exception as error:

        job["status"] = "failed"

        job["statistics"]["errors"] += 1

        job["error_details"].append({
            "type": type(error).__name__,
            "timestamp": utc_now()
        })

        raise


    finally:

        job["completed_at"] = utc_now()

        job["updated_at"] = utc_now()

        jobs.upsert(job)


    print("\nIngestion completed successfully")

    print("Workspace ID:", WORKSPACE_ID)

    print("Notebook ID:", notebook["id"])

    print("Statistics:", job["statistics"])