from cosmos_db import CosmosDB


container_names = [
    "notebooks",
    "source_connections",
    "sections",
    "pages",
    "ingestion_jobs",
    "chunks_v1"
]


print("Connecting to Cosmos DB...\n")

with CosmosDB() as db:

    for container_name in container_names:

        container = db.get_container(container_name)

        properties = container.read()

        print("Container:", properties["id"])

        print(
            "Partition key:",
            properties["partitionKey"]["paths"]
        )

        print("Status: Connected successfully")

        print("-" * 40)


print("\nAll six containers verified successfully.")
