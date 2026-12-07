import os

from azure.cosmos import CosmosClient

from azure.identity import (
    AzureCliCredential,
    ManagedIdentityCredential
)


def get_credential():

    environment = os.environ["APP_ENV"].lower()

    if environment == "development":
        return AzureCliCredential()

    elif environment == "production":

        client_id = os.getenv("AZURE_CLIENT_ID")

        if client_id:
            return ManagedIdentityCredential(
                client_id=client_id
            )

        return ManagedIdentityCredential()

    else:
        raise ValueError(
            f"Unsupported environment: {environment}"
        )


class CosmosDB:

    def __init__(self):

        self.endpoint = os.environ["COSMOS_ENDPOINT"]
        self.database_name = os.environ["COSMOS_DATABASE"]

        self.credential = get_credential()

        try:
            self.client = CosmosClient(
                url=self.endpoint,
                credential=self.credential
            )
        except Exception:
            self.credential.close()
            raise

        self.database = self.client.get_database_client(
            self.database_name
        )

    def get_container(self, container_name):

        return self.database.get_container_client(
            container_name
        )

    def close(self):

        try:
            self.client.close()
        finally:
            self.credential.close()

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
