from azure.cosmos.exceptions import CosmosResourceNotFoundError


class CosmosRepository:

    def __init__(self, db, container_name: str):

        self.container = db.get_container(container_name)


    def create(self, document: dict):

        return self.container.create_item(
            body=document
        )


    def get(self, item_id: str, partition_key: str):

        try:
            return self.container.read_item(
                item=item_id,
                partition_key=partition_key
            )

        except CosmosResourceNotFoundError:
            return None


    def upsert(self, document: dict):

        return self.container.upsert_item(
            body=document
        )


    def replace(self, item_id: str, document: dict):

        return self.container.replace_item(
            item=item_id,
            body=document
        )


    def delete(self, item_id: str, partition_key: str):

        return self.container.delete_item(
            item=item_id,
            partition_key=partition_key
        )


    def query(
        self,
        query: str,
        parameters: list,
        partition_key: str
    ):

        return list(
            self.container.query_items(
                query=query,
                parameters=parameters,
                partition_key=partition_key
            )
        )


    def ranked_query(
        self,
        query: str,
        parameters: list
    ):
        return list(
            self.container.query_items(
                query=query,
                parameters=parameters,
                enable_cross_partition_query=True
            )
        )