import os
import math
import requests


class AIClient:

    def __init__(self):

        self.base_url = os.getenv(
            "AI_BASE_URL",
            "https://ai.healtricsapp.com"
        ).rstrip("/")

        self.api_key = os.environ["ONENOTEAI_API_KEY"]

        self.embedding_model = "Qwen3-Embedding-0.6B"

        self.embedding_dimensions = 1024


    def post_json(self, endpoint, payload):

        response = requests.post(
            f"{self.base_url}/{endpoint.lstrip('/')}",

            headers={
                "X-API-Key": self.api_key,
                "Content-Type": "application/json"
            },

            json=payload,

            timeout=(10, 540)
        )

        response.raise_for_status()

        return response.json()


    def embed(self, text):

        if not text.strip():
            raise ValueError("Embedding text cannot be empty.")

        result = self.post_json(
            "embed",
            {"text": text}
        )

        embedding = result["embedding"]

        if result["model"] != self.embedding_model:
            raise ValueError("Unexpected embedding model.")

        if result["dimensions"] != self.embedding_dimensions:
            raise ValueError("Unexpected reported dimensions.")

        if len(embedding) != self.embedding_dimensions:
            raise ValueError("Invalid embedding dimensions.")

        #will this not waste time why not this:
        #The embedding must be one-dimensional (1D) and The embedding must not be empty
        #if vector.ndim != 1 or vector.size == 0:
            #raise ValueError("Unexpected embedding response shape")
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in embedding
        ):
            raise ValueError("Invalid embedding values.")

        if not any(embedding):
            raise ValueError("Zero embedding vector.")

        return result


    def generate(self, prompt):

        result = self.post_json(
            "generate",
            {"prompt": prompt}
        )

        return result["answer"]