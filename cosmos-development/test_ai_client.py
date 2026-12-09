import math

from ai_client import AIClient


ai = AIClient()

result = ai.embed(
    "Hospital employees must complete annual "
    "cybersecurity awareness training."
)

embedding = result["embedding"]

print("Model:", result["model"])

print("Dimensions:", result["dimensions"])

print("Actual dimensions:", len(embedding))

print("First five values:", embedding[:5])

print(
    "Vector norm:",
    math.sqrt(sum(value * value for value in embedding))
)

print("\nEmbedding generated successfully.")