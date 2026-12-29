import json
from time import perf_counter

from ai_client import AIClient

from response_utils import (
    parse_json_response,
    validate_response_structure
)


ai = AIClient()


prompt = """
Return only a valid JSON object.

Do not include Markdown, explanations,
or text outside the JSON object.

Use exactly this response structure:

{
    "status": "answered",
    "answer": "Your answer",
    "citations": [
        {
            "source_id": "S1",
            "quote": "Exact supporting quotation"
        }
    ],
    "reason": "Brief explanation of evidence sufficiency"
}

QUESTION:
How frequent should medical equipment undergo maintenance?

EVIDENCE:
Source S1:
Medical equipment must undergo preventive maintenance
every six months.

Answer the question using only the supplied evidence.
"""


started_at = perf_counter()

raw_response = ai.generate(prompt)

elapsed_ms = (
    perf_counter() - started_at
) * 1000


print("\nRAW MODEL RESPONSE:")

print(raw_response)


parsed_response = parse_json_response(
    raw_response
)

validated_response = validate_response_structure(
    parsed_response
)


print("\nVALIDATED RESPONSE:")

print(
    json.dumps(
        validated_response,
        indent=4,
        ensure_ascii=False
    )
)

print(
    f"\nGeneration latency: {elapsed_ms:.2f} ms"
)

print("\nStructured generation test passed.")