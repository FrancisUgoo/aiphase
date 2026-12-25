import json

from response_utils import (
    parse_json_response,
    validate_response_structure
)


valid_response = {
    "status": "answered",
    "answer": "Medical equipment must be maintained every six months.",
    "citations": [
        {
            "source_id": "S1",
            "quote": "Medical equipment must undergo preventive maintenance every six months."
        }
    ],
    "reason": "The maintenance policy states the required frequency."
}


def expect_rejection(raw_response):

    try:

        parsed = parse_json_response(raw_response)

        validate_response_structure(parsed)

    except (ValueError, TypeError):

        print("Invalid response rejected - PASSED")

    else:

        raise AssertionError(
            "Invalid response was accepted."
        )


# Test 1: Valid plain JSON.

parsed = parse_json_response(
    json.dumps(valid_response)
)

assert validate_response_structure(
    parsed
) == valid_response

print("Plain JSON - PASSED")


# Test 2: JSON with Markdown fences.

fenced_response = (
    "```json\n"
    + json.dumps(valid_response)
    + "\n```"
)

parsed = parse_json_response(fenced_response)

assert validate_response_structure(
    parsed
) == valid_response

print("Fenced JSON - PASSED")


# Test 3: Invalid JSON.

expect_rejection("This is not JSON.")


# Test 4: Missing required fields.

expect_rejection(
    json.dumps({"status": "answered"})
)


# Test 5: Answer without citations.

expect_rejection(
    json.dumps({
        **valid_response,
        "citations": []
    })
)


# Test 6: Invalid status.

expect_rejection(
    json.dumps({
        **valid_response,
        "status": "unknown"
    })
)


# Test 7: Invalid citation.

expect_rejection(
    json.dumps({
        **valid_response,
        "citations": [
            {"source_id": "S1"}
        ]
    })
)


# Test 8: Insufficient evidence.

insufficient_response = {
    "status": "insufficient_evidence",
    "answer": "The available documents do not provide the requested information.",
    "citations": [],
    "reason": "No supporting evidence was found."
}

assert validate_response_structure(
    parse_json_response(
        json.dumps(insufficient_response)
    )
) == insufficient_response

print("Insufficient evidence - PASSED")


# Test 9: Clarification required.

clarification_response = {
    "status": "clarification_required",
    "answer": "Which type of hospital data are you referring to?",
    "citations": [],
    "reason": "The question is ambiguous."
}

assert validate_response_structure(
    parse_json_response(
        json.dumps(clarification_response)
    )
) == clarification_response

print("Clarification required - PASSED")


# Test 10: Empty response.

expect_rejection("")


# Test 11: JSON array instead of object.

expect_rejection("[]")


# Test 12: Empty answer.

expect_rejection(
    json.dumps({
        **valid_response,
        "answer": ""
    })
)


print("\nAll response utility tests passed.")