import json
import re


def parse_json_response(raw_response: str) -> dict:

    if not isinstance(raw_response, str):

        raise TypeError(
            "Model response must be a string."
        )

    text = raw_response.strip()

    if not text:

        raise ValueError(
            "Model returned an empty response."
        )

    # Remove optional Markdown JSON fences.

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if match:

        text = match.group(1).strip()

    # Parse JSON.

    try:

        result = json.loads(text)

    except json.JSONDecodeError as exc:

        raise ValueError(
            "Model returned invalid JSON."
        ) from exc

    if not isinstance(result, dict):

        raise ValueError(
            "Model response must be a JSON object."
        )

    return result






VALID_STATUSES = {
    "answered",
    "insufficient_evidence",
    "clarification_required"
}


def validate_response_structure(response: dict) -> dict:

    if not isinstance(response, dict):

        raise TypeError(
            "Response must be a dictionary."
        )

    required_fields = {
        "status",
        "answer",
        "citations",
        "reason"
    }

    #response_keys = set(response.keys())

    missing_fields = (
        required_fields - response.keys()
    )

    if missing_fields:

        raise ValueError(
            f"Missing response fields: {missing_fields}"
        )

    status = response["status"]

    if (
        not isinstance(status, str)
        or status not in VALID_STATUSES
    ):

        raise ValueError(
            "Invalid response status."
        )

    for field in ("answer", "reason"):

        if (
            not isinstance(response[field], str)
            or not response[field].strip()
        ):

            raise ValueError(
                f"{field} must be a nonempty string."
            )

    citations = response["citations"]

    if not isinstance(citations, list):

        raise ValueError(
            "Citations must be a list."
        )

    if status == "answered" and not citations:

        raise ValueError(
            "Answered responses must include citations."
        )

    if status != "answered" and citations:

        raise ValueError(
            "Non-answer responses must not include citations."
        )

    for citation in citations:

        if not isinstance(citation, dict):

            raise ValueError(
                "Each citation must be an object."
            )

        for field in ("source_id", "quote"):

            value = citation.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):

                raise ValueError(
                    f"Invalid citation field: {field}"
                )

    return response