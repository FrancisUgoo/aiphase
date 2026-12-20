from query_utils import (
    normalize_query,
    extract_search_terms
)


TEST_CASES = [
    (
        "Who can view a patient's records?",
        ["view", "patient", "records"]
    ),
    (
        "Who can view a patient’s records?",
        ["view", "patient", "records"]
    ),
    (
        "What is the hospital's policy?",
        ["hospital", "policy"]
    ),
    (
        "Where are the doctors' records?",
        ["doctors", "records"]
    ),
    (
        "Who can't access clinical data?",
        ["not", "access", "clinical", "data"]
    ),
    (
        "Employees shouldn't share passwords.",
        ["employees", "not", "share", "passwords"]
    ),
    (
        "Don't share medical records.",
        ["not", "share", "medical", "records"]
    ),
    (
        "COVID-19 and HLA-B27",
        ["covid-19", "hla-b27"]
    ),
    (
        "ＣＯＶＩＤ－１９",
        ["covid-19"]
    ),
    (
        "COVID‑19",
        ["covid-19"]
    ),
    (
        "ICD-10 and HbA1c",
        ["icd-10", "hba1c"]
    ),
    (
        "Vitamin D and Hepatitis B",
        ["vitamin", "d", "hepatitis", "b"]
    ),
    (
        "Type 2 diabetes",
        ["type", "2", "diabetes"]
    ),
    (
        "Administer 3.5 mg",
        ["administer", "3.5", "mg"]
    ),
    (
        "Glucose 120 mg/dL",
        ["glucose", "120", "mg/dl"]
    ),
    (
        "ASP.NET and HL7-FHIR",
        ["asp.net", "hl7-fhir"]
    ),
    (
        "No access without authorization",
        ["no", "access", "without", "authorization"]
    ),
    (
        "Hospital hospital HOSPITAL",
        ["hospital"]
    ),
    (
        "What is the",
        []
    ),
    (
        "",
        []
    )
]


for question, expected in TEST_CASES:

    actual = extract_search_terms(question)

    assert actual == expected, (
        f"\nQuestion: {question}"
        f"\nExpected: {expected}"
        f"\nActual: {actual}"
    )

    print(f"Question: {question}")
    print(f"Normalized: {normalize_query(question)}")
    print(f"Terms: {actual}")
    print("PASSED")
    print("-" * 60)


# Test maximum term limit.

assert extract_search_terms(
    "hospital patient doctor nurse medication",
    max_terms=3
) == ["hospital", "patient", "doctor"]


# Test invalid maximum term values.

for invalid_limit in (0, -1, True, 2.5):

    try:
        extract_search_terms(
            "hospital records",
            max_terms=invalid_limit
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Invalid max_terms was accepted."
        )


print("\nAll normalization tests passed.")