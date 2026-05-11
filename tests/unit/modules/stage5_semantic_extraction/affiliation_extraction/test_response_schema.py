from skg_pipeline.contracts.models.enums import AffiliationConfidenceLevel
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction import (
    AffiliationExtractionResponse,
)


def test_affiliation_extraction_response_round_trip() -> None:
    response = AffiliationExtractionResponse(
        audit={"confidence": AffiliationConfidenceLevel.HIGH, "audit_notes": "clean extraction"},
        affiliations={
            "1": {
                "raw_string": "Department of Computer Science, Example University, USA",
                "parsed": {"institution": "Example University", "country": "USA"},
            }
        },
        authors=[
            {
                "name": "Jane Doe",
                "email": "jane@example.edu",
                "affiliation_id_refs": ["1"],
            }
        ],
    )

    payload = response.model_dump(mode="json")
    restored = AffiliationExtractionResponse.model_validate(payload)

    assert restored == response
    assert restored.authors[0].affiliation_id_refs == ["1"]
    assert payload["audit"]["confidence"] == "High"


def test_affiliation_extraction_response_json_schema_shape() -> None:
    schema = AffiliationExtractionResponse.model_json_schema()
    properties = schema["properties"]

    assert schema["type"] == "object"
    assert set(schema["required"]) == {"audit"}
    assert set(properties) == {"audit", "affiliations", "authors"}
    assert properties["affiliations"]["type"] == "object"
    assert properties["authors"]["type"] == "array"
    assert schema["additionalProperties"] is False

