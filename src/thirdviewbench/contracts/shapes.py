"""The three shapes a gateway worker's record takes, answered, failed or held, as the JSON Schema the workers' Ajv check guards them by, since a field's type alone cannot say which fields go together."""

# The JSON Schema of a field as one shape holds it. Ajv's strict mode wants the type beside a bound, so each bound names its own.
NULL = {"type": "null"}
OBJECT = {"type": "object"}
STRING = {"type": "string"}
INTEGER = {"type": "integer"}
SOME_KEYS = {"type": "object", "minProperties": 1}
NO_KEYS = {"type": "object", "maxProperties": 0}
SOME_TEXT = {"type": "string", "minLength": 1}
NO_TEXT = {"const": ""}
SOME_ITEMS = {"type": "array", "minItems": 1}
NO_ITEMS = {"type": "array", "maxItems": 0}


def three_shapes(
    answered: dict[str, object], unanswered: dict[str, object]
) -> dict[str, object]:
    """The oneOf a record's schema merges in, so a record between the shapes fails the schema as it fails the contract.

    Args:
        answered: the fields as an answered record holds them, failure and hold both null.
        unanswered: the fields as a failed or held record holds them, the one set and the other null.

    Returns:
        The oneOf over the three shapes.
    """

    return {
        "oneOf": [
            {
                "type": "object",
                "properties": {**answered, "failure": NULL, "hold": NULL},
            },
            {
                "type": "object",
                "properties": {**unanswered, "failure": OBJECT, "hold": NULL},
            },
            {
                "type": "object",
                "properties": {**unanswered, "failure": NULL, "hold": OBJECT},
            },
        ]
    }
