"""Coordinate a single-turn extraction without conversation state or prediction."""

from src.inference.schema import InputSchema
from src.llm.extraction_schema import (
    ExtractionError, ExtractionResult, build_extraction_schema, parse_extraction,
)
from src.llm.prompts import build_extraction_prompt
from src.llm.provider import LLMProvider
from src.llm.safety import check_message


class FeatureExtractor:
    """Extract and validate partial facts using any compatible runtime adapter."""

    def __init__(self, provider: LLMProvider, schema: InputSchema) -> None:
        """Bind the provider and canonical inference schema for this extractor."""
        self._provider = provider
        self._schema = schema
        self._prompt = build_extraction_prompt(schema)

    def extract(self, message: str, *, pending_field: str | None = None) -> ExtractionResult:
        """Interpret one message using optional trusted clarification context, without invoking ML."""
        if not isinstance(message, str) or not message.strip():
            raise ExtractionError("Expected a nonempty user message.")
        check_message(message)
        prompt = self._prompt
        if pending_field is not None:
            if pending_field not in self._schema.required_features:
                raise ExtractionError("Unknown clarification field.")
            # Only a canonical field name is sent, never previous user data.
            prompt += (f"\nThe application asked about {pending_field}. Interpret an explicit short "
                       "reply in that context only when unambiguous. Do not treat context as evidence. "
                       "All evidence must still come from the current user message.")
        # Keep user data separate from system instructions; no conversation is persisted.
        raw = self._provider.generate(
            [{"role": "system", "content": prompt},
             {"role": "user", "content": message}],
            schema=build_extraction_schema(self._schema),
        )
        return parse_extraction(raw, self._schema, message)
