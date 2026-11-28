"""Coordinate a single-turn extraction without conversation state or prediction."""

from src.inference.schema import InputSchema
from src.llm.extraction_schema import (
    ExtractionError, ExtractionResult, build_extraction_schema, parse_extraction,
)
from src.llm.prompts import build_extraction_prompt
from src.llm.provider import LLMProvider


class FeatureExtractor:
    """Extract and validate partial facts using any compatible runtime adapter."""

    def __init__(self, provider: LLMProvider, schema: InputSchema) -> None:
        """Bind the provider and canonical inference schema for this extractor."""
        self._provider = provider
        self._schema = schema
        self._prompt = build_extraction_prompt(schema)

    def extract(self, message: str) -> ExtractionResult:
        """Interpret one message, rejecting malformed output without invoking ML."""
        if not isinstance(message, str) or not message.strip():
            raise ExtractionError("Expected a nonempty user message.")
        # Keep user data separate from system instructions; no conversation is persisted.
        raw = self._provider.generate(
            [{"role": "system", "content": self._prompt},
             {"role": "user", "content": message}],
            schema=build_extraction_schema(self._schema),
        )
        return parse_extraction(raw, self._schema, message)
