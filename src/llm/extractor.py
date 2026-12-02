"""Coordinate a single-turn extraction without conversation state or prediction."""

from src.inference.schema import InputSchema
from src.llm.array_extraction import build_production_array_prompt, parse_array_extraction
from src.llm.extraction_schema import (
    ExtractionError, ExtractionResult, build_extraction_schema, parse_extraction,
)
from src.llm.prompts import build_extraction_prompt
from src.llm.provider import LLMProvider
from src.llm.safety import check_message
from src.llm.diagnostics import raw_output, extraction_result, event


class FeatureExtractor:
    """Extract and validate partial facts using any compatible runtime adapter."""

    def __init__(self, provider: LLMProvider, schema: InputSchema, *, legacy: bool = False,
                 context_first: bool = False) -> None:
        """Bind the provider and canonical inference schema for this extractor."""
        self._provider = provider
        self._schema = schema
        self._legacy = legacy
        self._context_first = context_first and not legacy
        self._prompt = build_extraction_prompt(schema) if legacy else build_production_array_prompt()

    def extract(self, message: str, *, pending_field: str | None = None) -> ExtractionResult:
        """Interpret one message using optional trusted clarification context, without invoking ML."""
        if not isinstance(message, str) or not message.strip():
            raise ExtractionError("Expected a nonempty user message.")
        check_message(message)
        prompt = self._prompt
        if pending_field is not None:
            if (pending_field not in self._schema.required_features
                    or (not self._legacy and pending_field == "education-num")):
                raise ExtractionError("Unknown clarification field.")
            # Only a canonical field name is sent, never previous user data.
            prompt += (f"\nThe application asked about {pending_field}. Interpret an explicit short "
                       "reply in that context only when unambiguous. Do not treat context as evidence. "
                       "All evidence must still come from the current user message.")
            if self._context_first:
                prompt += ("\nThe pending question is the active conversation task. Treat a short, "
                           "relevant reply as provide_information, even when it omits field names. "
                           "A partial or ambiguous answer is still profile information; leave the "
                           "field unresolved rather than switching topics. A standalone number "
                           "answers only the pending numeric field. Explicit help, reset and "
                           "restricted requests retain their usual intent and safety rules.")
        # Keep user data separate from system instructions; no conversation is persisted.
        raw = self._provider.generate(
            [{"role": "system", "content": prompt},
             {"role": "user", "content": message}],
            schema=build_extraction_schema(self._schema) if self._legacy else "json",
        )
        raw_output("extraction", raw)
        try:
            result = (parse_extraction(raw, self._schema, message) if self._legacy else
                      parse_array_extraction(raw, self._schema, message, pending_field=pending_field,
                                             context_first=self._context_first))
        except ExtractionError:
            event("extraction_rejected", reason="invalid_extraction_contract")
            raise
        extraction_result(result)
        return result
