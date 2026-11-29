"""Explore the live application with fictional profiles and console-only diagnostics."""

import argparse
from dataclasses import replace
import json
from time import perf_counter

from src.inference.service import ReferenceLoadError, load_reference
from src.llm.config import LLMConfigError, load_llm_config
from src.llm.extraction_schema import (
    ExtractionError, build_extraction_schema, parse_extraction,
)
from src.llm.orchestrator import ConversationOrchestrator
from src.llm.prompts import build_extraction_prompt
from src.llm.provider import LLMProviderError, build_provider


def safe_text(text):
    """Escape terminal control characters while retaining readable line breaks."""
    return ''.join(char if char.isprintable() or char == '\n'
                   else ascii(char)[1:-1] for char in text)


def show_json(value):
    """Display structured diagnostic information without writing a report."""
    print(json.dumps(value, indent=2, ensure_ascii=True))


class ConsoleProvider:
    """Trace requests and results without modifying the production provider contract."""

    def __init__(self, provider, input_schema, *, show_request=False):
        """Store the delegated runtime and the approved input schema."""
        self.provider = provider
        self.input_schema = input_schema
        self.show_request = show_request

    def generate(self, messages, *, schema=None):
        """Print raw output and parser results, then return the original response."""
        extraction = 'intent' in (schema or {}).get('properties', {})
        kind = 'Extraction' if extraction else 'Response generation'
        print(f'\n[{kind} request]')
        if self.show_request:
            show_json({'messages': list(messages), 'format': schema})
        start = perf_counter()
        try:
            raw = self.provider.generate(messages, schema=schema)
        except LLMProviderError as exc:
            print(f'[Provider error: {exc.code}]')
            raise
        finally:
            print(f'[Provider elapsed: {perf_counter() - start:.2f}s]')
        print('[Raw LLM response]')
        print(safe_text(raw))
        if extraction:
            self.show_validation(raw, messages[-1]['content'])
        return raw

    def show_validation(self, raw, message):
        """Replay the production parser for observation, not for state mutation."""
        try:
            result = parse_extraction(raw, self.input_schema, message)
        except ExtractionError as exc:
            print(f'[Extraction rejected: {safe_text(str(exc))}]')
            return
        print('[Validated extraction]')
        show_json({
            'intent': result.intent, 'resolved': dict(result.resolved),
            'evidence': dict(result.evidence), 'missing': list(result.missing),
            'issues': {name: issue.status for name, issue in result.issues.items()},
        })

    def close(self):
        """Release the delegated runtime."""
        self.provider.close()


def show_state(state):
    """Show the canonical accumulated profile and its unresolved requirements."""
    print('[Conversation state]')
    show_json({
        'resolved': dict(state.resolved), 'missing': list(state.missing),
        'issues': {name: {'status': issue.status, 'candidates': list(issue.candidates)}
                   for name, issue in state.issues.items()},
        'ready': state.ready,
    })


def interact(session, provider, schema):
    """Run one interactive session; local inspection commands never reach the model."""
    print('Use fictional profiles only. Console output may remain in terminal history.')
    print('Commands: :prompt, :schema, :request, :state, :quit; reset clears the profile.')
    while True:
        try:
            message = input('\nYou> ')
        except (EOFError, KeyboardInterrupt):
            print('\nSession closed.')
            return
        command = message.strip()
        if not command:
            continue
        if command == ':quit':
            return
        if command == ':prompt':
            print('[Base extraction system prompt; excludes dynamic pending context]')
            print(build_extraction_prompt(schema))
            continue
        if command == ':schema':
            show_json(build_extraction_schema(schema))
            continue
        if command == ':request':
            provider.show_request = not provider.show_request
            print(f'Full request display: {provider.show_request}')
            continue
        if command == ':state':
            show_state(session.state)
            continue
        result = session.submit(message)
        print(f'\nAssistant [{result.status}]> {safe_text(result.message)}')
        if result.prediction is not None:
            print(f'[Cached: {result.cached}; response source: {result.response_source}]')
        show_state(session.state)


def main():
    """Load the approved reference and local runtime and start the developer CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='Override the configured local model tag.')
    parser.add_argument('--temperature', type=float, help='Override temperature for this run.')
    parser.add_argument('--show-request', action='store_true',
                        help='Print exact messages and JSON Schema for every provider call.')
    args = parser.parse_args()
    try:
        config = load_llm_config()
        overrides = {key: value for key, value in (
            ('model', args.model), ('temperature', args.temperature),
        ) if value is not None}
        config = replace(config, **overrides)
        reference = load_reference()
        provider = ConsoleProvider(build_provider(config), reference.schema,
                                   show_request=args.show_request)
    except (LLMConfigError, ReferenceLoadError, LLMProviderError) as exc:
        parser.exit(1, f'Startup failed: {safe_text(str(exc))}\n')
    try:
        print(f'Model: {config.model}; temperature: {config.temperature}')
        print(f'Reference: {reference.model_sha256}; cutoff: {reference.threshold}')
        interact(ConversationOrchestrator(reference, provider), provider, reference.schema)
    finally:
        provider.close()


if __name__ == '__main__':
    main()
