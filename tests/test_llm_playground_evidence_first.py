"""Verify the evidence-first preset without changing extraction semantics."""
import json
from pathlib import Path

from scripts import llm_playground_core as core
from scripts.llm_playground_contracts import parse_array


def test_evidence_first_examples():
    """Preserve all eight examples, changing only field key order."""
    config = core.load_config()
    control = config['array_prompt']
    candidate = config['array_evidence_first_prompt']
    original = [line[8:] for line in control.splitlines() if line.startswith('Output: ')]
    revised = [line[8:] for line in candidate.splitlines() if line.startswith('Output: ')]
    assert len(original) == len(revised) == 8
    assert [parse_array(raw) for raw in original] == [parse_array(raw) for raw in revised]
    for raw in revised:
        for entry in json.loads(raw)['fields']:
            assert list(entry) == ['name', 'evidence', 'value']
    assert control.split('\nINTENT\n')[1].split('\nEVIDENCE\n')[0] == candidate.split('\nINTENT\n')[1].split('\nEVIDENCE\n')[0]


def test_request_equivalence():
    """Ensure model, parameters and output enforcement remain identical."""
    config = core.load_config()
    requests = [core.make_request(config, config[key], 'I am 42', 'combined', 'json', output_contract='array') for key in ('array_prompt', 'array_evidence_first_prompt')]
    assert requests[0].pop('messages') != requests[1].pop('messages')
    assert requests[0] == requests[1]


def test_standalone_prompt_matches_config():
    """Ensure the copyable prompt is the same as the configured preset."""
    config = core.load_config()
    path = Path(core.ROOT) / 'configs/prompts/v3.0-array-evidence-first.txt'
    assert path.read_text(encoding='utf-8').rstrip('\n') == config['array_evidence_first_prompt']
