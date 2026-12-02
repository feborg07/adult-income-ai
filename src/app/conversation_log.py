"""Explicitly enabled, bounded in-memory conversation debugging and export."""
import json
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from src.llm.diagnostics import capture_events


class ConversationLog:
    """Own diagnostic records for one application session, never write to disk."""

    def __init__(self, limit: int = 100):
        """Initialize disabled recording with a bounded number of retained turns."""
        if limit < 1:
            raise ValueError('Positive recording limit required.')
        self.enabled = False
        self.limit = limit
        self.records = []
        self.dropped = 0

    def configure(self, enabled: bool) -> None:
        """Clear sensitive diagnostic data immediately when recording is disabled."""
        self.enabled = enabled
        if not enabled:
            self.clear()

    def clear(self) -> None:
        """Discard captured records and the overflow counter."""
        self.records.clear()
        self.dropped = 0

    def _append(self, record: dict) -> None:
        """Bound retained records and report dropped older turns."""
        if self.enabled:
            self.records.append(record)
            if len(self.records) > self.limit:
                self.records.pop(0)
                self.dropped += 1

    @contextmanager
    def turn(self, session: Any, action: str, user_input: Any):
        """Capture before/after snapshots and the diagnostic events for one operation."""
        if not self.enabled:
            yield None
            return
        record = {'utc': datetime.now(timezone.utc).isoformat(), 'action': action,
                  'input': user_input, 'before': _snapshot(session)}
        with capture_events(True) as events:
            try:
                yield record
            finally:
                record['events'] = events
                record['after'] = _snapshot(session)
                self._append(record)

    def json_export(self) -> str:
        """Return a structured, versioned diagnostic document for explicit download."""
        return json.dumps({'schema_version': 1, 'dropped_turns': self.dropped,
                           'turns': self.records}, ensure_ascii=False, indent=2)

    def markdown_export(self) -> str:
        """Return a readable transcript with structured diagnostic details per turn."""
        lines = ['# Adult Income AI — conversation diagnostics', '',
                 'Opt-in test recording. May contain fictional or personal profile data.',
                 f'Dropped older turns: {self.dropped}', '']
        for index, record in enumerate(self.records, 1):
            lines.extend([f'## Turn {index} — {record["action"]}', '',
                          '**User input**', '', _literal(record['input']), '',
                          '**Assistant response**', '', _literal(record.get('response', '')), '',
                          '**Diagnostics**', '', _literal({k: v for k, v in record.items()
                                                          if k not in ('input', 'response')}), ''])
        return '\n'.join(lines)


def _literal(value: Any) -> str:
    """Indent untrusted text so it cannot introduce Markdown headings or markup."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return '\n'.join('    ' + line for line in text.splitlines()) or '    (empty)'


def _snapshot(session: Any) -> dict | None:
    """Read a safe explicit snapshot; never serialize the provider or review token."""
    try:
        return session.diagnostic_snapshot()
    except Exception:
        return None


def finish(record: dict | None, message: Any, result: Any = None) -> None:
    """Attach the actual displayed reply, outcome and numeric timing to a record."""
    if record is None:
        return
    record.update(response=message.text, status=message.status, response_source=message.source,
                  timing=asdict(message.timing) if message.timing is not None else None)
    if result is not None:
        record['cached'] = result.cached
        if result.prediction is not None:
            record['prediction'] = asdict(result.prediction)
