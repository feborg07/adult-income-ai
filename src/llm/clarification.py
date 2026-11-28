"""Generate deterministic, schema-aware clarification questions without an LLM."""

from dataclasses import dataclass
from types import MappingProxyType

from src.llm.conversation import ConversationState


QUESTIONS = MappingProxyType({
    "age": "What is the age in completed years?",
    "education": "What is the highest completed education level?",
    "capital-gain": "What is the recorded capital gain in dataset dollars (zero if none)?",
    "capital-loss": "What is the recorded capital loss in dataset dollars (zero if none)?",
    "hours-per-week": "How many hours are worked per week?",
    "workclass": "What is the employment sector or self-employment incorporation status?",
    "marital-status": "What is the marital status, including spouse context if applicable?",
    "occupation": "What is the occupation or main work responsibility?",
    "relationship": "What is the household relationship (not just marital status)?",
    "race": "Which historical dataset race category is explicitly reported for this profile?",
    "sex": "Which historical dataset sex category is explicitly reported for this profile?",
    "native-country": "What is the country of birth or origin?",
})

# Ask about ordinary profile information before sensitive demographic fields.
QUESTION_ORDER = (
    "age", "education", "occupation", "workclass", "hours-per-week",
    "marital-status", "relationship", "capital-gain", "capital-loss",
    "native-country", "race", "sex",
)


@dataclass(frozen=True)
class Clarification:
    """Describe one pending question and the reason it is necessary."""

    field: str
    status: str
    text: str


def next_clarification(state: ConversationState) -> Clarification | None:
    """Select one question, prioritizing declined and unresolved inputs over missing ones."""
    order = tuple(name for name in QUESTION_ORDER if name in state.required_fields)
    for name in order:
        if name in state.issues and state.issues[name].status == "declined":
            return Clarification(name, "declined", (
                f"This model requires {name} and cannot predict without it. "
                "You can stop or reset and use a fictional profile; you do not need to disclose it."
            ))
    for name in order:
        if name not in state.issues:
            continue
        issue = state.issues[name]
        spec = state.schema.feature(name)
        if issue.status == "conflicting":
            options = " or ".join(str(v) for v in issue.candidates)
            text = (f"Conflicting values for {name}: {options}. Which value is correct?"
                    if options else f"Conflicting information for {name}. {QUESTIONS[name]}")
        elif issue.status == "ambiguous":
            options = ", ".join(str(v) for v in issue.candidates)
            text = f"Please clarify {name}. Which applies: {options}?" if options else QUESTIONS[name]
        else:
            domain = (f"an integer from {spec.minimum} to {spec.maximum}" if spec.kind == "integer"
                      else ", ".join(spec.categories))
            text = f"The supplied {name} is outside the supported domain. Allowed: {domain}. {QUESTIONS[name]}"
        return Clarification(name, issue.status, text)
    for name in order:
        if name in state.missing:
            text = QUESTIONS[name]
            if name in ("race", "sex"):
                text += " Options: " + ", ".join(state.schema.feature(name).categories) + ". You may decline."
            return Clarification(name, "missing", text)
    return None
