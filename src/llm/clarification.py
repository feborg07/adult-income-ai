"""Generate deterministic, schema-aware clarification questions without an LLM."""

import re
from dataclasses import dataclass, replace
from types import MappingProxyType

from src.llm.conversation import ConversationState
from src.llm.feature_catalog import FEATURES, display_label
from src.llm.domain_guidance import range_notice


QUESTIONS = MappingProxyType({name: detail[2] for name, detail in FEATURES.items()})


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
    options: tuple[tuple[str | None, str], ...] = ()


WORKCLASS_OPTIONS = (
    ("Private", "I work for a private company or nongovernmental organization."),
    ("Local-gov", "I work for a local government (city, county or public school district)."),
    ("State-gov", "I work for the state government."),
    ("Federal-gov", "I work for the federal government."),
    ("Self-emp-inc", "I'm self-employed and own an incorporated business."),
    ("Self-emp-not-inc", "I'm self-employed and own an unincorporated business."),
    ("Without-pay", "I work without pay."),
    ("Never-worked", "I have never been employed."),
    (None, "I'm not sure."),
)


def with_answer_options(question: Clarification, state: ConversationState) -> Clarification:
    """Attach a stable menu only to an unresolved categorical follow-up."""
    if question.options or question.status == "declined":
        return question
    spec = state.schema.feature(question.field)
    if spec.kind == "integer" or question.field == "native-country":
        return question
    if question.field == "workclass":
        options = tuple((v, label) for v, label in WORKCLASS_OPTIONS
                        if v is not None and v in spec.categories)
        options += ((None, "I'm not sure."),)
    else:
        options = tuple((v, display_label(question.field, v)) for v in spec.categories
                        if v != "Unknown")
        options += ((None, "I'd rather not answer." if question.field in ("race", "sex")
                     else "I'm not sure."),)
    text = question.text + "\n\n" + "\n".join(
        f"{i}. {label}" for i, (_, label) in enumerate(options, 1))
    text += "\n\nEnter an option number or describe your answer in your own words."
    if spec.allows_unknown:
        text += " If this field cannot be reported, you may explicitly type Unknown."
    return replace(question, text=text, options=options)


def next_clarification(state: ConversationState, *, chat_order: bool = False) -> Clarification | None:
    """Select the next question; chat defers employment, while diagnostics preserve legacy order."""
    order = tuple(name for name in QUESTION_ORDER if name in state.required_fields)
    for name in order:
        if name in state.issues and state.issues[name].status == "declined":
            return Clarification(name, "declined", (
                f"You do not have to share that information. This model requires {name} to make a prediction. "
                "You can stop or reset and use a fictional profile; you do not need to disclose it."
            ))
    # In the application, defer employment even when it needs clarification.
    if chat_order and any(n != "workclass" and (n in state.issues or n in state.missing) for n in order):
        order = tuple(n for n in order if n != "workclass")
    for name in order:
        if name not in state.issues:
            continue
        issue = state.issues[name]
        if chat_order and name == "workclass":
            text = "Who employs you, or are you self-employed?"
            if issue.status == "ambiguous" and set(issue.candidates) == {
                    "Local-gov", "State-gov", "Federal-gov", "Private"}:
                text = ("Do you work directly for a local (city), state, or federal (national) government, "
                        "or does a private organization employ you?\n\n" + text)
            elif issue.status == "ambiguous" and set(issue.candidates) == {"Self-emp-inc", "Self-emp-not-inc"}:
                text = "Is your business incorporated or unincorporated?\n\n" + text
            return Clarification(name, issue.status, text)
        spec = state.schema.feature(name)
        if issue.status == "conflicting":
            options = " or ".join(display_label(name, v) for v in issue.candidates)
            text = (f"Conflicting values for {name}: {options}. Which value is correct?"
                    if options else f"Conflicting information for {name}. {QUESTIONS[name]}")
        elif issue.status == "ambiguous":
            options = ", ".join(display_label(name, v) for v in issue.candidates)
            text = ("Do you work directly for a local (city), state, or federal (national) government, "
                    "or does a private organization employ you?"
                    if name == "workclass" and set(issue.candidates) ==
                    {"Local-gov", "State-gov", "Federal-gov", "Private"} else
                    "Is the self-employed business incorporated or unincorporated? "
                    f"Options: {options}." if name == "workclass" and set(issue.candidates) == {"Self-emp-inc", "Self-emp-not-inc"} else
                    f"Please clarify {name}. Which applies: {options}?" if options else QUESTIONS[name])
        else:
            domain = (f"an integer from {spec.minimum} to {spec.maximum}" if spec.kind == "integer"
                      else ", ".join(display_label(name, v) for v in spec.categories))
            text = (f"I could not verify your {FEATURES[name][0].lower()}. {QUESTIONS[name]}"
                    if chat_order and spec.kind != "integer" else
                    f"I could not verify your {FEATURES[name][0].lower()}. Options: {domain}. {QUESTIONS[name]}")
        if chat_order and spec.kind == "integer":
            text += " " + range_notice(spec)
            if issue.status == "invalid":
                text += (" Please do not change a real answer just to fit this range. "
                         "You may use a different fictional profile or stop instead.")
        return Clarification(name, issue.status, text)
    for name in order:
        if name in state.missing:
            text = ("How old are you?" if chat_order and name == "age" else
                    "Who employs you, or are you self-employed?" if chat_order and name == "workclass" else QUESTIONS[name])
            if name in ("race", "sex"):
                text += (" You may decline." if chat_order else " Options: " + ", ".join(display_label(name, v) for v in state.schema.feature(name).categories) + ". You may decline.")
            if chat_order and state.schema.feature(name).kind == "integer":
                text += " " + range_notice(state.schema.feature(name))
            return Clarification(name, "missing", text)
    return None


def conversational_question(question: Clarification, before: ConversationState,
                            after: ConversationState) -> str:
    """Acknowledge newly accepted facts, without thanking users for invalid or declined answers."""
    if question.status == 'declined':
        return question.text
    count = sum(name not in after.issues and (name in before.issues or before.resolved.get(name) != value)
                for name, value in after.resolved.items())
    if count > 1:
        prefix = "Thanks! That covers several of the details I need. "
    elif count == 1:
        prefix = ("Thank you for your answer! ", "Thanks for clarifying that. ",
                  "Got it, thank you! ")[before.resolved_count % 3]
    elif question.status in ('invalid', 'ambiguous', 'conflicting'):
        prefix = "Could you help me clarify one detail? "
    elif not before.resolved and not after.resolved:
        prefix = "Let's start with a few details about this profile. "
    else:
        prefix = "The next detail I need is this: "
    return prefix + question.text


# Only standalone ranges are intercepted; mixed messages still use extraction.
_NUMERIC_RANGE = re.compile(
    r"(?:around\s+|about\s+|approximately\s+|between\s+)?"
    r"[0-9]+\s*(?:[-–—]|to|and|or)\s*[0-9]+"
    r"(?:\s*(?:hours?(?:\s+(?:per|a)\s+week)?|years?(?:\s+old)?|dollars?))?[.!]?",
    re.IGNORECASE,
)


def is_numeric_range(message: str, question: Clarification, state: ConversationState) -> bool:
    """Recognize a bare range for an active numeric question without guessing a value."""
    return (question.status != "declined"
            and state.schema.feature(question.field).kind == "integer"
            and _NUMERIC_RANGE.fullmatch(message.strip()) is not None)


def retry_question(question: Clarification, state: ConversationState) -> str:
    """Repeat the active question with a specific request for a usable answer."""
    if question.status == "declined":
        return question.text
    if question.field in ("capital-gain", "capital-loss"):
        prefix = "No problem! I need one dollar amount for this detail. "
    elif state.schema.feature(question.field).kind == "integer":
        prefix = ("Could you be more specific, please? I need one number for the prediction. "
                  "If you are unsure, use your best estimate. ")
    else:
        prefix = "Could you be more specific, please? I need to clarify this detail. "
    # Explain unfamiliar financial and household concepts on retries as well.
    if question.field in ("relationship", "capital-gain", "capital-loss"):
        return prefix + FEATURES[question.field][1] + "\n\n" + question.text
    return prefix + question.text


_CONFUSION = re.compile(r"(?:what|huh|sorry|i don['’]t understand|i do not understand|"
                        r"i didn['’]t understand|i did not understand|i(?: am|['’]m) confused|"
                        r"what do you mean|can you rephrase|could you rephrase|"
                        r"can you explain|could you explain)"
                        r"(?:\s+(?:the\s+)?(?:question|quesion|queston|qustion|this|that|it|exactly))?"
                        r"[?.! ]*", re.I)
_RESUME = re.compile(r"(?:(?:ok(?:ay)?|thanks|thank you)[,!. ]+)?"
                     r"(?:what (?:else )?(?:do you need|should i (?:answer|tell you))(?: next| now)?|"
                     r"what(?:'s| is) next|(?:i )?do you need next|continue|next question|"
                     r"let['’]s continue|go ahead)[?.! ]*", re.I)


def contextual_followup(message: str, question: Clarification) -> str | None:
    """Explain or resume a pending question on an exact conversational interruption."""
    if question.status == "declined":
        return None
    text = message.strip()
    if _CONFUSION.fullmatch(text):
        if question.field == "workclass" and question.status == "ambiguous" and "private organization" in question.text:
            return ("No problem! I'm asking who employs you, not what you do at work. "
                    "Is your employer your city or local school district, your state, the national "
                    "government, or a private organization?\n\n" + question.text)
        return "No problem! " + FEATURES[question.field][1] + "\n\n" + question.text
    if _RESUME.fullmatch(text):
        return "Sure! " + question.text
    return None
