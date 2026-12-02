"""Friendly deterministic introductions for the interactive application."""
import re

WELCOME = ("Hi! I'm Adult Income AI. 😊 I can help you explore your predicted income "
           "category based on historical U.S. census data.\n\n"
           "Tell me a little about yourself — your age, profession, education, marital "
           "status or where you were born. I'll ask follow-up questions if I need more "
           "information. You can also use a fictional profile or decline to share personal details.")


def is_greeting(message: str) -> bool:
    """Match only standalone greetings, never a greeting containing profile facts."""
    return bool(re.fullmatch(r'(?:hi|hello|hey|good morning|good afternoon|good evening|hi there|hello there|hey there)[!. ]*',
                             message.strip(), re.IGNORECASE))
