"""What every chamber's rules share: the rule types, the chamber scopes and the pattern pieces."""

from enum import StrEnum
from typing import NamedTuple


class Kind(StrEnum):
    CHAIR = "chair"  # chair_procedural
    FORMULA = "formula"  # formula_opinion
    ITEM = "item"  # chair_procedural, yielding to an opinion in the same turn
    REACTION = "reaction"
    CANDIDATE = "candidate"  # sets the flag only
    FILLER = "filler"  # vocatives, thanks: neutral in a chain


class Scope(StrEnum):
    FR = "fr"
    UK = "uk"
    US = "us"
    EN = "en"
    IT = "it"


SCOPES = {
    Scope.FR: {"assemblee", "senat"},
    Scope.UK: {"uk_commons"},
    Scope.US: {"us_congress"},
    Scope.EN: {"uk_commons", "us_congress"},
    Scope.IT: {"italia"},
}


class Rule(NamedTuple):
    """A piece rule: its pattern fully matches one piece of a normalized utterance."""

    id: str
    kind: Kind
    scope: Scope
    pattern: str


class Lead(NamedTuple):
    """A lead rule: its pattern opens an utterance of at most `max_words` words."""

    id: str
    kind: Kind
    scope: Scope
    pattern: str
    max_words: int


# One character of a sentence: abbreviations and decimal points do not end it.
A = r"(?:\b(?:mm?|mmes?|mlle|me|dr|st|ste|art|nos?|cf|mrs?|ms|hon|rt|jr|sr|gen|sen|rep|res|con|vol|sec|[a-z])\.|\d\.(?=\d)|[^.!?])"


def a(n: int) -> str:
    """Up to n characters of one sentence."""
    return f"{A}{{0,{n}}}"


def alts(*words: str) -> str:
    """An alternation, longest first, so a piece never stops on a shorter word list entry."""
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


NUM = (
    r"(?:[a-z]{1,4}[- ]?)?\d+(?:[ .,/-]\d+)*(?:er\b|e\b|°)?"
    r"(?: (?:bis|ter|quater|quinquies|sexies|septies|octies|rectifiée?s?|rect\.|[a-z](?=[\s,.;:)!?]|$)))*"
)
NUMS = rf"{NUM}(?:(?:,| et| à| ou) {NUM})*"
NO = r"(?: n ?[°o]s?\.?| numéros?)?"
TAIL = r".{0,8000}?(?=\s*la parole est (?:à|a)\b|$)"
EXCL = rf"(?=[^\s.!?]){a(120)}[?!]*!"  # an exclamative sentence; rules.SHOUT_WORDS caps the utterance
QUESTION = r"(?:[^\s.!?]+ ){0,3}[^\s.!?]+\?"  # a short question
